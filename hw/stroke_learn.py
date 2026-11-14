"""Learn, on the real arm, a stroke that keeps a ball on a string bouncing:
five bounces in a row, each tap meeting the ball while it is still in the
air, before it falls back onto a taut string.

    .venv/bin/python -m hw.stroke_learn                  # until Ctrl-C or done
    .venv/bin/python -m hw.stroke_learn --generations 6 --population 6

Live on the dashboard (card "Stroke learning"). It talks.

A stroke is five numbers, searched by the cross-entropy method - try a
population, keep the best, re-centre and narrow:

    lead   s before the ball is predicted to reach the meeting height that
           the tap is sent (the servos start ~55 ms late, the shoulder lift
           sometimes 130; the search finds what works, not what we measured)
    gap    m the face waits below the ball's resting bottom (the run-up)
    push   m past the meeting point the tap is aimed (the follow-through)
    hold   s the tap is driven before the paddle is sent back
    meet   m above the resting bottom the paddle should meet the ball; above
           zero, the string is still slack when it is hit
    carry  m to lift the ball on the face before the first hit (under 1 cm:
           tap it from rest instead). Lifted, the string goes slack; the
           paddle then drops away and the ball falls onto a full run-up -
           a strong first hit however low the ball hangs (the user's idea)

An episode starts with the ball hanging still. The first tap launches it;
every later one fires on the falling ball. The score is the bounces in a row
(a bounce: the ball rose `--min-rise` above the highest point the face was driven to) until the
ball gets back down to its resting height - the string taut - or 5.

Writes out/hw/stroke_learn/<stamp>/{episodes.json, generations.json, log.txt}.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .ball_hover import ArmModel, LensCam, latest_cal, load_cal
from .ball_point import say
from .string_bounce import BallStream, TapeTracker
from .vision import BALL_R, ROOT

OUT = ROOT / "out" / "hw" / "stroke_learn"
G = 9.81
NAMES = ("lead", "gap", "push", "hold", "meet", "carry")
LO = np.array([0.03, 0.04, 0.02, 0.10, 0.005, 0.0])
HI = np.array([0.25, 0.11, 0.09, 0.40, 0.05, 0.10])
ROOM = 0.03  # m the waiting face keeps above the table (its centre; the rim is checked by the table guard)
START = np.array([0.10, 0.09, 0.06, 0.30, 0.015, 0.0])  # the tap that lifted the ball 5 cm (22 Oct)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--generations", type=int, default=8)
    p.add_argument("--population", type=int, default=6)
    p.add_argument("--elite", type=int, default=2)
    p.add_argument("--repeats", type=int, default=2, help="episodes per candidate stroke (the score is noisy)")
    p.add_argument("--target", type=int, default=5, help="bounces in a row that end an episode as a success")
    p.add_argument("--min-rise", type=float, default=0.015,
                   help="m the ball must rise above the highest point the face was driven to, for a bounce")
    p.add_argument("--torque", type=int, default=350)
    p.add_argument("--tap-torque", type=int, default=700)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stop-at-target", action="store_true", help="stop once a stroke averages the target")
    p.add_argument("--start", type=float, nargs=len(NAMES), default=None, metavar=NAMES,
                   help="the stroke to centre the first generation on (default: the 22 Oct hand-tuned one)")
    args = p.parse_args(argv)

    from lab.live import Live
    from sim.paddle import PADDLE_HOME, tagged_paddle
    from .so101 import SO101, SimCheck

    cal = latest_cal()
    res, flip = load_cal(cal)
    cam = LensCam.from_cal(res)
    model = ArmModel(res, flip)
    out = OUT / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "w")
    live = Live("stroke_learn", "Stroke learning: keep a string ball bouncing (real arm)",
                "The arm learns a tap on the real rig by trying it: five numbers (when to swing, run-up, "
                "follow-through, drive time, meeting height) searched by the cross-entropy method. Score: bounces in "
                "a row, each hit while the ball is still in the air, before it falls back onto a taut string. "
                "Goal: 5.", kind="hardware", max_fps=10)

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()
        live.log(s)

    S = {"phase": "starting", "H": None, "line": "", "stream": None}

    def overlay(img, e):
        img = img.copy()
        if e is not None:
            cv2.circle(img, (int(e[2]), int(e[3])), int(e[4]), (0, 230, 255), 2)
        lines = [S["phase"], S["line"]]
        if e is not None and S["H"] is not None:
            lines.append(f"ball {(e[1][2] - S['H'][2]) * 1000:+.0f} mm vs rest")
        for k, s in enumerate(lines):
            for col, th in (((0, 0, 0), 4), ((255, 255, 255), 2)):
                cv2.putText(img, s, (12, 30 + 28 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, th, cv2.LINE_AA)
        return img

    stream = BallStream(cam, live, overlay, TapeTracker(cam))
    arm = SO101(check=SimCheck(paddle=tagged_paddle()), log=lambda s: None)
    a, b = arm.to_rad(arm.lo), arm.to_rad(arm.hi)
    lo = np.maximum(arm.check.lower, np.minimum(a, b) + 0.05)
    hi = np.minimum(arm.check.upper, np.maximum(a, b) - 0.05)
    lo[4], hi[4] = arm.check.lower[4], arm.check.upper[4]
    rng = np.random.default_rng(args.seed)
    episodes, gens = [], []
    side = None

    def solve(target, q0):
        best = None
        for sd in (("hitting", "back") if side is None else (side,)):
            for roll in (0.0, np.pi):
                q = q0.copy()
                q[4] = (q[4] + roll + np.pi) % (2 * np.pi) - np.pi
                qq, mm, deg = model.solve(target, sd, [q], lo, hi)
                if mm < 3 and deg < 3 and arm.check.guard.is_safe(qq):
                    cost = abs(qq[4] - q0[4])
                    if best is None or cost < best[0]:
                        best = (cost, qq, sd)
        return (None, None) if best is None else best[1:]

    def poses(H, x):
        """Ready and strike angles for stroke x at rest point H, or None."""
        nonlocal side
        lead, gap, push, hold, meet, carry = x
        bottom = H[2] - BALL_R
        # The run-up is whatever room there is under the ball, up to `gap`:
        # a low-hanging ball gets a short one, and the rest of the stroke
        # (drive time, follow-through) has to make up the speed.
        gap = min(gap, bottom - ROOM)
        if gap < 0.02:
            return None
        qr, sd = solve(np.r_[H[:2], bottom - gap], PADDLE_HOME.copy())
        if qr is None:
            return None
        side = sd
        qs, _ = solve(np.r_[H[:2], bottom + meet + push], qr)
        if qs is None or not arm.check.path_ok(qr, qs):
            return None
        qc = None
        if carry >= 0.01:
            qc, _ = solve(np.r_[H[:2], bottom + carry], qr)
            if qc is None or not arm.check.path_ok(qr, qc):
                return None
        return qr, qs, qc

    def hang():
        """The rest point, once the ball hangs still."""
        S["phase"] = "waiting for the ball to hang still"
        stream.tape.plane_x = stream.tape.r_rest = stream.tape.offset = None
        stream.window = None
        with stream.lock:
            stream.hist.clear()
        while True:
            s = stream.still(span=1.2)
            if s is not None:
                return s
            time.sleep(0.05)

    def settle(H, timeout=8.0):
        """Wait until the ball hangs still at H again (it swings after a try)."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            r = stream.recent(0.8)
            if len(r) >= 8:
                P = np.array([h[1] for h in r])
                if P.std(0).max() < 0.002 and np.linalg.norm(P.mean(0) - H) < 0.010:
                    return True
            time.sleep(0.05)
        return False

    def lift_clear():
        """Straight up 8 cm from wherever the face is, then to the home pose:
        the way out of a low pose that a direct move would drag over the table."""
        q = arm.q()
        c, _ = model.face(q, side or "back")
        up, _ = solve(c + [0, 0, 0.08], q)
        if up is not None and arm.check.path_ok(q, up):
            arm.move_to(up, speed=0.3)
        arm.move_to(PADDLE_HOME, speed=0.4)

    def go_ready(qr):
        arm.configure(acceleration=30, torque_limit=args.torque)
        pre = qr - [0, 0.05, 0.05, 0.05, 0]
        try:
            arm.move_to(pre, speed=0.4)
        except RuntimeError:  # refused: the straight line meets the table
            lift_clear()
            arm.move_to(pre, speed=0.4)
        arm.move_to(qr, speed=0.2)
        time.sleep(1.0)
        arm.configure(acceleration=0, torque_limit=args.tap_torque)

    def tap(qr, qs, hold):
        arm.write_ticks(arm.to_ticks(qs))
        time.sleep(hold)
        arm.write_ticks(arm.to_ticks(qr))

    def fall_and_hit(H, z_meet, lead, qr, qs, hold):
        """Tap the falling ball `lead` s before it reaches z_meet; False if it
        gets back down to its resting height (the string taut) first."""
        t1 = time.monotonic()
        while time.monotonic() - t1 < 1.0:
            rec = stream.recent(0.12)
            if len(rec) >= 2 and rec[-1][0] - rec[0][0] > 0.03:
                z = rec[-1][1][2]
                vz = (rec[-1][1][2] - rec[0][1][2]) / (rec[-1][0] - rec[0][0])
                if z - H[2] < 0.004:
                    return False
                # time until it falls to z_meet: z + vz t - g t^2 / 2 = z_meet
                disc = vz * vz + 2 * G * (z - z_meet)
                t_meet = (vz + np.sqrt(disc)) / G if disc >= 0 else 0.0
                if t_meet <= lead:
                    tap(qr, qs, hold)
                    return True
            time.sleep(0.002)
        return False

    def episode(H, x, qr, qs, qc):
        """Bounces in a row for one try of stroke x."""
        lead, gap, push, hold, meet, carry = x
        z_meet = H[2] + meet  # ball centre height at the meeting point
        carried = qc is not None
        if carried:  # lift it on the face, then drop away: it falls onto a full run-up
            arm.configure(acceleration=30, torque_limit=args.torque)
            arm.move_to(qc, speed=0.3)
            time.sleep(0.3)
            arm.configure(acceleration=0, torque_limit=args.tap_torque)
            arm.write_ticks(arm.to_ticks(qr))
        else:
            tap(qr, qs, hold)  # the launch, from rest
        n, rises = 0, []
        while n < args.target:
            if carried:  # first time round the ball is already up, and falling
                carried = False
                hit = fall_and_hit(H, z_meet, lead, qr, qs, hold)
                if not hit:
                    break
                continue
            # Up: how high did it go?
            t0, top, fell = time.monotonic(), -np.inf, False
            while time.monotonic() - t0 < 1.5:
                e = stream.latest()
                if e is not None:
                    top = max(top, e[1][2] - H[2])
                    if top > meet + push + args.min_rise and e[1][2] - H[2] < top - 0.01:
                        fell = True  # past the top and coming down
                        break
                time.sleep(0.003)
            # A bounce only if the ball cleared the highest point the face was
            # driven to (meet + push above rest) by min_rise: the paddle
            # shoving it up the string is not a bounce. (The first version
            # counted anything 2 cm above rest, and claimed 5-9 in a row the
            # user could see were not there.)
            if top < meet + push + args.min_rise:
                break
            n += 1
            rises.append(float(top))
            if n >= args.target:
                break
            # Down: tap when it is `lead` s from the meeting height; a miss if
            # it gets to rest height (string taut) first.
            if not fell or not fall_and_hit(H, z_meet, lead, qr, qs, hold):
                break
        return n, rises

    def evaluate(H, x, label):
        nonlocal side
        ps = poses(H, x)
        if ps is None:
            log(f"{label}: stroke {np.round(x, 3).tolist()} out of reach - scored 0")
            return 0.0
        qr, qs, qc = ps
        try:
            go_ready(qr)
        except RuntimeError as e:
            log(f"{label}: can't get to its waiting pose safely ({str(e)[:80]}) - scored 0")
            return 0.0
        S["face"] = model.face(arm.q(), side)
        scores = []
        for r in range(args.repeats):
            S["phase"] = f"{label}, try {r + 1}/{args.repeats}: waiting for the ball to settle"
            settle(H)
            S["phase"] = f"{label}, try {r + 1}/{args.repeats}: go"
            try:
                n, rises = episode(H, x, qr, qs, qc)
            except RuntimeError as e:  # a carry move refused or stalled
                arm.hold()
                log(f"{label}: {str(e)[:90]} - scored 0")
                n, rises = 0, []
                go_ready(qr)
            scores.append(n)
            episodes.append({"label": label, "x": dict(zip(NAMES, np.round(x, 4).tolist())), "bounces": n,
                             "rises_mm": np.round(np.array(rises) * 1000, 1).tolist(), "t": time.time()})
            (out / "episodes.json").write_text(json.dumps(episodes, indent=1))
            live.point("bounces in a row, every try", len(episodes), n)
            log(f"{label} try {r + 1}: {n} in a row; rises {np.round(np.array(rises) * 1000).astype(int).tolist()} mm")
            say(f"{n}.")
            if n >= args.target:
                say(f"{args.target} in a row!")
        return float(np.mean(scores))

    try:
        log(f"calibration {cal}")
        log(f"supply {arm.check_supply():.1f} V")
        arm.configure(acceleration=30, torque_limit=args.torque)
        arm.torque(True)
        S["phase"] = "unfolding"
        arm.unfold()
        arm.move_to(PADDLE_HOME, speed=0.4)
        say("Let the ball hang still.")
        while True:
            H, u, v, r = hang()
            if poses(H, np.array(args.start) if args.start else START) is not None:
                break
            # A level face goes no lower than ~8 cm off the table; the run-up
            # needs room below the ball on top of that.
            msg = (f"The ball hangs {H[2] * 100:.0f} centimetres up, {np.hypot(H[0], H[1]) * 100:.0f} out; the paddle "
                   "can't get its face level under it there. Move it a little further out from the arm.")
            S["phase"] = msg
            log(msg)
            say(msg, wait=True)
            time.sleep(3.0)
        S["H"] = H
        stream.window = (int(max(0, u - 220)), int(max(0, v - 440)), int(min(1280, u + 220)), int(min(720, v + 160)))
        log(f"rest point {np.round(H * 1000).astype(int)} mm")
        mean = np.array(args.start) if args.start else START.copy()
        std = (HI - LO) / 4
        best = (-1.0, mean.copy())
        for g in range(args.generations):
            pop = [mean.copy()] + [np.clip(mean + std * rng.standard_normal(len(NAMES)), LO, HI)
                                   for _ in range(args.population - 1)]
            scores = []
            for k, x in enumerate(pop):
                S["line"] = (f"generation {g + 1}/{args.generations}, stroke {k + 1}/{len(pop)}: "
                             + ", ".join(f"{n} {v:.3f}" for n, v in zip(NAMES, x)))
                sc = evaluate(H, x, f"gen {g + 1} stroke {k + 1}")
                scores.append(sc)
                if sc > best[0]:
                    best = (sc, x.copy())
            if not any(scores):
                log("no stroke in this generation got a single bounce - is the ball still where it was?")
            order = np.argsort(scores)[::-1][:args.elite]
            elite = np.array([pop[i] for i in order])
            mean = elite.mean(0)
            std = np.maximum(0.7 * std + 0.3 * elite.std(0), (HI - LO) / 40)
            gens.append({"generation": g + 1, "scores": scores, "mean": dict(zip(NAMES, np.round(mean, 4).tolist())),
                         "best_score": best[0], "best": dict(zip(NAMES, np.round(best[1], 4).tolist()))})
            (out / "generations.json").write_text(json.dumps(gens, indent=1))
            live.point("mean bounces in a row, per generation", g + 1, float(np.mean(scores)))
            live.point("best stroke so far", g + 1, best[0])
            live.status(generation=g + 1, best_score=best[0], best=gens[-1]["best"])
            log(f"generation {g + 1}: scores {np.round(scores, 1).tolist()}; next centre "
                f"{np.round(mean, 3).tolist()}; best {best[0]:.1f} with {np.round(best[1], 3).tolist()}")
            if best[0] >= args.target and args.stop_at_target:
                log(f"{args.target} in a row on average: done")
                break
    except KeyboardInterrupt:
        pass
    finally:
        S["phase"] = "done: folding"
        try:
            arm.configure(acceleration=30, torque_limit=args.torque)
            arm.hold()
            try:
                arm.fold()
            except RuntimeError:  # folding straight from a low pose is refused
                lift_clear()
                arm.fold()
        finally:
            arm.torque(False)
            stream.close()
            live.done(episodes=len(episodes), best=gens[-1]["best"] if gens else None)
            say("Done. The arm is folded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
