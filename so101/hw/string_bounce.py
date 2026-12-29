"""Bounce a ball hanging on a string, for as long as it keeps going; then
again. No policy: a scripted tap, to test the real loop - camera, 3D,
calibrated arm, timing - before a learned one goes on it.

    .venv/bin/python -m hw.string_bounce                 # black ball, until Ctrl-C
    .venv/bin/python -m hw.string_bounce --push 0.02     # hit harder (face 20 mm past the ball's rest)

Live on the dashboard (card "String bounce"). It talks (macOS `say`).

The ball hangs still at its rest point H, which the camera finds at the start
of every try. The paddle waits face-up GAP below the ball, then taps: a
straight step to a pose whose face is PUSH above the ball's resting bottom,
at the servos' full speed, and straight back. It taps when the ball is near H
and not rising - hanging still the first time, then each time it falls back
onto the string. A tap counts as a bounce when the ball then rises MIN_RISE
above H. Three taps in a row with no bounce, or the ball out of sight or
swinging wide for 3 s, end the try; let it hang still and the next one starts.

Writes out/hw/string_bounce/<stamp>/{tries.json, log.txt}.
"""

from __future__ import annotations

import argparse
import collections
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .ball_hover import ArmModel, LensCam, latest_cal, load_cal
from .ball_point import say
from .vision import BALL_R, ROOT, BlackBallDetector

OUT = ROOT / "out" / "hw" / "string_bounce"
AVOID_M = 0.05  # a ball centre this close to the arm's centre line is the arm (2 cm ball + ~3 cm link)


class TapeTracker:
    """The ball as it always is here: a black circle hanging right under the
    pink tape that ties it to its string.

    The tape is the vivid thing nothing else in the room is, so it says which
    dark round thing is the ball (never the wrist servo); the circle under it
    gives the centre and size to a fraction of a pixel. The fit is seeded
    below the tape and needs only the lower outline - the tape and string
    hide the top.

    Depth: while the ball hangs still (`plane_x` None), from its size. That
    fixes the vertical plane the string hangs in, and from then on every
    sighting is the camera ray through the centre cut by that plane - height
    and sideways are what one camera reads best, and the plane stands in for
    the depth it reads worst. When the outline is lost against something as
    dark as the ball, the tape plus the tape-to-centre offset seen at rest
    stands in for the circle."""

    def __init__(self, cam: LensCam):
        self.cam = cam
        self.det = BlackBallDetector(min_cover=0.35, max_resid=0.8, max_resid_frac=0.03)
        self.plane_x = None  # m, once known
        self.r_rest = None  # px radius at rest
        self.offset = None  # (du, dv) px from the tape's centroid to the ball's centre, at rest
        self.how = ""  # "circle" or "tape": what the last sighting came from

    def world(self, u: float, v: float) -> np.ndarray:
        n = cv2.undistortPoints(np.array([[[u, v]]], float), self.cam.K, self.cam.dist).reshape(2)
        d = self.cam.R.T @ np.r_[n, 1.0]
        c = self.cam.position
        return c + d * (self.plane_x - c[0]) / d[0]

    def __call__(self, img: np.ndarray, du: int = 0, dv: int = 0, near=None):
        """(u, v, r_px, ball centre in the world, tape u, tape v), or None."""
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        # Vivid pink-magenta (the tape: H 176, S 153, V 218); not the red wires.
        m = ((H >= 155) | (H <= 2)) & (S > 110) & (V > 80)
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, _, st, cen = cv2.connectedComponentsWithStats(m)
        blobs = [i for i in range(1, n) if 60 <= st[i, cv2.CC_STAT_AREA] <= 4000]
        if near is not None:
            blobs.sort(key=lambda i: np.hypot(cen[i, 0] + du - near[0], cen[i, 1] + dv - near[1]))
        else:
            blobs.sort(key=lambda i: -st[i, cv2.CC_STAT_AREA])
        g = None
        for i in blobs[:3]:
            tu, tv = cen[i, 0], cen[i, 1]
            size = float(max(st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]))
            if g is None:
                g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 1.0).astype(np.float32)
            seeds = [self.r_rest] if self.r_rest else [0.6 * size, 0.9 * size, 1.3 * size]
            fit = None
            for r0 in seeds:
                off = self.offset if self.offset is not None else (0.0, 0.9 * r0)
                f = self.det.fit(g, tu + off[0], tv + off[1], r0)
                if f is None:
                    continue
                fu, fv, fr, cover, resid = f
                below = (fv - tv) / fr
                ok = (cover >= self.det.min_cover and resid <= max(self.det.max_resid, self.det.max_resid_frac * fr)
                      and 0.3 <= below <= 1.6 and abs(fu - tu) <= 0.9 * fr and self.det.r_min <= fr <= self.det.r_max
                      and (self.r_rest is None or abs(np.log(fr / self.r_rest)) < 0.25))
                if ok and (fit is None or cover - resid / fr > fit[3] - fit[4] / fit[2]):
                    fit = (fu, fv, fr, cover, resid)
            if fit is not None:
                u, v, r = fit[0] + du, fit[1] + dv, fit[2]
                p = self.cam.ball_in_world(u, v, r) if self.plane_x is None else self.world(u, v)
                self.how = "circle"
            elif self.plane_x is not None and self.offset is not None:
                u, v, r = tu + du + self.offset[0], tv + dv + self.offset[1], self.r_rest
                p = self.world(u, v)
                self.how = "tape"
            else:
                continue
            if not (0.10 <= np.hypot(p[0], p[1]) <= 0.50 and 0.03 <= p[2] <= 0.70):
                continue
            return u, v, r, p, tu + du, tv + dv
        return None


class BallStream:
    """The camera on its own thread: the ball in every frame (full frame
    until the rest point is known, then a window around it, which is ~4x
    faster), its 3D position, and the annotated view for the dashboard."""

    def __init__(self, cam: LensCam, live, overlay, tape: TapeTracker | None = None):
        from .stag_calibrate import facetime_index
        from .vision import Camera
        self.cam, self.live, self.overlay = cam, live, overlay
        # Looser on how much of the outline shows (the arm can be right
        # behind a hanging ball, and the string's tape sits on top) and
        # stricter on how round the rest is: the wrist servo's grille, the
        # one static thing that comes close, fits a circle 3-5x worse.
        self.det = BlackBallDetector(min_cover=0.45, max_resid=0.7, max_resid_frac=0.025)
        self.tape = tape
        self.camera = Camera(facetime_index())
        self.lock = threading.Lock()
        self.hist: collections.deque = collections.deque(maxlen=90)  # (t, p_world, u, v, r)
        self.window = None  # (x0, y0, x1, y1) to search, or None for the whole frame
        self.avoid = np.zeros((0, 3))  # points on the arm: no ball within AVOID_M of them
        self.fps = 0.0
        self._stop = False
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self):
        n, t_prev = 0, None
        while not self._stop:
            try:
                img, t, n = self.camera.read(after=n)
            except TimeoutError:
                continue
            w = self.window
            if self.tape is not None:
                x0, y0, x1, y1 = w if w is not None else (0, 0, img.shape[1], img.shape[0])
                last = self.hist[-1] if self.hist else None
                f = self.tape(np.ascontiguousarray(img[y0:y1, x0:x1]), x0, y0,
                              None if last is None else last[5:7])
                d = None
                entry = None
                if f is not None and (self.tape.plane_x is not None or self.tape.how == "circle"):
                    entry = (t, f[3], f[0], f[1], f[2], f[4], f[5])
            elif w is None:
                d = self.det(img)
                du = dv = 0
            else:
                x0, y0, x1, y1 = w
                d = self.det(np.ascontiguousarray(img[y0:y1, x0:x1]))
                du, dv = x0, y0
            if self.tape is None:
                entry = None
            if d is not None:
                u, v = d.u + du, d.v + dv
                p = self.cam.ball_in_world(u, v, d.r)
                in_reach = p[0] > 0.05 and 0.10 <= np.hypot(p[0], p[1]) <= 0.50 and 0.03 <= p[2] <= 0.60
                avoid = self.avoid
                on_arm = len(avoid) and np.linalg.norm(avoid - p, axis=1).min() < AVOID_M
                if in_reach and not on_arm:
                    entry = (t, p, u, v, d.r)
            with self.lock:
                if entry is not None:
                    self.hist.append(entry)
                if t_prev is not None:
                    self.fps = 0.9 * self.fps + 0.1 / max(t - t_prev, 1e-3)
                t_prev = t
            if self.live.due():
                self.live.frame(self.overlay(img, entry))

    def recent(self, span: float) -> list:
        with self.lock:
            if not self.hist:
                return []
            t_end = time.monotonic()
            return [h for h in self.hist if t_end - h[0] <= span]

    def latest(self, max_age: float = 0.15):
        r = self.recent(max_age)
        return r[-1] if r else None

    def still(self, span: float = 1.5, px: float = 1.5):
        """Median (p, u, v, r) if the ball has hung still for `span` s; with
        the tape, also sets the tracker's plane, rest radius and tape offset."""
        r = self.recent(span)
        if len(r) < 0.5 * span * 20 or r[-1][0] - r[0][0] < 0.8 * span:
            return None
        uvr = np.array([h[2:5] for h in r])
        if uvr[:, 0].std() > px or uvr[:, 1].std() > px:
            return None
        u, v, rr = np.median(uvr, 0)
        p = self.cam.ball_in_world(u, v, rr)
        if self.tape is not None:
            tape = np.median(np.array([h[5:7] for h in r]), 0)
            self.tape.plane_x, self.tape.r_rest = float(p[0]), float(rr)
            self.tape.offset = (float(u - tape[0]), float(v - tape[1]))
        return p, u, v, rr

    def close(self):
        self._stop = True
        self._t.join(timeout=2)
        self.camera.close()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gap", type=float, default=0.06,
                   help="m from the face up to the hanging ball's bottom, waiting: the tap's run-up")
    p.add_argument("--push", type=float, default=0.035,
                   help="m the tap's face is aimed past the ball's resting bottom: well past, so the paddle meets the "
                        "ball mid-stroke at speed, not slowing at the end of it")
    p.add_argument("--hold", type=float, default=0.12, help="s the tap is driven up before it is sent back")
    p.add_argument("--trigger", type=float, default=0.02, help="tap when the ball is less than this above rest (m)")
    p.add_argument("--min-rise", type=float, default=0.015,
                   help="m the ball must rise ABOVE where the face was aimed (rest + push) for a tap to count: "
                        "clear air, not the paddle shoving it up the string")
    p.add_argument("--wide", type=float, default=0.03, help="m off the rest point (sideways) beyond which no tap")
    p.add_argument("--min-interval", type=float, default=0.35, help="s between taps")
    p.add_argument("--rest-taps", type=int, default=0,
                   help="measure instead of bounce: this many single taps, each on the ball hanging still, "
                        "giving the paddle's real restitution (ball speed out / paddle speed in - 1)")
    p.add_argument("--torque", type=int, default=350, help="servo torque limit moving about, 0-1000 (350 = 35%%)")
    p.add_argument("--tap-torque", type=int, default=700,
                   help="torque limit while tapping: twice the acceleration of 35%%. A tap lasts ~0.1 s; the "
                        "servos' own overload cut-in needs 2 s above 80%%")
    p.add_argument("--cal", type=Path, default=None, help="hw.stag_calibrate run (default: the latest)")
    p.add_argument("--ball-only", action="store_true",
                   help="find the black ball alone, not as the circle under the pink tape")
    args = p.parse_args(argv)

    from lab.live import Live
    from sim.paddle import PADDLE_HOME, tagged_paddle
    from .so101 import SO101, SimCheck

    cal = args.cal or latest_cal()
    res, flip = load_cal(cal)
    cam = LensCam.from_cal(res)
    model = ArmModel(res, flip)
    out = OUT / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "w")
    live = Live("string_bounce", "String bounce: tap a hanging ball (real arm)",
                "The black ball hangs on a string; the paddle waits face-up under it and taps it up each time it "
                "falls back. Scripted, no policy: a test of the camera-to-arm loop. Yellow = ball, white cross = "
                "its resting point, cyan = the paddle face as the calibrated model puts it.", kind="hardware",
                max_fps=10)

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()
        live.log(s)

    S = {"phase": "starting", "H": None, "Huv": None, "face": None, "try": 0, "bounces": 0, "best": 0, "n_all": 0}

    def overlay(img, e):
        img = img.copy()
        if S["face"] is not None:
            c, n = S["face"]
            e1 = np.cross(n, [1, 0, 0])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(n, e1)
            a = np.linspace(0, 2 * np.pi, 40)
            ring = c + 0.075 * (np.outer(np.cos(a), e1) + np.outer(np.sin(a), e2))
            cv2.polylines(img, [cam.pixels(ring).astype(np.int32)], True, (255, 255, 0), 2)
        if S["Huv"] is not None:
            cv2.drawMarker(img, tuple(int(x) for x in S["Huv"]), (255, 255, 255), cv2.MARKER_CROSS, 24, 2)
        lines = [S["phase"], f"try {S['try']}: {S['bounces']} bounces   (best {S['best']})   "
                             f"camera {S['stream'].fps if S.get('stream') else 0:.0f} fps"]
        if S.get("speed") is not None:
            lines.append(f"last tap: paddle up at {S['speed']:.2f} m/s (about 0.75 needed for a 5 cm bounce)")
        if e is not None:
            cv2.circle(img, (int(e[2]), int(e[3])), int(e[4]), (0, 230, 255), 2)
            if S["H"] is not None:
                rel = (e[1] - S["H"]) * 1000
                lines.append(f"ball vs rest: up {rel[2]:+.0f} mm, sideways {np.hypot(rel[0], rel[1]):.0f} mm")
        else:
            lines.append("ball not seen")
        for k, s in enumerate(lines):
            for col, th in (((0, 0, 0), 4), ((255, 255, 255), 2)):
                cv2.putText(img, s, (12, 30 + 28 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, th, cv2.LINE_AA)
        if S["window"] is not None:
            x0, y0, x1, y1 = S["window"]
            cv2.rectangle(img, (x0, y0), (x1, y1), (90, 90, 90), 1)
        return img

    S["window"] = None
    tape = None if args.ball_only else TapeTracker(cam)
    stream = BallStream(cam, live, overlay, tape)
    S["stream"] = stream
    arm = SO101(check=SimCheck(paddle=tagged_paddle()), log=lambda s: None)
    a, b = arm.to_rad(arm.lo), arm.to_rad(arm.hi)
    lo = np.maximum(arm.check.lower, np.minimum(a, b) + 0.05)
    hi = np.minimum(arm.check.upper, np.maximum(a, b) - 0.05)
    lo[4], hi[4] = arm.check.lower[4], arm.check.upper[4]
    tries: list[dict] = []

    def plan(H):
        """(ready, strike, side, why) for rest point H: the face level under
        the ball, args.gap below it - or less, down to 20 mm, when the ball
        hangs low (a level face goes no lower than ~8 cm off the table)."""
        q_now = arm.q()
        strike_t = H - [0, 0, BALL_R - args.push]
        for gap in sorted({args.gap, 0.05, 0.04, 0.03, 0.02}, reverse=True):
            if gap > args.gap:
                continue
            ready_t = H - [0, 0, BALL_R + gap]
            best = None
            for side in ("hitting", "back"):
                for roll in (0.0, np.pi):
                    for q0 in (q_now, PADDLE_HOME):
                        q0 = q0.copy()
                        q0[4] = (q0[4] + roll + np.pi) % (2 * np.pi) - np.pi
                        qr, mm, deg = model.solve(ready_t, side, [q0], lo, hi)
                        if mm > 3 or deg > 3 or not arm.check.guard.is_safe(qr):
                            continue
                        qs, mm2, deg2 = model.solve(strike_t, side, [qr], lo, hi)
                        if mm2 > 3 or deg2 > 3 or not arm.check.path_ok(qr, qs):
                            continue
                        cost = abs(qr[4] - q_now[4]) + 0.2 * np.abs(qr[:4] - q_now[:4]).sum()
                        if best is None or cost < best[0]:
                            best = (cost, qr, qs, side)
            if best is not None:
                if gap < args.gap:
                    log(f"  hanging low: waiting {gap * 1000:.0f} mm under it, not {args.gap * 1000:.0f}")
                return best[1], best[2], best[3], ""
        reach = float(np.hypot(H[0], H[1]))
        if not 0.15 <= reach <= 0.40:
            return None, None, None, f"it is {reach * 100:.0f} centimetres from the base; hang it 15 to 40 out"
        need = 0.08 + 0.02 + BALL_R - H[2]
        if need > 0:
            return None, None, None, f"hang it about {np.ceil(need * 100):.0f} centimetres higher"
        return None, None, None, "can't get the face level under it there"

    def judge(rise, apexes, misses):
        """Score one tap by how high the ball went after it (m above rest):
        a bounce only if it cleared where the face was aimed by min_rise.
        Every tap's rise is plotted, bounce or not."""
        S["n_all"] += 1
        live.point("ball rise after each tap (mm above rest)", S["n_all"], rise * 1000)
        live.point("face aimed at (mm above rest)", S["n_all"], args.push * 1000)
        if rise >= args.push + args.min_rise:
            S["bounces"] += 1
            apexes.append(float(rise))
            return 0
        return misses + 1

    def tap_speed(trace, z_contact=None):
        """Peak upward speed of the face (m/s) over a tap's encoder trace;
        with z_contact, also its speed as it crossed that height on the way
        up (None if it never got there)."""
        if len(trace) < 3:
            return (None, None) if z_contact is not None else None
        t = np.array([x[0] for x in trace])
        z = np.array([model.face(q, side)[0][2] for _, q in trace])
        v = np.diff(z) / np.maximum(np.diff(t), 1e-4)
        if z_contact is None:
            return float(v.max())
        k = np.flatnonzero((z[:-1] < z_contact) & (z[1:] >= z_contact))
        return float(v.max()), (float(v[k[0]]) if len(k) else None)

    def rest_tap(H, qr, qs):
        """One tap on a ball hanging still, for the restitution: the face's
        speed as it reached the ball, how high the ball then went, and the
        ratio of the two - the ball leaves at u (1 + e) off a heavy paddle."""
        arm.write_ticks(ticks(qs))
        t0, trace = time.monotonic(), []
        while time.monotonic() - t0 < args.hold:
            try:
                trace.append((time.monotonic(), arm.q()))
            except Exception:
                pass
        arm.write_ticks(ticks(qr))
        peak_v, u = tap_speed(trace, H[2] - BALL_R)
        # The stroke itself, for seeing what the paddle actually did.
        ztr = [(round(t_ - t0, 4), round(float(model.face(q_, side)[0][2] - (H[2] - BALL_R)) * 1000, 1))
               for t_, q_ in trace]
        for _ in range(int(0.3 / 0.004)):  # and on after the paddle is sent back
            try:
                ztr.append((round(time.monotonic() - t0, 4),
                            round(float(model.face(arm.q(), side)[0][2] - (H[2] - BALL_R)) * 1000, 1)))
            except Exception:
                pass
        rise, t1 = -np.inf, time.monotonic()
        while time.monotonic() - t1 < 1.2:
            e = stream.latest()
            if e is not None:
                rise = max(rise, e[1][2] - H[2])
            time.sleep(0.005)
        try:
            volts = float(arm.voltages().min())
        except Exception:
            volts = None
        rec = {"peak_face_speed": peak_v, "face_speed_at_ball": u, "rise_mm": round(rise * 1000, 1),
               "hold_s": args.hold, "supply_v": volts,
               "face_mm_above_ball_bottom": ztr}  # (s since the tap, mm): 0 is where the face meets the ball
        if u and u > 0.05 and rise > 0:
            v_out = float(np.sqrt(2 * 9.81 * rise))
            rec |= {"ball_speed_out": round(v_out, 3), "e_effective": round(v_out / u - 1, 3)}
        return rec


    def ticks(q):
        return arm.to_ticks(q)

    def wait_hanging():
        """The rest point, once the ball hangs still; re-found every try."""
        S["phase"] = "let the ball hang still"
        S["window"] = stream.window = None
        if stream.tape is not None:  # found afresh every try: the ball may have been moved
            stream.tape.plane_x = stream.tape.r_rest = stream.tape.offset = None
        with stream.lock:
            stream.hist.clear()
        say("Let the ball hang still.")
        while True:
            s = stream.still()
            if s is not None:
                return s
            time.sleep(0.1)

    try:
        log(f"calibration {cal}")
        log(f"supply {arm.check_supply():.1f} V")
        arm.configure(acceleration=30, torque_limit=args.torque)
        arm.torque(True)
        S["phase"] = "unfolding"
        arm.unfold()
        arm.move_to(PADDLE_HOME, speed=0.4)
        stream.avoid = model.arm_points(arm.q())
        H_prev, qr = None, None
        while True:
            H, u, v, r = wait_hanging()
            if H_prev is None or np.linalg.norm(H - H_prev) > 0.008:
                qr_new, qs, side, why = plan(H)
                if qr_new is None:
                    S["phase"] = why
                    log(f"rest point {np.round(H * 1000).astype(int)} mm: {why}")
                    say(why, wait=True)
                    time.sleep(2.0)
                    continue
                log(f"rest point {np.round(H * 1000).astype(int)} mm (r {r:.1f} px); {side} face up, "
                    f"waiting {args.gap * 1000:.0f} mm under it")
                S["phase"] = "moving under it"
                arm.configure(acceleration=30, torque_limit=args.torque)
                pre = qr_new - [0, 0.05, 0.05, 0.05, 0]
                arm.move_to(pre, speed=0.4)
                arm.move_to(qr_new, speed=0.2)
                time.sleep(1.5)
                qr, H_prev = qr_new, H
                S["face"] = model.face(arm.q(), side)
                stream.avoid = model.arm_points(arm.q())
                # The tap is a single goal at the servos' own top speed and
                # acceleration; the waiting pose likewise.
                arm.configure(acceleration=0, torque_limit=args.tap_torque)
            S["H"], S["Huv"] = H, (u, v)
            S["window"] = stream.window = (int(max(0, u - 200)), int(max(0, v - 420)),
                                           int(min(1280, u + 200)), int(min(720, v + 160)))
            S["try"] += 1
            S["bounces"] = 0
            say("Go.")
            S["phase"] = "bouncing"
            t_try = time.monotonic()
            last_tap = -np.inf
            misses = 0
            taps, apexes, speeds = [], [], []
            t_seen = time.monotonic()
            if args.rest_taps:
                S["phase"] = "measuring: one tap each time the ball hangs still"
                results = []
                while len(results) < args.rest_taps:
                    rec = stream.recent(0.6)
                    if len(rec) >= 6:
                        P = np.array([h[1] for h in rec])
                        if P.std(0).max() < 0.002 and np.linalg.norm(P.mean(0) - H) < 0.008:
                            r = rest_tap(H, qr, qs)
                            results.append(r)
                            k = len(results)
                            S["n_all"] = k
                            if r.get("face_speed_at_ball"):
                                live.point("paddle speed reaching the ball (m/s)", k, r["face_speed_at_ball"])
                            live.point("ball rise (mm)", k, r["rise_mm"])
                            if "e_effective" in r:
                                live.point("effective restitution", k, r["e_effective"])
                            log(f"tap {k}: face {r['face_speed_at_ball']} m/s at the ball (peak "
                                f"{r['peak_face_speed']:.2f}), ball rose {r['rise_mm']} mm, "
                                f"e {r.get('e_effective')}")
                            (out / "rest_taps.json").write_text(json.dumps(results, indent=1))
                            S["phase"] = f"measuring: {k}/{args.rest_taps} taps"
                            time.sleep(1.0)
                    time.sleep(0.02)
                es = [r["e_effective"] for r in results if "e_effective" in r]
                us = [r["face_speed_at_ball"] for r in results if r.get("face_speed_at_ball")]
                log(f"restitution over {len(es)} taps: median {np.median(es) if es else float('nan'):.2f} "
                    f"(range {min(es, default=float('nan')):.2f}-{max(es, default=float('nan')):.2f}); paddle at "
                    f"the ball median {np.median(us) if us else float('nan'):.2f} m/s")
                live.status(e_median=round(float(np.median(es)), 3) if es else None, taps=len(results))
                say("Measured. Done.", wait=True)
                raise KeyboardInterrupt
            pending = None  # (t of the tap, highest the ball has been since)
            end = ""
            while True:
                now = time.monotonic()
                e = stream.latest()
                if e is None:
                    if now - t_seen > 3.0:
                        end = "lost sight of the ball"
                        break
                    time.sleep(0.005)
                    continue
                t_seen = now
                rel = e[1] - H
                if pending is not None:
                    pending[1] = max(pending[1], rel[2])
                    if now - pending[0] > 0.9:  # judged: did that tap send it up?
                        misses = judge(pending[1], apexes, misses)
                        pending = None
                        if misses >= 3:
                            end = "three taps in a row without a bounce"
                            break
                if np.hypot(rel[0], rel[1]) > 2 * args.wide and now - last_tap > 3.0:
                    end = "the ball swung away"
                    break
                rec = stream.recent(0.15)
                vz = 0.0
                if len(rec) >= 2 and rec[-1][0] - rec[0][0] > 0.03:
                    vz = (rec[-1][1][2] - rec[0][1][2]) / (rec[-1][0] - rec[0][0])
                if (pending is None or now - pending[0] > 0.5) and now - last_tap > args.min_interval \
                        and np.hypot(rel[0], rel[1]) < args.wide and rel[2] < args.trigger and vz < 0.1:
                    if pending is not None:  # a tap judged early: the ball came back sooner than 0.9 s
                        misses = judge(pending[1], apexes, misses)
                    arm.write_ticks(ticks(qs))
                    t0, trace = time.monotonic(), []
                    while time.monotonic() - t0 < args.hold:  # the encoders as fast as the bus goes
                        try:
                            trace.append((time.monotonic(), arm.q()))
                        except Exception:
                            pass
                    arm.write_ticks(ticks(qr))
                    speed = tap_speed(trace)
                    if speed is not None:
                        S["speed"] = speed
                        live.point("paddle face speed on the way up (m/s)", S["n_all"] + 1, speed)
                        speeds.append(speed)
                    last_tap = time.monotonic()
                    taps.append(last_tap - t_try)
                    pending = [last_tap, -np.inf]
                    if misses >= 3:
                        end = "three taps in a row without a bounce"
                        break
                time.sleep(0.003)
            n = S["bounces"]
            S["best"] = max(S["best"], n)
            dur = time.monotonic() - t_try
            tries.append({"try": S["try"], "bounces": n, "seconds": round(dur, 2), "end": end,
                          "rest_mm": np.round(H * 1000, 1).tolist(), "taps_s": np.round(taps, 3).tolist(),
                          "apex_mm": np.round(np.array(apexes) * 1000, 1).tolist(), "push": args.push,
                          "face_speed_m_s": np.round(speeds, 3).tolist(), "tap_torque": args.tap_torque,
                          "gap": args.gap, "hold": args.hold, "trigger": args.trigger})
            (out / "tries.json").write_text(json.dumps(tries, indent=1))
            live.point("bounces per try", S["try"], n)
            live.status(tries=len(tries), best=S["best"], last=n,
                        mean=round(float(np.mean([t["bounces"] for t in tries])), 2))
            log(f"try {S['try']}: {n} bounces in {dur:.1f} s ({end}); apex "
                f"{np.round(np.array(apexes) * 1000).astype(int).tolist()} mm")
            S["phase"] = f"try {S['try']} over: {n} bounces"
            arm.write_ticks(ticks(qr))
            say(f"{n} bounce{'s' if n != 1 else ''}.", wait=True)
    except KeyboardInterrupt:
        pass
    finally:
        S["phase"] = "done: folding"
        try:
            arm.configure(acceleration=30, torque_limit=args.torque)
            arm.hold()
            arm.fold()
        finally:
            arm.torque(False)
            stream.close()
            live.done(tries=len(tries), best=S["best"])
            say("Done. The arm is folded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
