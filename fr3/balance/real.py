"""Balance 3 on the real FR3: Camera A finds the ball, the policy answers once per beat, the wrist tilts the paddle.

    .venv/bin/python -m fr3.balance.real --shadow --seconds 30                    # tracks and asks, never moves the arm
    .venv/bin/python -m fr3.balance.real --go --confirm "at the e-stop" --seconds 20

Run from tmux (camera permission) with fr3.cams.stream stopped (one process per camera). The arm must already be
at Balance 3's home (j6 +90: the racket is bolted on turned) and still; this never moves it there.

What moves, and how far:
  - joints 4 and 6 only; the other four are held at home exactly, whatever the policy says
  - at most the policy's own tilt (6 deg) from home, and the client's limits allow 8 deg, no more
  - at most 20 deg/s (the speed Balance 3 practised at the bottom of its range), the client's acceleration limit
  - each answer is used from the next beat on, as in training; three missed beats in a row stop the run
Before: if the arm is not at Balance 3's home, it goes there first along a straight joint path checked in sim, 10 deg/s.
It waits (paddle level) up to WAIT_S for a ball to be dropped on, then balances until the ball is gone for FELL_S
(fell off; the policy levels the paddle after 0.35 s), the time is up, any controller fault or e-stop, three missed
beats, or Ctrl-C. Then it eases back to level home and leaves servo mode; the arm stays at home.

The dashboard's Camera A picture shows the tracker's overlay with the tilt asked; every beat is logged to
out/fr3/balance/real/<time>.jsonl.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from fr3.cams import ball as B
from fr3.dash import paths, runtime

from . import core
from .beats import Beats

POLICY = "fr3-balance3-50ms"
HOST = "192.168.57.2"
PORTS = {"xmlrpc": 20003, "cnde": 20005, "udp": 20007, "tcp": 8080}
TICK = 0.01  # s, how often the target is re-sent between beats (the client brakes after 0.10 s without one)
MOVES = (3, 5)  # joints 4 and 6
ROOM_DEG = 8.0  # the client's limits: home +- this on joints 4 and 6, +- 0.5 on the rest
VEL, ACC = 20.0, 200.0  # deg/s, deg/s^2
FELL_S = 1.0  # s without the ball, after it was seen: it fell off, the run ends
ON_S = 0.3  # s the ball must stay in view before it counts as arrived: a glimpse (a hand carrying it past, a bounce off)
GAP_S = 0.2  # is not a ball on the paddle, and must not end the run as "fell off" (2026-12-06: two runs ended so)
WAIT_S = 90.0  # s to wait for the first ball (dropped on by hand)
EXPOSURE, GAIN = 800, 190  # 10 ms: what the ball's colours (out/fr3/cams/ball_colour.json) were measured at
OUT = paths.ROOT / "out" / "fr3" / "balance" / "real"


def safe(q_rad, home_rad) -> np.ndarray:
    """What is sent: home, with only joints 4 and 6 changed, by at most the policy's tilt."""
    out = np.array(home_rad, float)
    for j in MOVES:
        out[j] = home_rad[j] + np.clip(q_rad[j] - home_rad[j], -core.TILT, core.TILT)
    return out


class Runner:
    """One run. `frame()` -> (t, BGR) newest picture; `joints()` -> (q rad, qd rad/s); `send(q rad)` or None (shadow)."""

    def __init__(self, policy, paddle: B.Paddle, frame, joints, send=None, beat=0.05, colours=None, log=None, show=None,
                 rec=None):
        self.pol, self.p, self.frame, self.joints, self.send = policy, paddle, frame, joints, send
        self.tr = B.Tracker(paddle, colours)
        self.beats, self.log, self.show = Beats(beat), log, show
        self.home = np.asarray(policy.home, float)
        self.goal, self.answer, self.res, self.last_frame = self.home.copy(), None, None, None
        self.seen_t, self.why, self.t = 0.0, "", 0.0
        self.first_t = None  # when the ball arrived (seen for ON_S): the time kept is counted from its first sighting
        self.cand_t = None  # the first sighting of a ball that has not stayed ON_S yet
        self.rec, self.frame_k, self.beat_k = rec, -1, -1  # rec: fr3.balance.debuglog.Recorder, every frame and beat

    def obs(self, t, q, qd):
        b = self.res.get("base") if self.res else None
        return runtime.observation(t, q, qd, self.home, np.zeros(3), self.p.T_bc[:3, 3], b)

    def step(self, t) -> str:
        """One tick at time t (s from the start). Returns why to stop, or ''."""
        self.t = t
        q, qd = self.joints()
        ft, img = self.frame()
        if img is not None and ft != self.last_frame:  # every new picture: the tracker keeps its window
            self.last_frame = ft
            self.res = self.tr.step(img, q)
            self.frame_k += 1
            if self.rec is not None:
                self.rec.frame(self.frame_k, ft, img, q, self.res)
            if self.res["px"] is not None:
                if self.first_t is None:
                    if self.cand_t is None or t - self.seen_t > GAP_S:
                        self.cand_t = t  # a new sighting
                    if t - self.cand_t >= ON_S:
                        self.first_t = self.cand_t
                self.seen_t = t
        if self.beats.due(t):
            ready = self.beats.tick(t, self.answer, True)  # the answer from the last beat takes effect now
            if self.beats.goal is not None:
                self.goal = safe(self.beats.goal, self.home)
            self.beat_k += 1
            think = None
            if ready:
                t0 = time.perf_counter()
                self.answer = np.asarray(self.pol.act(self.obs(t, q, qd)), float)
                think = time.perf_counter() - t0
                self.beats.think.append(think)
            if self.rec is not None:
                self.rec.beat(t, self.beat_k, self.frame_k, q, self.goal, self.answer if ready else None, think)
            if self.log:
                f = self.res.get("face") if self.res else None
                self.log({"t": round(t, 3), "ball_face_mm": None if f is None else [round(1e3 * v, 1) for v in f],
                          "goal_tilt_deg": np.degrees(self.goal[list(MOVES)] - self.home[list(MOVES)]).round(2).tolist(),
                          "q_tilt_deg": np.degrees(q[list(MOVES)] - self.home[list(MOVES)]).round(2).tolist(),
                          "find_ms": None if not self.res else round(self.res["ms"], 2),
                          "think_ms": round(1e3 * self.beats.think[-1], 3) if self.beats.think else None})
        if self.send is not None:
            self.send(self.goal)
        if self.show and img is not None:
            self.show(img, q, self.res, self)
        if self.beats.stop_why():
            return self.beats.stop_why()
        if self.first_t is None:
            return f"no ball within {WAIT_S:g} s" if t > WAIT_S else ""
        if t - self.seen_t > FELL_S:
            return f"the ball fell off: kept {self.kept():.1f} s"
        return ""

    def kept(self) -> float:
        return 0.0 if self.first_t is None else self.seen_t - self.first_t


def move_home(host, confirm, home_rad) -> None:
    """Straight joint path to home at 10 deg/s, checked in sim first (links kept 10 mm apart: home itself has two
    wrist links 12 mm apart). Refuses if the path is not clear."""
    from fr3.cams import calibrate as C
    rig = C.RealRig(host, B.cam_uid(), B.CAM, 10.0)
    q = rig.joints()
    if np.abs(np.degrees(q - home_rad)).max() <= 1.0:
        return
    C.KEEP_AWAY, C.J1_SPAN = 0.010, 999.0
    P = C.Planner(0)
    P.begin(q)
    if not (P.clear(home_rad) and P.way_clear(q, home_rad)):
        raise SystemExit(f"the straight path from {np.degrees(q).round(1)} to home is not clear in sim: move it by hand")
    print(f"going home from {np.degrees(q).round(1)}", flush=True)
    lo, hi = np.minimum(np.degrees(q), np.degrees(home_rad)) - 5, np.maximum(np.degrees(q), np.degrees(home_rad)) + 5
    rig.start_keeper()
    rig.start_arm(lo, hi, confirm)
    try:
        rig.move([home_rad])
    finally:
        rig.close()
    time.sleep(0.5)


def load_policy(pid=POLICY):
    card = paths.read_json(paths.POLICIES / pid / "card.json")
    pol = runtime.load(card)
    if getattr(pol, "home", None) is None:
        raise SystemExit(f"{pid} has no home of its own: this runner is for Balance 3 (racket turned)")
    return card, pol


def main(argv=None) -> int:
    from fr3.comms.client import STATE_NAMES, Client, CommsError, Config, Limits, StateStream
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--shadow", action="store_true", help="track and ask the policy; never move the arm")
    g.add_argument("--go", action="store_true", help="move joints 4 and 6")
    ap.add_argument("--confirm", default="")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--policy", default=POLICY)
    ap.add_argument("--host", default=HOST)
    ap.add_argument("--status", help="write the run's status here twice a second (the dashboard reads it)")
    ap.add_argument("--no-record", action="store_true", help="skip the per-frame debug record (fr3.balance.debuglog)")
    a = ap.parse_args(argv)
    card, pol = load_policy(a.policy)
    beat = card["deploy"]["beat_ms"] / 1000
    home = np.asarray(pol.home, float)
    paddle = B.Paddle()
    print(f"{a.policy}, beat {1e3 * beat:.0f} ms, calibration {paddle.file.name}, {'SHADOW (arm still)' if a.shadow else 'LIVE'}")

    if a.go:
        move_home(a.host, a.confirm, home)
    st = StateStream(a.host, PORTS["cnde"], STATE_NAMES, 8)
    end = time.monotonic() + 2
    while not st.latest:
        if time.monotonic() > end:
            raise SystemExit("no state from the controller")
        time.sleep(0.01)
    s = st.latest[1]
    q_now = np.radians(s["actual_joint_pos"])
    if np.abs(np.degrees(q_now - home)).max() > 1.0:
        raise SystemExit(f"the arm is not at Balance 3's home {np.degrees(home).round(1)} (it is at "
                         f"{np.degrees(q_now).round(1)}): move it there first")
    if s["main_code"] or s["emergency_stop"] or not s["rbt_enable_state"]:
        raise SystemExit("the arm reports a fault, an e-stop, or is disabled")

    # The camera and the tracker's slow first picture (about 0.25 s) before the client starts: once it streams, it
    # stops by itself after 0.5 s without a target (2026-12-06, the first live try).
    # Set every run: bouncing leaves the camera at 5 ms, half as bright, too dark for these colours (2026-12-16).
    from fr3.bounce.real import set_exposure
    set_exposure(B.cam_uid(), EXPOSURE, GAIN)
    cam, _ = B._open(a.host)
    warm = B.Tracker(paddle, B.load_colours())
    for _ in range(3):
        warm.step(cam.latest()[1], q_now)

    c = None
    if a.go:
        hd = np.degrees(home)
        room = np.array([0.5, 0.5, 0.5, ROOM_DEG, 0.5, ROOM_DEG])
        cfg = Config(transport="udp", legacy_start=True, track_deg=4.0, stale_state=0.25,
                     limits=Limits(lo=tuple(hd - room), hi=tuple(hd + room), vel=VEL, acc=ACC))
        rpc = __import__("fr3.comms.client", fromlist=["rpc_proxy"]).rpc_proxy(a.host, PORTS["xmlrpc"], 2)
        mode0 = st.latest[1]["robot_mode"]
        if mode0 != 0:
            rpc.Mode(0)
            time.sleep(0.3)
        st.close()  # the controller serves one state stream: the client opens its own
        st = None
        c = Client(a.host, ports=PORTS, dry_run=False, confirm=a.confirm, cfg=cfg)
        try:
            c.connect().start()
        except Exception:
            if mode0 != 0:
                rpc.Mode(mode0)
            raise

    OUT.mkdir(parents=True, exist_ok=True)
    logf = open(OUT / (time.strftime("%Y%m%d-%H%M%S") + ("-shadow" if a.shadow else "") + ".jsonl"), "w")
    shown = [0.0]

    def show(img, q, res, run):
        now = time.monotonic()
        if now - shown[0] < 0.2:
            return
        shown[0] = now
        tilt = np.degrees(run.goal[list(MOVES)] - home[list(MOVES)])
        B._write(B.draw(img, q, paddle, res, f"{'shadow' if a.shadow else 'LIVE'} tilt j4 {tilt[0]:+.1f} j6 {tilt[1]:+.1f}"))

    def joints():
        s = (c.state if c else st).latest[1]
        return np.radians(s["actual_joint_pos"]), np.radians(s["actual_joint_vel"])

    send = None
    if c:
        send = lambda q: c.set_target(np.degrees(q).tolist())
    rec = None
    if not a.no_record:
        from .debuglog import Recorder, new_run_dir
        rec = Recorder(new_run_dir("shadow" if a.shadow else "live"), paddle, home_rad=home)
        print("debug record:", rec.dir.relative_to(paths.ROOT), flush=True)
    run = Runner(pol, paddle, cam.latest, joints, send, beat, B.load_colours(), lambda r: logf.write(json.dumps(r) + "\n"), show, rec)
    pol.reset(run.obs(0.0, *joints()))
    t0, why, said = time.monotonic(), "", 0.0

    def status(phase):
        if not a.status:
            return
        f = run.res.get("face") if run.res else None
        st = {"phase": phase, "t": round(time.monotonic() - t0, 1), "kept_s": round(run.kept(), 1),
              "ball_on": bool(run.res and run.res.get("px") is not None), "beats": run.beats.state(),
              "off_mm": None if not f else round(1e3 * float(np.hypot(f[0], f[1])))}
        Path(a.status).parent.mkdir(parents=True, exist_ok=True)
        Path(a.status).with_suffix(".part").write_text(json.dumps(st))
        Path(a.status).with_suffix(".part").replace(a.status)
    try:
        while True:
            t = time.monotonic() - t0
            if t >= a.seconds:
                why = "time is up"
                break
            if c and c.fault:
                why = f"controller: {c.fault}"
                break
            why = run.step(t)
            if why:
                break
            if time.monotonic() - said > 0.5:
                status("waiting for a ball" if run.first_t is None else "balancing")
                said = time.monotonic()
            time.sleep(max(0.0, TICK - (time.monotonic() - t0 - t)))
    except CommsError as e:  # the client refused a target (keep-out guard) or stopped: the arm is braking already
        why = f"controller: {c.fault if c is not None and c.fault else e}"
    except KeyboardInterrupt:
        why = "Ctrl-C"
    finally:
        if c and not c.fault:  # ease back to level home, then leave servo mode
            try:
                end = time.monotonic() + 1.5
                while time.monotonic() < end:
                    c.set_target(np.degrees(home).tolist())
                    time.sleep(TICK)
            except Exception as e:  # noqa: BLE001
                print("could not ease home:", e)
        if c:
            c.stop()
            if mode0 != 0:
                rpc.Mode(mode0)
        cam.stop()
        if rec is not None:
            rec.close()
        if st is not None:
            st.close()
        logf.close()
    b = run.beats.state()
    status("done: " + why)
    line = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "target": "shadow" if a.shadow else "real",
            "seconds": round(run.t, 1), "kept_s": round(run.kept(), 1), "why": why, "beats": b["updates"],
            "missed": b["missed"], "think_ms": b["think_ms"], "log": str(Path(logf.name).relative_to(paths.ROOT)),
            "record": None if rec is None else str(rec.dir.relative_to(paths.ROOT)),
            "calibration": paddle.file.name, "kind": "real"}
    with open(paths.POLICIES / a.policy / "runs.jsonl", "a") as fh:
        fh.write(json.dumps(line) + "\n")
    print(f"kept the ball {run.kept():.1f} s")
    print(f"stopped: {why}. {b['updates']} beats, {b['missed']} missed, thinking {b['think_ms']} ms (worst {b['think_worst_ms']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
