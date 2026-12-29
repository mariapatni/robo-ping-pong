"""How old is each camera's picture when it reaches us? Measured against the arm's own clock.

    .venv/bin/python -m fr3.cams.delay --sim                                   # proof: finds a known delay, no hardware
    .venv/bin/python -m fr3.cams.delay --go --confirm "at the e-stop"          # real: the wrist rocks +-6 deg for 20 s

Why: every ball picture is dated `arrival - ARRIVAL` (fr3.bounce.real, fr3.cams.flight); ARRIVAL = 24 ms has never
been measured (fr3-camera-checks is a guess). In sim a 4 ms dating error costs a third of the hits (2026-12-09).

How (real):
  1. The arm glides to the bounce home (checked in sim, 10 deg/s). Take the ball off the paddle first.
  2. Both cameras run at 80 fps; a thread per camera finds the racket's printed STags (id 8 front, 9 lid) in the newest
     picture and keeps (arrival time, AVFoundation's own stamp, corners). No pictures are kept.
  3. The wrist (joint 6) rocks about home: 4 deg at 0.7 Hz + 2 deg at 1.9 Hz (two tones: no single period to alias),
     40 deg/s at most, for 20 s. The arm's state stream carries the controller's own microsecond clock (timestamp_us)
     with every joint reading.
  4. Controller clock -> Mac clock: the lower edge of (Mac receipt - controller stamp), a line, since the fastest
     packets are the least delayed. Its spread is reported.
  5. For each camera: slide the joint-6 curve in time; at each shift, fit what the camera saw (tag centre u, v and the
     tag's turn in the picture) as a quadratic of the joint angle; the shift with the least misfit is the camera's
     delay: arrival minus when the picture was really taken. Also AVFoundation's stamp minus that, and A minus B.

What it gives: ARRIVAL for each camera (fr3.bounce.real, fr3.cams.flight), the sim's cam_lat and stamp_ms.
The encoders are the reference: their own read-out lag (well under a millisecond on the controller) is not removed.
Nor is the cable's quickest packet (no clock matching can see a delay every packet has): the delays come out short
by that, ~0.1-0.3 ms on the direct cable (the proof below builds in 0.3 ms and finds the delays 0.1-0.75 ms short).
"""

from __future__ import annotations

import argparse
import bisect
import json
import threading
import time

import numpy as np

from fr3.dash import paths

OUT = paths.ROOT / "out" / "fr3" / "cams" / "delay"
JOINT = 5                                   # joint 6 (index 5): turns the racket
TONES = [(4.0, 0.7), (2.0, 1.9)]            # (deg, Hz)
SECONDS = 20.0
SHIFTS_MS = np.arange(0.0, 150.0, 0.25)     # delays tried


def rock(t: float) -> float:
    """Joint-6 offset from home, deg, starting and ending at rest (a 1 s fade in and out)."""
    fade = min(1.0, t, max(0.0, SECONDS - t))
    fade = fade * fade * (3 - 2 * fade)
    return fade * sum(a * np.sin(2 * np.pi * f * t) for a, f in TONES)


# -- the sums (shared by --sim and the real run) ---------------------------------------------------------------

def clock_map(mac_s, ctl_us) -> dict:
    """Controller microseconds -> Mac seconds. Each packet arrives a little after it was stamped; the least delayed
    ones (lowest 5% after a first line fit) set the line: mac = a + b * ctl."""
    mac, ctl = np.asarray(mac_s, float), np.asarray(ctl_us, float) * 1e-6
    c0 = ctl - ctl[0]
    b, a = np.polyfit(c0, mac, 1)
    for _ in range(3):
        r = mac - (a + b * c0)
        low = r <= np.percentile(r, 5)
        b, a = np.polyfit(c0[low], mac[low], 1)
    r = mac - (a + b * c0)
    return {"a": float(a - b * ctl[0]), "b": float(b), "net_ms": [round(float(np.percentile(r, p)) * 1e3, 3) for p in (50, 95, 99)]}


def to_mac(m: dict, ctl_us) -> np.ndarray:
    return m["a"] + m["b"] * np.asarray(ctl_us, float) * 1e-6


def tag_signal(corners) -> np.ndarray:
    """What a picture says about the racket: tag centre (u, v) and the direction of its top edge (deg)."""
    c = np.asarray(corners, float).reshape(4, 2)
    u, v = c.mean(0)
    e = c[1] - c[0]
    return np.array([u, v, np.degrees(np.arctan2(e[1], e[0]))])


def fit_delay(t_cam, s_cam, t_arm, q_arm, shifts_ms=SHIFTS_MS) -> dict:
    """The shift d with which the camera's signals are best explained by the joint angle at (t_cam - d)."""
    t_cam, s, t_arm, q = map(lambda x: np.asarray(x, float), (t_cam, s_cam, t_arm, q_arm))
    s = (s - s.mean(0)) / np.maximum(s.std(0), 1e-9)
    keep = s.std(0) > 0
    s = s[:, keep] if keep.any() else s
    cost = []
    for d in shifts_ms * 1e-3:
        tt = t_cam - d
        ok = (tt >= t_arm[0]) & (tt <= t_arm[-1])
        x = np.interp(tt[ok], t_arm, q)
        A = np.c_[np.ones_like(x), x, x * x]
        res = s[ok] - A @ np.linalg.lstsq(A, s[ok], rcond=None)[0]
        cost.append(float((res ** 2).mean()))
    cost = np.array(cost)
    i = int(np.argmin(cost))
    d = shifts_ms[i]
    if 0 < i < len(cost) - 1:  # parabola through the three around the least
        c0, c1, c2 = cost[i - 1:i + 2]
        den = c0 - 2 * c1 + c2
        if den > 0:
            d = d + 0.5 * (c0 - c2) / den * (shifts_ms[1] - shifts_ms[0])
    # how sure: the shifts whose misfit is within the frame-noise of the best (a rough 1-sigma)
    n = len(t_cam)
    near = shifts_ms[cost <= cost[i] * (1 + 2.0 / max(n, 1) ** 0.5)]
    return {"delay_ms": round(float(d), 2), "spread_ms": round(float(near.max() - near.min()) / 2, 2), "frames": n,
            "misfit": round(float(cost[i]), 5), "curve": [round(float(c), 5) for c in cost[::8]]}


# -- the proof without hardware ----------------------------------------------------------------------------------

def sim_proof(seed=0) -> dict:
    """Fake arm packets (8 ms, stamped by the controller's clock, which runs 30 ppm fast and is 1234.5 s off, arriving
    0.3-3 ms late) and two cameras (80 fps, not in step; each picture's tag signals a smooth unknown function of the
    joint angle plus pixel noise; arriving 27.3 ms and 31.8 ms after the picture was taken, +-2 ms jitter; the
    finder keeps only some pictures). The sums must give back both delays within 1 ms (4 ms of error costs a third
    of the hits in sim; the built-in 0.3 ms quickest packet makes them come out a little short)."""
    r = np.random.default_rng(seed)
    T = np.arange(0.0, SECONDS + 1.0, 0.008)
    q = np.array([rock(t) for t in T]) + r.normal(0, 0.002, len(T))
    ctl_us = (1234.5 + T * (1 + 30e-6)) * 1e6
    mac = T + 0.0003 + r.exponential(0.0008, len(T)) + r.uniform(0, 0.002, len(T)) * (r.random(len(T)) < 0.2)
    m = clock_map(mac, ctl_us)
    t_arm = to_mac(m, ctl_us)
    out = {"clock": m}
    truth = {"elp-a": 0.0273, "elp-b": 0.0318}
    for k, (lab, lat) in enumerate(truth.items()):
        shot = np.arange(r.uniform(0, 0.0125), SECONDS, 0.0125)
        shot = shot[r.random(len(shot)) < 0.6]  # the finder keeps up with ~60% of pictures
        qa = np.array([rock(t) for t in shot])
        sig = np.c_[640 + 9.0 * qa + 0.15 * qa ** 2, 360 - 4.0 * qa, 12 + (1.0 + 0.3 * k) * qa]
        sig += r.normal(0, [0.4, 0.4, 0.3], sig.shape)
        arrive = shot + lat + r.uniform(-0.002, 0.002, len(shot))
        f = fit_delay(arrive, sig, t_arm, q)
        f.pop("curve")
        out[lab] = {**f, "truth_ms": round(lat * 1e3, 2), "error_ms": round(f["delay_ms"] - lat * 1e3, 2)}
    out["pass"] = all(abs(out[l]["error_ms"]) < 1.0 for l in truth)
    return out


# -- the real run ------------------------------------------------------------------------------------------------

class Watch(threading.Thread):
    """One camera: find the racket's tags in the newest picture, again and again; keep times and corners only."""

    def __init__(self, cam, label):
        super().__init__(daemon=True)
        self.cam, self.label, self.rows, self.on, self.n = cam, label, [], True, 0

    def run(self):
        from .calibrate import detect
        last = None
        while self.on:
            t, img = self.cam.latest()
            if t is None or t == last:
                time.sleep(0.001)
                continue
            last = t
            i = bisect.bisect_left(self.cam.recv, t)
            pts = self.cam.pts_list[i] if i < len(self.cam.pts_list) and self.cam.recv[i] == t else None
            tags = {int(mid): np.asarray(c).reshape(4, 2).tolist() for mid, c in detect(img)}
            self.n += 1
            if tags:
                self.rows.append({"recv": t, "pts": pts, "tags": tags})


def real(a) -> dict:
    from fr3.bounce import sim as BS
    from fr3.comms import client as CL
    from fr3.comms.client import CONFIRM, Client, Config, Limits, rpc_proxy
    from .avcam import AvCam
    from .stereo_calib import present_uids  # unique ids, never indices

    if a.confirm != CONFIRM:
        raise SystemExit(f"the arm moves: pass --confirm {CONFIRM!r}")
    home = np.asarray(BS.geometry().home, float)
    from fr3.balance.real import move_home
    move_home(a.host, a.confirm, home)

    uids = present_uids()
    cams = {lab: AvCam("id:" + uids[lab], 1280, 720, 80.0, label=lab).start() for lab in ("elp-a", "elp-b")}
    end = time.monotonic() + 15
    while min(len(c.recv) for c in cams.values()) < 40:
        if time.monotonic() > end:
            raise SystemExit("a camera sent no pictures: stop fr3.cams.stream; run in tmux")
        time.sleep(0.05)
    watch = {lab: Watch(c, lab) for lab, c in cams.items()}
    for w in watch.values():
        w.start()
    time.sleep(1.0)
    seen = {lab: sorted({m for r in w.rows for m in r["tags"]}) for lab, w in watch.items()}
    if not all(seen.values()):
        for c in cams.values():
            c.stop()
        raise SystemExit(f"at the bounce home a camera sees no racket tag: {seen}. Nothing moved.")

    # the controller's clock rides along with every joint reading (the client asks for these fields at connect)
    CL.STATE_NAMES = CL.STATE_NAMES + ["timestamp_us"]
    hd = np.degrees(home)
    room = np.zeros(6)
    room[JOINT] = sum(x for x, _ in TONES) + 2.0
    cfg = Config(transport="udp", legacy_start=True, track_deg=8.0, stale_state=0.25,
                 limits=Limits(lo=tuple(hd - room - 0.5), hi=tuple(hd + room + 0.5), vel=90.0, acc=720.0))
    rpc = rpc_proxy(a.host, 20003, 2)
    c = Client(a.host, ports={"xmlrpc": 20003, "cnde": 20005, "udp": 20007, "tcp": 8080}, dry_run=False,
               confirm=a.confirm, cfg=cfg)
    arm = []
    c.connect()
    c.state.on_frame = lambda t_ns, st: arm.append((time.monotonic(), st.get("timestamp_us"), st["actual_joint_pos"][JOINT]))
    c.start()
    for w in watch.values():
        w.rows.clear()
    t0 = time.monotonic()
    try:
        while (t := time.monotonic() - t0) < SECONDS:
            if c.fault:
                raise RuntimeError(c.fault)
            q = hd.copy()
            q[JOINT] += rock(t)
            c.set_target(q.tolist())
            time.sleep(0.005)
        c.set_target(hd.tolist())
        time.sleep(0.5)
    finally:
        c.stop()
        for w in watch.values():
            w.on = False
        for cam in cams.values():
            cam.stop()

    run = OUT / time.strftime("%Y%m%d-%H%M%S")
    run.mkdir(parents=True, exist_ok=True)
    (run / "track.json").write_text(json.dumps({"arm": arm, "cams": {lab: w.rows for lab, w in watch.items()},
                                                "found": {lab: w.n for lab, w in watch.items()}}))
    return analyse(run)


def analyse(run) -> dict:
    """The sums on a recorded run (also re-runnable later: python -m fr3.cams.delay --analyse out/fr3/cams/delay/<run>)."""
    d = json.loads((run / "track.json").read_text())
    arm = np.array([(m, u, q) for m, u, q in d["arm"] if u is not None], float)
    if len(arm) < 100:
        raise SystemExit("the controller sent no timestamp_us with the joints: cannot place the encoder readings in time")
    m = clock_map(arm[:, 0], arm[:, 1])
    t_arm, q_arm = to_mac(m, arm[:, 1]), arm[:, 2]
    out = {"run": str(run.relative_to(paths.ROOT)), "clock": m}
    for lab, rows in d["cams"].items():
        mid = 8 if sum(8 in map(int, r["tags"]) for r in rows) >= sum(9 in map(int, r["tags"]) for r in rows) else 9
        rows = [r for r in rows if str(mid) in r["tags"] or mid in r["tags"]]
        corners = [r["tags"].get(str(mid), r["tags"].get(mid)) for r in rows]
        sig = np.array([tag_signal(cn) for cn in corners])
        recv = np.array([r["recv"] for r in rows])
        f = fit_delay(recv, sig, t_arm, q_arm)
        f.pop("curve")
        pts = np.array([r["pts"] if r["pts"] is not None else np.nan for r in rows])
        recv_pts = recv - pts
        f["tag"] = mid
        if np.isfinite(recv_pts).mean() > 0.9:
            f["after_pts_ms"] = round(float(np.nanmedian(recv_pts)) * 1e3, 2)  # arrival minus AVFoundation's stamp
            f["pts_minus_shot_ms"] = round(f["delay_ms"] - f["after_pts_ms"], 2)
        out[lab] = f
    if "elp-a" in out and "elp-b" in out:
        out["b_minus_a_ms"] = round(out["elp-b"]["delay_ms"] - out["elp-a"]["delay_ms"], 2)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Measure each camera's delay against the arm's clock.")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--sim", action="store_true", help="prove the sums on made-up data with known delays")
    g.add_argument("--go", action="store_true", help="REAL: the wrist rocks +-6 deg at the bounce home for 20 s")
    g.add_argument("--analyse", help="redo the sums on a recorded run folder")
    p.add_argument("--confirm", default="")
    p.add_argument("--host", default="192.168.57.2")
    p.add_argument("--seeds", type=int, default=5)
    a = p.parse_args(argv)
    if a.sim:
        res = [sim_proof(s) for s in range(a.seeds)]
        for r in res:
            print({k: r[k] for k in ("elp-a", "elp-b", "pass")})
        print("PASS" if all(r["pass"] for r in res) else "FAIL")
        return 0 if all(r["pass"] for r in res) else 1
    out = real(a) if a.go else analyse(paths.ROOT / a.analyse)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
