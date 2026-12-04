"""Shared pieces: where results go, trajectories, and the labelled-number helpers."""

from __future__ import annotations

import json
import time
from datetime import date
from pathlib import Path

import numpy as np

from fr3.sim import spec as S

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out" / "fr3" / "bench"
RENDERS = ROOT / "out" / "fr3" / "renders"

ASSUMPTIONS = {
    "servo loop": f"{S.SERVO_HZ:.0f} Hz, critically damped, no velocity feed-forward (assumption)",
    "command latency": f"{S.LATENCY * 1e3:.0f} ms (optimistic assumption; the one figure found is one FR5 owner's 160 to 280 ms, through ROS 2)",
    "peak torque N m": f"{S.TORQUE.astype(int).tolist()} (assumption, not published)",
    "rotor inertia kg m2": f"{S.ARMATURE.tolist()} (assumption, not published)",
    "acceleration": "360 deg/s2 (spec operating point, not a maximum) and 1000 deg/s2 (assumption)",
    "paddle": f"{S.PADDLE_MASS} kg, blade centre {S.PADDLE_REACH * 1e3:.0f} mm from the flange (assumption)",
    "table": f"round, radius {S.TABLE_RADIUS} m, height {S.TABLE_HEIGHT} m, foot circle {S.TABLE_FOOT_CIRCLE} m (assumption from photo)",
}
SPEC = {
    "joint speed": {"value": "180 deg/s all joints", "url": S.MANUAL_URL},
    "joint range": {"value": "175 / -265..85 / 150 / -265..85 / 175 / 175 deg", "url": S.MANUAL_URL},
    "typical TCP speed": {"value": "1 m/s", "url": S.MANUAL_URL},
    "ServoJ cmdT default": {"value": "8 ms", "url": S.SERVOJ_URL},
    "load-curve acceleration": {"value": "360 deg/s2 at 3 kg", "url": S.LOAD_URL},
    "stopping distance from 180 deg/s": {"value": "0.49 0.63 0.58 0.32 0.12 0.09 rad, full stretch, max payload", "url": S.LOAD_URL},
    "URDF effort": {"value": S.URDF_TORQUE.tolist(), "url": S.URDF_URL,
                    "note": "same on FR3, FR5 and FR10, so treated as a template value"},
}


def _plain(o):
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, np.ndarray):
        return _plain(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(f"{float(o):.5g}")
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def write(name: str, result: dict) -> Path:
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    head = {"name": name, "kind": "sim", "date": date.today().isoformat(), "robot": "fr3",
            "real_robot_used": False, "figure": f"{name}.png"}
    (d / "summary.json").write_text(json.dumps(_plain({**head, **result, "assumptions": ASSUMPTIONS, "spec": SPEC}),
                                               indent=1) + "\n")
    print(f"wrote {d / 'summary.json'}")
    return d / f"{name}.png"


def trapezoid(q0, q1, vmax, amax):
    """Synchronised trapezoid: returns (duration, f(t) -> q). Peak v and a of the longest joint = limits."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    D = float(np.abs(q1 - q0).max())
    if D == 0:
        return 0.0, lambda t: q1
    ta = min(vmax / amax, np.sqrt(D / amax))
    v = amax * ta
    T = D / v + ta

    def f(t):
        t = min(max(t, 0.0), T)
        if t < ta:
            s = amax * t * t / 2
        elif t < T - ta:
            s = v * (t - ta / 2)
        else:
            s = D - amax * (T - t) ** 2 / 2
        return q0 + (q1 - q0) * s / D

    return T, f


def stream(backend, f, duration, period, tail=0.0):
    """Send f(t) every `period` for duration + tail; returns (t, q, qd, tau) arrays at the state rate."""
    t0 = backend.now()
    log = []
    n = int(np.ceil((duration + tail) / period))
    for k in range(n):
        backend.send_joint(f(k * period + period))
        log += backend.wait_until(t0 + (k + 1) * period)
    t = np.array([s.t - t0 for s in log])
    return t, np.array([s.q for s in log]), np.array([s.qd for s in log]), np.array([s.tau for s in log])


def timed(fn):
    t = time.perf_counter()
    r = fn()
    print(f"{time.perf_counter() - t:.1f} s")
    return r
