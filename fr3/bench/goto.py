"""Twelve joint-space moves: time to settle, overshoot, steady-state error, peak speed.

    python -m fr3.bench.goto [--acc 360] [--period 0.008]
"""

from __future__ import annotations

import argparse

import numpy as np

from fr3.sim import spec as S

from . import plot
from .backend import SimParams, make
from .common import stream, trapezoid, write

D = np.deg2rad
# (name, joint offsets from home in degrees). Same list on the real arm.
TARGETS = [
    ("j1 small 2", [2, 0, 0, 0, 0, 0]), ("j4 small 2", [0, 0, 0, -2, 0, 0]), ("j6 small 2", [0, 0, 0, 0, 0, 2]),
    ("all small 2", [2, -2, 2, -2, 2, -2]),
    ("j1 medium 20", [20, 0, 0, 0, 0, 0]), ("j2 medium 20", [0, 20, 0, 0, 0, 0]), ("j3 medium 20", [0, 0, 20, 0, 0, 0]),
    ("j5 medium 20", [0, 0, 0, 0, 20, 0]), ("all medium 20", [20, 15, 20, -20, 15, 20]),
    ("j1 large 90", [90, 0, 0, 0, 0, 0]), ("j6 large 90", [0, 0, 0, 0, 0, 90]), ("all large 60", [60, 40, 60, -60, 40, 60]),
]
HEADROOM = 1.5  # plan at the limit, let the arm's limiter sit 1.5x above, so it can catch up without overshoot
TOL = D(0.1)  # settled = every joint inside this and staying there


def measure(backend, q0, q1, vmax, amax, period, tail=0.8):
    T, f = trapezoid(q0, q1, vmax, amax)
    t, q, qd, tau = stream(backend, f, T, period, tail)
    err = np.abs(q - q1)
    outside = np.nonzero((err > TOL).any(axis=1))[0]
    settle = float(t[outside[-1]]) if len(outside) else 0.0
    past = (q - q1) * np.sign(q1 - q0)
    moved = np.abs(q1 - q0) > 0
    settled = outside.size == 0 or outside[-1] < len(t) - 1
    return dict(plan_s=T, settle_s=settle if settled else float("nan"), late_ms=1e3 * (settle - T),
                overshoot_deg=float(np.rad2deg(max(0.0, past[:, moved].max()))),
                steady_error_deg=float(np.rad2deg(err[t > t[-1] - 0.2].max())),
                peak_speed_deg_s=float(np.rad2deg(np.abs(qd).max())),
                peak_torque_frac=float((np.abs(tau) / S.TORQUE).max()),
                coupling_deg=float(np.rad2deg(np.abs(q - q0)[:, ~moved].max())) if (~moved).any() else 0.0)


def run(kind="sim", acc_deg=360.0, period=S.SERVOJ_CMDT, **kw):
    amax = D(acc_deg)
    b = make(kind, SimParams(amax=HEADROOM * amax, cmd_period=period, **kw)) if kind == "sim" else make(kind)
    rows = []
    for name, off in TARGETS:
        b.connect()
        rows.append(dict(name=name, offset_deg=off,
                         **measure(b, S.HOME, S.HOME + D(np.array(off, float)), S.VMAX[0], amax, period)))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", type=float, default=S.SERVOJ_CMDT)
    ap.add_argument("--backend", default="sim", choices=["sim", "real"])
    a = ap.parse_args(argv)
    slow, fast = (run(a.backend, acc, a.period) for acc in (360.0, 1000.0))
    late = np.median([r["late_ms"] for r in fast])
    worst = max(r["steady_error_deg"] for r in slow + fast)
    s = dict(title="Joint-space moves", question="Does the arm end up where we tell it to?",
             answer=f"Yes, in sim: all 12 moves stop within {max(worst, 0.001):.3f}°. A 90° swing takes {slow[9]['settle_s']:.2f} s at "
                    f"360°/s² or {fast[9]['settle_s']:.2f} s at 1000°/s².",
             median_late_ms_at_1000=late,
             settled_means="every joint within 0.1 deg and staying", period_s=a.period, limiter_headroom=HEADROOM,
             acc_360=slow, acc_1000=fast, label="model, with assumed servo, latency and acceleration",
             caveat="Sim has no joint elasticity, backlash or friction stick, so overshoot and final error are optimistic.")
    png = write("goto", s)
    plot.rows(png, "Every move lands; the acceleration limit sets how long it takes",
              "Time until every joint is within 0.1° and stays, 12 moves from home. Simulated.",
              [r["name"] + "°" for r in slow],
              [("360°/s² (manual's operating point)", plot.COLORS[0], [r["settle_s"] for r in slow]),
               ("1000°/s² (assumption)", plot.COLORS[1], [r["settle_s"] for r in fast])],
              "Settling time, seconds", note="Speed limit 180°/s is spec. Servo 20 Hz and 8 ms latency are assumptions.")
    return s


if __name__ == "__main__":
    main()
