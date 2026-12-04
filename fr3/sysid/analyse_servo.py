"""Analyse a step C recording (fr3.sysid.servo_test): delay and servo response per joint.

    python -m fr3.sysid.analyse_servo out/fr3/sysid/servo-<time>.npz

All times are on the Mac's clock: a point's send time, and the arrival of each 2 ms state frame.
So every delay here is "sent -> seen back on the Mac", which is what a policy lives with.

Per joint it measures:
  - d_box:   sent point -> the box's own target (target_joint_pos) shows it: network + queue
  - d_total: sent point -> the measured angle follows (cross-correlation of speeds, wiggle part)
and fits a pure delay then a first-order lag (time constant tau) on the step part, then tests
that fit on the wiggle, which the fit never saw. (A 2nd-order loop, the sim's form today, fits
no better: its damping runs to the bound and it collapses to the same delay + lag. A second lag
stage fits to 0.) Errors are reported in degrees while the joint is moving.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

DT = 0.001  # resampling grid, s


def load(path):
    d = np.load(path)
    cols = [str(c) for c in d["frame_cols"]]
    return d, cols


def joint_series(d, cols, jn):
    """Command, box target and measured angle of joint jn on a common 1 ms grid (Mac clock)."""
    fr = d["frames"][d["frames"][:, 0] == jn]
    se = d["sent"][d["sent"][:, 0] == jn]
    tf = fr[:, 1] * 1e-9
    ts = se[:, 1]
    t0 = max(tf[0], ts[0])
    t1 = min(tf[-1], ts[-1])
    t = np.arange(t0, t1, DT)
    j = jn - 1
    base = d["pose"][j]
    cmd = np.interp(t, ts, se[:, 2 + j]) - base
    tgt = np.interp(t, tf, fr[:, cols.index(f"target{jn}")]) - base
    q = np.interp(t, tf, fr[:, cols.index(f"q{jn}")]) - base
    load_ = np.interp(t, tf, fr[:, cols.index(f"load{jn}")])
    return t - t0, cmd, tgt, q, load_


def xcorr_delay(a, b, max_lag=0.3):
    """Lag (s) that best lines b up behind a, from their derivatives (sub-sample by parabola)."""
    da, db = np.gradient(a), np.gradient(b)
    n = int(max_lag / DT)
    lags = np.arange(0, n)
    c = np.array([np.dot(da[: len(da) - k], db[k:]) for k in lags])
    k = int(np.argmax(c))
    if 0 < k < n - 1:
        y0, y1, y2 = c[k - 1], c[k], c[k + 1]
        k = k + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    return k * DT


def simulate(cmd, delay, wn, zeta):
    """Pure delay then x'' = wn^2 (u - x) - 2 zeta wn x', integrated on the 1 ms grid."""
    k = delay / DT
    i = np.arange(len(cmd)) - k
    u = np.interp(i, np.arange(len(cmd)), cmd, left=cmd[0])
    x, v = 0.0, 0.0
    out = np.empty_like(cmd)
    h = DT
    for n in range(len(cmd)):                   # semi-implicit Euler, stable at 1 ms for wn < 200
        v += h * (wn * wn * (u[n] - x) - 2 * zeta * wn * v)
        x += h * v
        out[n] = x
    return out


def simulate_lag(cmd, delay, tau):
    """Pure delay then a first-order lag, on the 1 ms grid."""
    i = np.arange(len(cmd)) - delay / DT
    u = np.interp(i, np.arange(len(cmd)), cmd, left=cmd[0])
    a = DT / (tau + DT)
    x = 0.0
    out = np.empty_like(cmd)
    for n in range(len(cmd)):
        x += a * (u[n] - x)
        out[n] = x
    return out


def fit(cmd, q, mask):
    def res(p):
        return (simulate_lag(cmd, p[0], p[1]) - q)[mask]
    return least_squares(res, x0=[0.05, 0.03], bounds=([0.0, 0.001], [0.3, 0.3])).x


def rms_moving(err, q, speed_min=0.5):
    v = np.abs(np.gradient(q, DT))
    m = v > speed_min
    return float(np.sqrt(np.mean(err[m] ** 2))), float(np.max(np.abs(err[m])))


def analyse(path):
    d, cols = load(path)
    rows = []
    for jn in [int(x) for x in d["joints"]]:
        t, cmd, tgt, q, ld = joint_series(d, cols, jn)
        t_steps = 9.0                                    # 3 x (hold + hold)
        steps = t < t_steps + 0.5
        wig = t > t_steps + 1.0
        d_box = xcorr_delay(cmd[wig], tgt[wig])
        d_tot = xcorr_delay(cmd[wig], q[wig])
        d_srv = xcorr_delay(tgt[wig], q[wig])
        delay, tau = fit(cmd, q, steps)
        delay_w, tau_w = fit(cmd, q, wig)                # the same fit on the wiggle, as a check
        sim = simulate_lag(cmd, delay, tau)
        fit_rms, fit_max = rms_moving((sim - q)[steps], q[steps])
        test_rms, test_max = rms_moving((sim - q)[wig], q[wig])
        # the sim as it is today: 8 ms, 20 Hz, critically damped
        old = simulate(cmd, 0.008, 2 * np.pi * 20.0, 1.0)
        old_rms, old_max = rms_moving((old - q)[wig], q[wig])
        # step response numbers straight from the data
        on = np.flatnonzero(np.diff((cmd > 1.0).astype(int)) == 1)
        rise, over = [], []
        for i in on[:3]:
            seg = q[i: i + int(1.4 / DT)]
            c = cmd[i: i + int(1.4 / DT)]
            fin = np.mean(seg[-200:])
            a = np.argmax(seg > 0.1 * fin)
            b = np.argmax(seg > 0.9 * fin)
            rise.append((b - a) * DT)
            over.append(max(0.0, (seg.max() - fin) / fin * 100))
        rows.append(dict(joint=jn, d_box_ms=1e3 * d_box, d_servo_ms=1e3 * d_srv, d_total_ms=1e3 * d_tot,
                         fit_delay_ms=1e3 * delay, fit_tau_ms=1e3 * tau,
                         wig_delay_ms=1e3 * delay_w, wig_tau_ms=1e3 * tau_w,
                         fit_rms_deg=fit_rms, test_rms_deg=test_rms, test_max_deg=test_max,
                         sim_today_rms_deg=old_rms, sim_today_max_deg=old_max,
                         rise_10_90_ms=1e3 * float(np.mean(rise)) if rise else None,
                         overshoot_pct=float(np.mean(over)) if over else None,
                         load_range=float(np.ptp(ld))))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    rows = analyse(a.path)
    keys = list(rows[0])
    print(" ".join(f"{k:>11s}" for k in keys))
    for r in rows:
        print(" ".join(f"{(v if v is not None else float('nan')):11.3f}" if isinstance(v, float) else f"{v:>11}" for v in r.values()))
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
