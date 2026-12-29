"""How quickly can joint commands be sent, and how much does it matter?

    python -m fr3.bench.rate

A. tracking error on a fast all-joint trajectory against command period, with the controller
   holding each target or ramping between targets
B. how fast this Mac runs the sim loop
C. what the software side costs: building and sending a ServoJ-sized UDP frame to this machine,
   and how late a paced loop wakes up (sleep only, or sleep then spin)
"""

from __future__ import annotations

import argparse
import os
import socket
import struct
import time

import numpy as np

from fr3.sim import spec as S

from . import plot
from .backend import SimParams, make
from .common import stream, write

PERIODS = [0.001, 0.002, 0.004, 0.008, 0.016, 0.033]
PH = np.array([0.0, 0.9, 1.8, 2.7, 3.6, 4.5])
AMP, F1, F2 = np.deg2rad(7.0), 1.0, 1.7


def fast(t):
    """Two sines per joint, eased in over 0.5 s. Peak about 105 deg/s and 600 deg/s2 (1190 in the ease-in)."""
    e = np.clip(t / 0.5, 0, 1)
    e = e * e * (3 - 2 * e)
    return S.HOME + e * (AMP * np.sin(2 * np.pi * F1 * t + PH) + AMP * 0.8 * np.sin(2 * np.pi * F2 * t + 2 * PH))


def peaks():
    t = np.arange(0, 4, 1e-3)
    q = np.array([fast(x) for x in t])
    v = np.gradient(q, 1e-3, axis=0)
    return np.rad2deg(np.abs(v[1000:]).max()), np.rad2deg(np.abs(np.gradient(v, 1e-3, axis=0))[1000:].max())


def track(kind, period, interp, seconds=4.0):
    b = make(kind, SimParams(amax=np.deg2rad(4000.0), cmd_period=period, interp=interp))
    b.connect()
    wall = time.perf_counter()
    t, q, qd, tau = stream(b, lambda x: fast(x - period), seconds, period)  # send the target for "now"
    wall = time.perf_counter() - wall
    keep = t > 1.0
    t, q, qd = t[keep], q[keep], qd[keep]
    rms = lambda lag: np.rad2deg(np.sqrt(np.mean((q - np.array([fast(x - lag) for x in t])) ** 2)))
    lags = np.arange(0, 0.09, 0.001)
    e = [rms(L) for L in lags]
    best = int(np.argmin(e))
    speed = np.rad2deg(np.sqrt(np.mean(qd ** 2)))
    ripple = np.rad2deg(np.sqrt(np.mean(np.diff(qd, axis=0) ** 2)) / b.p.timestep) if kind == "sim" else None
    return dict(period_ms=period * 1e3, rmse_deg=rms(0.0), lag_ms=1e3 * lags[best], shape_rmse_deg=e[best],
                rms_speed_deg_s=speed, rms_accel_deg_s2=ripple, sim_x_realtime=seconds / wall,
                velocity_limited_frac=b.saturated["velocity"] / max(1, b.saturated["steps"]),
                torque_limited_frac=b.saturated["torque"] / max(1, b.saturated["steps"]))


def loop_jitter(period, n, spin):
    """Pace a loop; each tick builds one target and sends it as a UDP frame to this machine."""
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    to = rx.getsockname()
    late, cost = np.empty(n), np.empty(n)
    t0 = time.perf_counter() + period
    for k in range(n):
        due = t0 + k * period
        slack = due - time.perf_counter()
        if spin:
            if slack > 0.0015:
                time.sleep(slack - 0.0015)
            while time.perf_counter() < due:
                pass
        elif slack > 0:
            time.sleep(slack)
        a = time.perf_counter()
        tx.sendto(struct.pack("<HI10d2f", 0x2F2F, k, *np.rad2deg(fast(k * period)), 0, 0, 0, 0, period, 0), to)
        cost[k] = time.perf_counter() - a
        rx.recv(256)
        late[k] = a - due
    tx.close(), rx.close()
    pct = lambda x: {k: 1e6 * float(np.percentile(x, p)) for k, p in (("p50", 50), ("p99", 99), ("max", 100))}
    return dict(period_ms=period * 1e3, mode="sleep+spin" if spin else "sleep", n=n, wake_late_us=pct(late),
                send_cost_us=pct(cost), missed_frac=float(np.mean(late > period)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="sim", choices=["sim", "real"])
    ap.add_argument("--seconds", type=float, default=2.0, help="wall time per jitter run")
    a = ap.parse_args(argv)
    ramp = [track(a.backend, p, "linear") for p in PERIODS]
    hold = [track(a.backend, p, "hold") for p in PERIODS]
    jit = [loop_jitter(p, max(60, int(a.seconds / p)), spin) for spin in (False, True) for p in PERIODS]
    v, acc = peaks()
    s = dict(title="Command rate", question="How often should we send the arm a target?",
             answer=f"8 ms is enough if the controller ramps between targets: shape error {ramp[3]['shape_rmse_deg']:.2f}° "
                    f"against {ramp[0]['shape_rmse_deg']:.2f}° at 1 ms. What grows is lag: {ramp[0]['lag_ms']:.0f} ms at 1 ms, "
                    f"{ramp[3]['lag_ms']:.0f} at 8, {ramp[5]['lag_ms']:.0f} at 33 (simulated).",
             limiter_accel_deg_s2=4000, trajectory=dict(peak_speed_deg_s=v, peak_accel_deg_s2=acc), ramp=ramp, hold=hold, mac_loop=jit,
             mac=dict(load_average=os.getloadavg(), cpus=os.cpu_count(),
                      note="measured while other programs were running; loopback only, no robot and no network cable"),
             label="tracking: model with assumed servo and latency. mac_loop: measured on this Mac",
             caveat="The acceleration limiter is opened to 4000 deg/s2 here so it does not hide the command rate. No published ceiling on ServoJ rate was found; 8 ms is the SDK default (spec).")
    png = write("rate", s)
    c = plot.Chart("Slower commands cost delay; the shape of the motion barely suffers",
                   "Joint error against command period on a fast trajectory (simulated, all six joints).",
                   "Command period, ms", "RMS joint error, degrees", x=(0, 34), xticks=[1, 4, 8, 16, 33],
                   y=(0, 1.05 * max(r["rmse_deg"] for r in ramp + hold)), right=250,
                   note="Servo 20 Hz and latency 8 ms are assumptions; 8 ms is the SDK's default period (spec).")
    x = [r["period_ms"] for r in ramp]
    c.plot(x, [r["rmse_deg"] for r in hold], plot.COLORS[1], "Total, controller holds", dots=True, dy=-8)
    c.plot(x, [r["rmse_deg"] for r in ramp], plot.COLORS[0], "Total, controller ramps", dots=True, dy=8)
    c.plot(x, [r["shape_rmse_deg"] for r in hold], plot.COLORS[3], "Delay removed, holds", dots=True, dy=-8)
    c.plot(x, [r["shape_rmse_deg"] for r in ramp], plot.COLORS[2], "Delay removed, ramps", dots=True, dy=8)
    c.save(png)
    return s


if __name__ == "__main__":
    main()
