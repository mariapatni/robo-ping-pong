"""Per-joint frequency response: how fast a wiggle can the arm follow?

    python -m fr3.bench.bandwidth

Stepped sine about home, one joint at a time, 1 deg and 5 deg amplitude. Gain and phase come from a
least-squares fit of the measured joint angle at the drive frequency. Reported per joint: the -3 dB
frequency, the -90 deg frequency, and which limit binds there. The same is repeated for assumed
latencies of 0 to 32 ms, plus 60, 160 and 280 ms, and for servo loops of 10, 20 and 40 Hz, because neither is known.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from fr3.sim import spec as S

from . import plot
from .backend import SimParams, make
from .common import write

FREQS = np.array([0.5, 0.8, 1.2, 1.8, 2.6, 3.6, 5.0, 7.0, 9.5, 13.0, 18.0, 25.0])
AMPS = [1.0, 5.0]
# 160 and 280 ms are the only end-to-end figure found (one FR5 owner through ROS 2, see fr3/docs/comms.md)
LATENCIES = [0.0, 0.008, 0.016, 0.032, 0.060, 0.160, 0.280]
LAT_MS = [1e3 * L for L in LATENCIES]
ACCS = {"360": 360.0, "1000": 1000.0, "open": 1e5}  # deg/s2; "open" leaves only servo, delay and torque


def one(job):
    """Gain (dB), phase (deg) and which limiter was active, for one joint at one frequency."""
    kind, j, f, amp_deg, par = job
    b = make(kind, par)
    b.connect()
    amp, w = np.deg2rad(amp_deg), 2 * np.pi * f
    period = par.cmd_period
    settle, span = max(1.0, 2 / f), max(0.6, np.ceil(0.6 * f + 2) / f)
    span = np.ceil(span * f) / f
    log, k = [], 0
    while k * period < settle + span:
        t = k * period
        ease = min(1.0, t / (0.5 * settle))
        q = S.HOME.copy()
        q[j] += ease * amp * np.sin(w * t)
        b.send_joint(q)
        if t >= settle and not log:
            b.reset_saturation()
        st = b.wait_until((k + 1) * period)
        if t >= settle:
            log += st
        k += 1
    t = np.array([s.t for s in log])
    y = np.array([s.q[j] for s in log]) - S.HOME[j]
    A = np.column_stack([np.sin(w * t), np.cos(w * t), np.ones_like(t)])
    a, c, _ = np.linalg.lstsq(A, y, rcond=None)[0]
    n = max(1, b.saturated["steps"])
    return dict(gain_db=20 * np.log10(max(np.hypot(a, c) / amp, 1e-6)), phase_deg=float(np.rad2deg(np.arctan2(c, a))),
                peak_speed=float(np.rad2deg(max(abs(s.qd[j]) for s in log))),
                vel=b.saturated["velocity"] / n, acc=b.saturated["acceleration"] / n, torque=b.saturated["torque"] / n)


def crossing(f, y, level):
    """First frequency where y falls through level, interpolated in log f; None if it never does."""
    for i in range(1, len(f)):
        if y[i] <= level < y[i - 1]:
            u = (y[i - 1] - level) / (y[i - 1] - y[i])
            return float(np.exp(np.log(f[i - 1]) + u * (np.log(f[i]) - np.log(f[i - 1]))))
    return None


def summarise(rs, acc_limited=True):
    g = np.array([r["gain_db"] for r in rs])
    ph = np.rad2deg(np.unwrap(np.deg2rad([r["phase_deg"] for r in rs])))
    f3, f90 = crossing(FREQS, g, -3.0), crossing(FREQS, ph, -90.0)
    ref = min(x for x in (f3, f90, FREQS[-1]) if x is not None)
    i = int(np.argmin(np.abs(np.log(FREQS / ref))))
    r = rs[i]
    frac = {"velocity limit": r["vel"], "acceleration limit": r["acc"], "torque limit": r["torque"]}
    # The ramp's corners make the limiter touch its acceleration cap briefly every 8 ms, so only a
    # cap that is busy most of the time counts. Speed and torque saturate only near their peaks.
    if acc_limited and r["acc"] > 0.8:
        top = "acceleration limit"
    else:
        top = max(("velocity limit", "torque limit"), key=frac.get)
        top = top if frac[top] > 0.1 else "servo loop and delay"
    return dict(f_3db_hz=f3, f_90deg_hz=f90, binds=top,
                limiter_active_frac=frac, gain_db=g, phase_deg=ph)


def sweep(kind, joints, amp, par, pool):
    jobs = [(kind, j, f, amp, par) for j in joints for f in FREQS]
    rs = list(pool.map(one, jobs, chunksize=2))
    n = len(FREQS)
    return {S.JOINTS[j]: summarise(rs[i * n:(i + 1) * n], par.amax < 1000) for i, j in enumerate(joints)}


def charts(png, full, f90):
    c = plot.Chart("The harder a wiggle accelerates, the sooner the arm stops following it",
                   "Joint 2 amplitude kept against wiggle frequency. Simulated; servo 20 Hz and latency 8 ms assumed.",
                   "Wiggle frequency, Hz (log scale)", "Amplitude kept, percent", x=(0.5, 25), xlog=True,
                   xticks=[0.5, 1, 2, 5, 10, 20], y=(0, 110), yticks=[0, 25, 50, 75, 100], right=40,
                   note="360°/s² is the manual's load-curve operating point (spec). 1000°/s² is an assumption. 71% is −3 dB.")
    c.hline(70.8, "−3 dB")
    sets = list(zip([("acc1000_amp1", "1° at 1000°/s²"), ("acc360_amp1", "1° at 360°/s²"),
                     ("acc1000_amp5", "5° at 1000°/s²"), ("acc360_amp5", "5° at 360°/s²")], plot.COLORS))
    for (k, lab), col in sets:
        c.plot(FREQS, 100 * 10 ** (np.array(full[k]["j2"]["gain_db"]) / 20), col, dots=True)
    c.legend([(lab, col) for (_, lab), col in sets], x=c.box[0] + 24, y=c.py(48))
    c.save(png)
    c = plot.Chart("Past about 30 ms, delay alone decides what the arm can follow",
                   "Frequency where a 1° wiggle lags by a quarter turn, median of six joints. Simulated.",
                   "Assumed command latency, ms", "−90° frequency, Hz", x=(0, 290), xticks=[0, 32, 60, 160, 280], yticks=[0, 2, 4, 6, 8, 10, 12],
                   y=(0, 1.15 * max(v for x in f90.values() for v in x.values())), right=40,
                   note="20 Hz servo (assumption), 8 ms command period (spec default). 160 and 280 ms: one FR5 owner, through ROS 2.")
    c.plot(LAT_MS, [f90["open"][f"{L:g}"] for L in LAT_MS], plot.COLORS[0], dots=True)
    c.plot(LAT_MS, [f90["1000"][f"{L:g}"] for L in LAT_MS], plot.COLORS[1], dots=True)
    c.legend([("No acceleration limit", plot.COLORS[0]), ("1000°/s² (assumption)", plot.COLORS[1])], x=c.px(150), y=c.box[1] + 30)
    c.save(png.with_name("latency.png"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="sim", choices=["sim", "real"])
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args(argv)
    base = SimParams()
    with ProcessPoolExecutor(a.workers) as pool:
        full = {}
        for an, acc in ACCS.items():
            for amp in AMPS:
                full[f"acc{an}_amp{amp:g}"] = sweep(a.backend, range(6), amp, base.but(amax=np.deg2rad(acc)), pool)
        lat = {}
        for L in LATENCIES:
            for an in ("1000", "open"):
                par = base.but(latency=L, amax=np.deg2rad(ACCS[an]))
                lat.setdefault(an, {})[f"{L * 1e3:g}"] = full[f"acc{an}_amp1"] if L == base.latency else \
                    sweep(a.backend, range(6), 1.0, par, pool)
        serv = {}
        for hz in (10.0, 20.0, 40.0):
            par = base.but(servo_hz=hz, amax=np.deg2rad(ACCS["open"]))
            serv[f"{hz:g}"] = {"j2": full["accopen_amp1"]["j2"]} if hz == base.servo_hz else \
                sweep(a.backend, [1], 1.0, par, pool)
    med = lambda d, k: float(np.median([v[k] for v in d.values() if v[k] is not None])) if any(
        v[k] is not None for v in d.values()) else None
    f90 = {an: {L: med(d, "f_90deg_hz") for L, d in x.items()} for an, x in lat.items()}
    head = {k: dict(f_3db_hz=med(d, "f_3db_hz"), f_90deg_hz=med(d, "f_90deg_hz"),
                    binds=sorted({v["binds"] for v in d.values()})) for k, d in full.items()}
    b1, b5 = head["acc1000_amp1"], head["acc1000_amp5"]
    s = dict(title="How fast a wiggle it can follow", question="How fast a wiggle can the arm follow?",
             answer=f"A 1° wiggle survives to {b1['f_3db_hz']:.1f} Hz and a 5° one to {b5['f_3db_hz']:.1f} Hz if joints may accelerate at "
                    f"1000°/s² ({head['acc360_amp1']['f_3db_hz']:.1f} and {head['acc360_amp5']['f_3db_hz']:.1f} Hz at the manual's 360). "
                    f"Acceleration binds first; with that limit lifted, 0 to 32 ms of latency takes the −90° point from "
                    f"{f90['open']['0']:.1f} to {f90['open']['32']:.1f} Hz, and the 160 to 280 ms one FR5 owner reports (through ROS 2) would leave "
                    f"{f90['open']['160']:.1f} to {f90['open']['280']:.1f} Hz.",
             acceleration_formula_hz={f"{acc}deg/s2_{amp:g}deg": float(np.sqrt(acc / amp) / (2 * np.pi))
                                      for acc in (360.0, 1000.0) for amp in AMPS},
             freqs_hz=FREQS, median_over_joints=head, per_joint=full, latency_ms=lat,
             latency_median_f90_hz=f90,
             latency_median_f3db_hz={an: {L: med(d, "f_3db_hz") for L, d in x.items()} for an, x in lat.items()},
             servo_hz_j2_no_accel_limit=serv, label="model with assumed servo, latency and acceleration limits",
             caveat="Linear servo with no joint flex, so every joint looks alike; a real arm will not. "
                    "The acceleration cut-off follows from amplitude x (2 pi f)^2 and is the least model-dependent part.")
    png = write("bandwidth", s)
    charts(png, full, f90)
    return s


if __name__ == "__main__":
    main()
