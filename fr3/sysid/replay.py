"""Replay a step C recording through the sim's own pipeline (fr3.bench.backend.SimBackend) and
compare it with what the real arm did.

    python -m fr3.sysid.replay out/fr3/sysid/servo-<time>.npz             # the sim as it is in spec.py
    python -m fr3.sysid.replay out/fr3/sysid/servo-<time>.npz --fit       # fit latency and filter_tau

Every sent point goes into the sim at its real send time, from the real pose. Errors are in
degrees while the joint is moving: fitted on the steps, tested on the wiggle.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
from scipy.optimize import minimize

from fr3.bench.backend import SimBackend, SimParams
from fr3.sysid import analyse_servo as A


def replay(d, cols, jn, params):
    j = jn - 1
    se = d["sent"][d["sent"][:, 0] == jn]
    fr = d["frames"][d["frames"][:, 0] == jn]
    t0 = se[0, 1]
    ts = se[:, 1] - t0
    q0 = np.deg2rad(d["pose"])
    b = SimBackend(params, q0=q0)
    b.connect()
    t_sim, q_sim = [], []
    for k in range(len(ts)):
        end = ts[k + 1] if k + 1 < len(ts) else ts[k] + 0.5
        b.send_joint(np.deg2rad(se[k, 2:8]))
        for s in b.wait_until(end):
            t_sim.append(s.t)
            q_sim.append(s.q[j])
    t_sim = np.array(t_sim)
    q_sim = np.rad2deg(np.array(q_sim)) - d["pose"][j]
    tf = fr[:, 1] * 1e-9 - t0
    q_real = np.interp(t_sim, tf, fr[:, cols.index(f"q{jn}")]) - d["pose"][j]
    return t_sim, q_sim, q_real


def errors(d, cols, jn, params):
    t, qs, qr = replay(d, cols, jn, params)
    st, wg = t < 9.5, t > 10.0
    return A.rms_moving((qs - qr)[st], qr[st])[0], A.rms_moving((qs - qr)[wg], qr[wg])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--joints", type=int, nargs="+")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    d, cols = A.load(a.path)
    joints = a.joints or [int(x) for x in d["joints"]]
    base = SimParams()
    out = {"params": base.dict(), "joints": {}}
    if a.fit:
        def cost(x):
            p = base.but(latency=float(x[0]), filter_tau=float(x[1]))
            return float(np.mean([errors(d, cols, jn, p)[0] ** 2 for jn in joints]))
        r = minimize(cost, [0.030, 0.040], method="Nelder-Mead",
                     options={"xatol": 5e-4, "fatol": 1e-6, "maxiter": 60})
        base = base.but(latency=float(r.x[0]), filter_tau=float(r.x[1]))
        out["params"] = base.dict()
        print(f"fit: latency {1e3 * base.latency:.1f} ms, filter_tau {1e3 * base.filter_tau:.1f} ms")
    print(f"sim: latency {1e3 * base.latency:.1f} ms, filter_tau {1e3 * base.filter_tau:.1f} ms, servo {base.servo_hz:g} Hz")
    for jn in joints:
        fit_rms, (test_rms, test_max) = errors(d, cols, jn, base)
        out["joints"][jn] = dict(steps_rms_deg=fit_rms, wiggle_rms_deg=test_rms, wiggle_max_deg=test_max)
        print(f"joint {jn}: steps {fit_rms:.3f} deg rms, wiggle {test_rms:.3f} rms / {test_max:.3f} max")
    if a.json:
        open(a.json, "w").write(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
