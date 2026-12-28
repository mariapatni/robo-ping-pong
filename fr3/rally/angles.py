"""How the rally player does when the ball comes from other angles, flat, or spinning: one thing changed at a time.

    .venv/bin/python -m fr3.rally.angles --x out/fr3/rally/pick-b.npy --workers 5

Every shot is a fresh ball. "Back to you" is the share of fair shots (aimed within 20 cm) that the robot sends where you
can play them; "touched" the share it hits at all. The quick sim, without the clamper and the guard (exam.py has those).
"""
from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import replace
from multiprocessing import get_context

import numpy as np

from . import core as C
from . import sim as R

SEED0 = 40_000  # tuner 1000.., pick 20000.., exam 500000..
EASY = dict(side_deg=1.0, aim_sd=(0.05, 0.11), spin_sd=12.0, apex=(0.30, 0.55))
CASES = {
    "straight on": {}, "up to 30 deg to a side": dict(side_deg=30.0), "up to 45 deg": dict(side_deg=45.0), "up to 60 deg": dict(side_deg=60.0),
    "flat (18-28 cm up)": dict(apex=(0.18, 0.28)), "high (55-80 cm up)": dict(apex=(0.55, 0.80)),
    "no spin": dict(spin_sd=0.0), "spin, 6 turns a second": dict(spin_sd=24.0), "heavy spin, 12 turns a second": dict(spin_sd=47.0),
    "all of it": dict(side_deg=45.0, apex=(0.20, 0.65), spin_sd=24.0),
}
_k = {}


def one(job):
    x, seed, B, secs, pk = job
    warnings.filterwarnings("ignore")
    if "g" not in _k:
        _k["g"] = R.setup()
    s = R.Sim(*_k["g"], B, seed, x, person=replace(R.Person(), **pk), practice=True)
    while s.t < secs:
        s.tick()
    L = np.array(s.log, float).reshape(-1, 11)
    L = L[np.hypot(L[:, 4], L[:, 5]) <= 0.20]
    L = L[np.isfinite(L[:, 2]) | (L[:, 7] < secs - 1.2)]  # the last balls were still flying
    d = np.hypot(L[:, 2], L[:, 3])
    ok = np.nan_to_num(np.clip((s.H.far - d) / (s.H.far - s.H.easy), 0, 1)) * (L[:, 6] > 0.12)
    rows = np.c_[L[:, 8:11], np.ones(len(L)), ok, np.nan_to_num(d, nan=1.0)]
    M = np.array(s.missed, float).reshape(-1, 3)
    return np.r_[rows, np.c_[M, np.zeros((len(M), 3))]], s.dips / max(s.ticks, 1)


def run(P, x, seeds=4, B=64, secs=10.0, base=None):
    names = list(CASES)
    got = P.map(one, [(x, SEED0 + i, B, secs, {**EASY, **(base or {}), **CASES[n]}) for n in names for i in range(seeds)], chunksize=1)
    out = {}
    for j, n in enumerate(names):
        A = np.concatenate([g[0] for g in got[j * seeds:(j + 1) * seeds]])
        hit = A[:, 3] > 0
        out[n] = dict(shots=len(A), touched=round(float(hit.mean()), 3), back=round(float(A[:, 4].mean()), 3),
                      land_cm=round(100 * float(np.median(A[hit, 5])), 1), dips=round(float(np.mean([g[1] for g in got[j * seeds:(j + 1) * seeds]])), 5))
        print(f"{n:32s} {out[n]}", flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--x", default="")
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--out", default="")
    p.add_argument("--person", default="{}")
    a = p.parse_args()
    with get_context("spawn").Pool(a.workers) as P:
        r = run(P, np.load(a.x) if a.x else C.START, base=json.loads(a.person))
    if a.out:
        open(a.out, "w").write(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
