"""Tune the rally player's knobs in practice mode (CMA-ES): every setting meets fresh shots, arms, rubbers and cameras.

    .venv/bin/python -m fr3.rally.tune --rounds 60 --workers 5 --name a
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from . import core as C
from . import sim as R

OUT = Path("out/fr3/rally")
_k = {}


def one(job):
    x, seed, B, secs, kw = job
    warnings.filterwarnings("ignore")
    if "g" not in _k:
        _k["g"] = R.setup()
    try:
        s = R.Sim(*_k["g"], B, seed, x, world=replace(R.World(), **kw.get("world", {})), person=replace(R.Person(), **kw.get("person", {})), practice=True)
        while s.t < secs:
            s.tick()
        return R.score(s)
    except Exception as e:  # noqa: BLE001  a setting that breaks the maths scores nothing
        return 0.0, 1, 9.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rounds", type=int, default=60)
    p.add_argument("--pop", type=int, default=15)
    p.add_argument("--tries", type=int, default=64)
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--name", default="a")
    p.add_argument("--start", default="")
    p.add_argument("--sigma", type=float, default=1.0)
    p.add_argument("--policy", default="fr3-rally1")
    p.add_argument("--world", default="{}")
    p.add_argument("--person", default="{}", help='e.g. {"side_deg": 45, "spin_sd": 25, "apex": [0.2, 0.55]}')
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    kw = {"world": json.loads(a.world), "person": json.loads(a.person)}
    n = len(C.NAMES)
    m0 = np.load(a.start) if a.start else C.START
    lam, mu = a.pop, a.pop // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    me = 1 / (w ** 2).sum()
    cs, cc = (me + 2) / (n + me + 5), (4 + me / n) / (n + 4 + 2 * me / n)
    c1 = 2 / ((n + 1.3) ** 2 + me)
    cm = min(1 - c1, 2 * (me - 2 + 1 / me) / ((n + 2) ** 2 + me))
    ds = 1 + cs + 2 * max(0, np.sqrt((me - 1) / (n + 1)) - 1)
    chi = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    z, sg, K, ps, pc, r = np.zeros(n), a.sigma, np.eye(n), np.zeros(n), np.zeros(n), np.random.default_rng(0)
    rows, t0 = [], time.time()
    from fr3.dash.training import Training
    with Training(a.policy, total=a.rounds) as T, get_context("spawn").Pool(a.workers) as P:
        for g in range(a.rounds):
            D, V = np.linalg.eigh(K)
            D = np.sqrt(np.maximum(D, 1e-12))
            Y = (V * D @ r.normal(size=(n, lam))).T
            X = z + sg * Y
            f = np.array([o[0] for o in P.map(one, [(m0 + x * C.SPREAD, 1000 + g, a.tries, a.seconds, kw) for x in np.r_[X, z[None]]], chunksize=1)])
            o = np.argsort(-f[:lam])[:mu]
            y = w @ Y[o]
            z = z + sg * y
            ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * me) * (V @ ((V.T @ y) / D))
            hs = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * (g + 1))) < (1.4 + 2 / (n + 1)) * chi
            pc = (1 - cc) * pc + hs * np.sqrt(cc * (2 - cc) * me) * y
            K = (1 - c1 - cm) * K + c1 * np.outer(pc, pc) + cm * (Y[o].T * w) @ Y[o]
            sg *= np.exp(cs / ds * (np.linalg.norm(ps) / chi - 1))
            rows.append(dict(round=g, best=float(f[:lam].max()), mean=float(f[:lam].mean()), middle=float(f[lam]), sigma=float(sg), x=(m0 + z * C.SPREAD).tolist()))
            (OUT / f"tune-{a.name}.tmp").write_text(json.dumps(rows))
            os.replace(OUT / f"tune-{a.name}.tmp", OUT / f"tune-{a.name}.json")
            T.point(g + 1, -float(f[:lam].mean()), float(f[:lam].max()))
            np.save(OUT / f"tune-{a.name}.npy", m0 + z * C.SPREAD)
            print(f"{g:3d} middle {f[lam]:.3f} best {f[:lam].max():.3f} mean {f[:lam].mean():.3f} sigma {sg:.2f} {time.time()-t0:.0f}s", flush=True)
    print({k: round(float(v), 4) for k, v in zip(C.NAMES, m0 + z * C.SPREAD)})


if __name__ == "__main__":
    main()
