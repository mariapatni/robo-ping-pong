"""After tuning: choose between a few averages of the tuner's middles on shots none of them has met.

    .venv/bin/python -m fr3.rally.pick --name b --workers 4      writes out/fr3/rally/pick-b.npy
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import get_context

import numpy as np

from . import core as C
from .tune import OUT, one

SEED0 = 20_000  # the tuner uses 1000.., the strict exam 500000..


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="b")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--person", default="{}", help="the same shots the tuner met")
    p.add_argument("--start", default="", help="the tuner's start, to compare against")
    a = p.parse_args()
    rows = json.loads((OUT / f"tune-{a.name}.json").read_text())
    X = np.array([r["x"] for r in rows])
    cand = {"before tuning": np.load(a.start) if a.start else C.START, "last round": X[-1], "mean of last 10": X[-10:].mean(0), "mean of last 20": X[-20:].mean(0)}
    kw = {"person": json.loads(a.person)}
    jobs = [(x, SEED0 + i, 64, 10.0, kw) for x in cand.values() for i in range(a.seeds)]
    with get_context("spawn").Pool(a.workers) as P:
        r = np.array(P.map(one, jobs, chunksize=1), float).reshape(len(cand), a.seeds, 3)
    for k, v in zip(cand, r):
        print(f"{k:18s} score {v[:, 0].mean():.3f} +- {v[:, 0].std(ddof=1) / a.seeds ** 0.5:.3f}  lands {100 * v[:, 2].mean():.0f} cm from you  {int(v[:, 1].sum())} shots", flush=True)
    names = list(cand)
    i = int(r[:, :, 0].mean(1).argmax())
    np.save(OUT / f"pick-{a.name}.npy", cand[names[i]])
    print("picked:", names[i], {k: round(float(q), 4) for k, q in zip(C.NAMES, cand[names[i]])})


if __name__ == "__main__":
    main()
