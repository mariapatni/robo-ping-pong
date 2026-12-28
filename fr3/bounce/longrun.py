"""The finish line for Bounce 7 (user 2026-12-13): 60, better 100, bounces in a row with all the noise on.

    .venv/bin/python -m fr3.bounce.longrun fr3-bounce7 [--stage 5] [--tries 24] [--seconds 120]

Each try plays a Bounce 7 stage's world (default the last, S5: drift, shake, real timing, noisy cameras) for up to
--seconds and counts bounces in a row: a drop, a ball left lying (the controller re-tosses it), or the keep-out guard
ends a streak. Reports the share of tries whose best streak reaches 60 and 100. Unseen seeds (8 000 000 on).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from dataclasses import replace

import numpy as np

from fr3.dash import paths


def one(args):
    pid, k, seed, seconds = args
    import importlib.util
    from fr3.bounce import core, train as TR
    from fr3.bounce.sim import Sim
    folder = paths.POLICIES / pid
    spec = importlib.util.spec_from_file_location("bounce_long", folder / "deploy.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    w = np.load(folder / "weights.npz")
    net = mod.Net([(w[f"W{i}"], w[f"b{i}"]) for i in range(3)])
    s = Sim(replace(TR.B7_STAGES[k][1], seconds=seconds), bouncer=mod.Bouncer).reset(seed=seed)
    best = run = 0
    n_ev = 0
    while True:
        go = s.run_until_decision()
        for e in s.ball.events[n_ev:]:
            if e[1] == "bounce":
                run += 1
                best = max(best, run)
            elif e[1] == "lie":
                run = 0
        n_ev = len(s.ball.events)
        if not go:
            break
        s.bot.decide(net(s.bot.obs(s.t)))
    return {"seed": seed, "best_streak": best, "cause": s.cause, "t": s.t, "hits": s.bot.n_bounce}


def main(argv=None) -> int:
    from fr3.bounce import train as TR
    ap = argparse.ArgumentParser()
    ap.add_argument("pid")
    ap.add_argument("--stage", type=int, default=len(TR.B7_STAGES))
    ap.add_argument("--tries", type=int, default=24)
    ap.add_argument("--seconds", type=float, default=120.0)
    a = ap.parse_args(argv)
    k = a.stage - 1
    with mp.get_context("spawn").Pool(7) as p:
        rows = p.map(one, [(a.pid, k, 8_000_000 + i, a.seconds) for i in range(a.tries)])
    st = np.array([r["best_streak"] for r in rows])
    out = {"policy": a.pid, "stage": TR.B7_NAMES[k], "seconds": a.seconds, "tries": len(rows),
           "streak_median": float(np.median(st)), "reach_60": float((st >= 60).mean()), "reach_100": float((st >= 100).mean()),
           "causes": {c: sum(r["cause"] == c for r in rows) for c in {r["cause"] for r in rows}}, "rows": rows}
    f = paths.ROOT / "out" / "fr3" / "bounce" / f"longrun-{a.pid}-s{a.stage}.json"
    f.write_text(json.dumps(out, indent=1))
    print({k2: v for k2, v in out.items() if k2 != "rows"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
