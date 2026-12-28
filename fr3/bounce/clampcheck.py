"""Does the clamper hold? Bounce 6's controller in sim, three ways: as it is, base locked, base locked + clamper.

Measured on what the arm is SENT (after the clamper) and on where the arm really goes (after its lag): the fastest
joint, the hardest acceleration, the base's swing, how close each link came to the table, and hits.

    python -m fr3.bounce.clampcheck --tries 16 [--aim 0.20]   ->  out/fr3/bounce/clampcheck.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from dataclasses import replace

import numpy as np

from fr3.dash import paths

PID = "fr3-bounce6"
MODES = ("as now", "base locked", "base locked + clamper")


def one(args):
    mode, seed, aim, vmax, amax = args
    from fr3.bounce import clamp as C, core
    from fr3.bounce import train as TR
    from fr3.bounce.evaluate import load_core
    from fr3.bounce.sim import Sim

    mod, net = load_core(PID)
    if aim:
        orig = mod.residual
        mod.residual = lambda a: {**orig(a), "h": aim}
        mod.H_TARGET = aim
    core.Geometry.lock = 0 if mode != "as now" else None  # the sim's geometry is core's (its frozen copy only plans)
    sim = Sim(replace(TR.R5, seconds=30.0), bouncer=mod.Bouncer, record=True)
    cl = C.Clamp(sim.geo.home, vmax_deg=vmax, amax_deg=amax) if mode.endswith("clamper") else None
    sim.clamp = cl
    s = sim.reset(seed=seed)
    while s.run_until_decision():
        s.bot.decide(net(s.bot.obs(s.t)))
    tr = s.trace[:-1] if s.cause != "time" else s.trace  # the last row of a try that ended mid-tick is a part tick
    out = {"mode": mode, "seed": seed, "hits": int(sum(e[1] == "bounce" for e in s.ball.events)), "cause": s.cause}
    for key, name in (("cmd", "sent"), ("q", "arm")):
        q = np.degrees(np.array([x[key] for x in tr]))
        v = np.diff(q, axis=0) / core.TICK  # one row per 10 ms tick
        a = np.diff(v, axis=0) / core.TICK
        out[name] = {"speed": float(np.abs(v).max()), "acc": float(np.abs(a).max()), "acc99": float(np.percentile(np.abs(a).max(1), 99)),
                     "base_range": float(np.ptp(q[:, 0]))}
    probe = C.Clamp(sim.geo.home)  # only for its link heights
    low = np.full(len(probe.floor), np.inf)
    for x in s.trace[::2]:
        low = np.minimum(low, probe._h(x["q"]))
    out["lowest_cm"] = {n: round(float(h) * 100, 1) for n, h, f in zip(probe.names, low, probe.floor) if np.isfinite(f)}
    out["below_floor"] = bool((low < probe.floor - 1e-3).any())
    if cl is not None:
        out["clamp"] = {k: v for k, v in cl.n.items()}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tries", type=int, default=16)
    ap.add_argument("--aim", type=float, default=0.20)
    ap.add_argument("--vmax", type=float, default=120.0)
    ap.add_argument("--amax", type=float, default=1500.0)
    a = ap.parse_args(argv)
    jobs = [(m, 9_100_000 + k, a.aim, a.vmax, a.amax) for m in MODES for k in range(a.tries)]
    with mp.get_context("spawn").Pool(7) as p:
        rows = p.map(one, jobs)
    summary = {}
    for m in MODES:
        r = [x for x in rows if x["mode"] == m]
        hits = np.array([x["hits"] for x in r])
        low = {n: min(x["lowest_cm"][n] for x in r) for n in r[0]["lowest_cm"]}
        causes = {}
        for x in r:
            causes[x["cause"]] = causes.get(x["cause"], 0) + 1
        summary[m] = {"tries": len(r), "hits_mean": round(float(hits.mean()), 1), "hits_median": float(np.median(hits)),
                      "ge15": round(float(np.mean(hits >= 15)), 2), "causes": causes,
                      **{f"{w}_{k}": round(max(x[w][k] for x in r), 0) for w in ("sent", "arm") for k in ("speed", "acc", "base_range")},
                      "sent_acc99": round(float(np.median([x["sent"]["acc99"] for x in r])), 0),
                      "lowest_cm": low, "tries_below_floor": int(sum(x["below_floor"] for x in r))}
        print(m, json.dumps(summary[m]))
    o = paths.ROOT / "out" / "fr3" / "bounce" / "clampcheck.json"
    o.parent.mkdir(parents=True, exist_ok=True)
    o.write_text(json.dumps({"aim": a.aim, "vmax": a.vmax, "amax": a.amax, "summary": summary, "rows": rows}, indent=1))
    print("->", o)


if __name__ == "__main__":
    main()
