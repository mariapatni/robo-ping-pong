"""The keep-out gate: a bounce policy may go to the real arm only if its frozen controller never asks for a pose the
keep-out guard (fr3/comms/guard.py) refuses, over many sim tries in every world it trained in.

    .venv/bin/python -m fr3.bounce.safety fr3-bounce5            # runs the gate, writes the result on the card

The result goes to card.deploy.keepout with the sha256 of the policy's deploy.py; `python -m fr3.dash.check` fails a
real-target bounce policy without a passing result for the deploy.py it has now (RULES.md, "Keep-out").
The client's guard stops a run that asks anyway; this gate keeps policies that would from being offered.
"""

from __future__ import annotations

import argparse
import hashlib
import multiprocessing as mp
import time
from dataclasses import replace

import numpy as np

from fr3.dash import paths

TRIES = 32  # per world
SECONDS = 30.0
SEED0 = 70_000  # never a training or gate seed


def deploy_sha(pid: str) -> str:
    return hashlib.sha256((paths.POLICIES / pid / "deploy.py").read_bytes()).hexdigest()


def worlds(card: dict) -> dict:
    from fr3.bounce import train as TR
    home = tuple((card.get("deploy") or {}).get("home_deg") or TR.BOUNCE_HOME_DEG)
    room = (card.get("deploy") or {}).get("room_deg")
    out = {"REAL": TR.REAL, "R5": TR.R5, "R5-OFF": TR.R5_OFF, "R5-HARD": TR.R5_HARD}
    if (card.get("deploy") or {}).get("clamp", {}).get("kind") == "lead":  # Bounce 8 on: what the recordings gave
        from fr3.bounce.measured import MEASURED
        out["MEASURED"] = MEASURED
    return {k: replace(w, seconds=SECONDS, home_deg=home, room_deg=room or w.room_deg) for k, w in out.items()}


def _one(job):
    pid, name, seed = job
    from fr3.bounce.evaluate import brain_for
    from fr3.bounce.sim import Sim
    if name == "MEASURED":
        from fr3.bounce.measured import MeasuredSim as Sim
    card = paths.read_json(paths.POLICIES / pid / "card.json")
    brain, Bouncer = brain_for(pid)
    s = Sim(worlds(card)[name], bouncer=Bouncer).reset(seed=seed)
    while s.run_until_decision():
        s.bot.decide(brain(s.bot.obs(s.t)))
    return name, seed, s.cause, s.bot.n_bounce, s.guard_why, round(s.t, 2)


def gate(pid: str, tries: int = TRIES, procs: int = 8) -> dict:
    card = paths.read_json(paths.POLICIES / pid / "card.json")
    names = list(worlds(card))
    jobs = [(pid, n, SEED0 + i) for n in names for i in range(tries)]
    t0 = time.time()
    with mp.get_context("spawn").Pool(procs) as P:
        rows = P.map(_one, jobs, chunksize=2)
    refused = [{"world": r[0], "seed": r[1], "t": r[5], "why": r[4]} for r in rows if r[2] == "guard"]
    return {"passed": not refused, "tries": len(rows), "worlds": names, "seconds_each": SECONDS,
            "guard_ends": len(refused), "first": refused[:3], "deploy_sha256": deploy_sha(pid),
            "hits_mean": round(float(np.mean([r[3] for r in rows])), 1), "when": time.strftime("%Y-%m-%d %H:%M"),
            "took_s": round(time.time() - t0)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy")
    ap.add_argument("--tries", type=int, default=TRIES)
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args(argv)
    r = gate(a.policy, a.tries)
    print(f"{a.policy}: {'PASS' if r['passed'] else 'FAIL'}: {r['guard_ends']} of {r['tries']} tries asked for a pose the "
          f"guard refuses; {r['hits_mean']} hits a try", flush=True)
    for f in r["first"]:
        print("  ", f)
    if not a.no_write:
        p = paths.POLICIES / a.policy / "card.json"
        card = paths.read_json(p)
        card.setdefault("deploy", {})["keepout"] = r
        paths.write_json(p, card)
    return 0 if r["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
