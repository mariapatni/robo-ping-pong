"""Film the bounce controllers in the sim: every policy, the planner alone, and each kind of world and failure.

    .venv/bin/python -m fr3.bounce.clips                    -> out/fr3/bounce/clips/*.mp4 + clips.json, and each policy's clip.mp4

Seeds come from the test seeds of out/fr3/bounce/eval.json. Where a clip is "picked" (the longest rally, a typical one,
a failure), its caption says so and how it was picked; nothing is picked silently. All drawings are the safe kind
(plain shapes for the arm, no room), so they can go in the repo and in shared pages.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from fr3.dash import paths

from .evaluate import NOISES, OUT, TEST_SEED, brain_for, world_for
from .film import film_run
from .sim import CALM, Sim, World

CLIPS = OUT / "clips"


def pick(rows, how):
    rows = sorted(rows, key=lambda r: (r["hits"], r["t"]))
    if how == "best":
        return rows[-1]
    if how == "median":
        return rows[len(rows) // 2]
    if how == "worst-launched":
        launched = [r for r in rows if r["launches"] > 0 and r["hits"] >= 1]
        return launched[0] if launched else rows[0]
    raise ValueError(how)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="*")
    a = p.parse_args(argv)
    ev = json.loads((OUT / "eval.json").read_text())
    rows = ev["rows"]
    CLIPS.mkdir(parents=True, exist_ok=True)
    made = []
    pols = [k for k in rows if k.startswith("fr3-bounce")]
    best_mono = max([k for k in pols if "stereo" not in k] or ["planner"], key=lambda k: rows[k]["all"]["hits_mean"])

    def shoot(name, pid, world, seed, caption, how, seconds=30.0, slow=1.0, view="side"):
        if a.only and name not in a.only:
            return
        brain, Bouncer = brain_for(pid)
        sim = Sim(world, bouncer=Bouncer)
        out = CLIPS / f"{name}.mp4"
        s = film_run(sim, brain, out, seconds, label=_label(pid), slow=slow, view=view, seed=seed)
        made.append({"file": f"clips/{name}.mp4", "name": name, "policy": pid, "seed": seed, "caption": caption, "picked": how,
                     "ended": s.cause, "seconds": round(s.t, 1), "hits": s.bot.n_bounce, "slow": slow, "kind": "sim"})
        print(name, s.cause, round(s.t, 1), s.bot.n_bounce, flush=True)

    W = lambda pid: replace(world_for(pid, World()), seconds=30.0)
    r = rows[best_mono]["all"]["rows"]
    b = pick(r, "best")
    shoot("hero", best_mono, W(best_mono), b["seed"], "From rest: roll to the middle, toss, pump the height up, rally. One camera.",
          f"longest of {len(r)} test tries")
    m = pick(r, "median")
    shoot("typical", best_mono, W(best_mono), m["seed"], "A typical try: the middle one of the test tries, by hits.", f"median of {len(r)}")
    shoot("planner-same-seed", "planner", W("planner"), b["seed"], "The hand-written planner alone, same world as the first clip.",
          "same seed as the first clip")
    shoot("close-start", best_mono, replace(W(best_mono), seconds=12.0), m["seed"], "Close up and at half speed: centring, the toss, the first pumps.",
          "same seed as the typical try", seconds=12.0, slow=2.0, view="close")
    f = pick(r, "worst-launched")
    shoot("failure", best_mono, W(best_mono), f["seed"], f"A failure: it ended by '{f['cause']}' after {f['hits']} hits.", "shortest try that tossed")
    for k in pols:
        if k == best_mono:
            continue
        rr = rows[k]["all"]["rows"]
        bb = pick(rr, "best")
        shoot(k, k, W(k), bb["seed"], f"{_label(k)}: its longest test try.", f"longest of {len(rr)}")
    for name, kw in (("dead ball (bounce 0.65-0.75)", NOISES["dead ball (bounce 0.65-0.75)"]),
                     ("camera 70-100 ms late", NOISES["camera 70-100 ms late"]),
                     ("bumpy rubber (2-3 deg)", NOISES["bumpy rubber (2-3 deg)"])):
        w = replace(CALM, seconds=30.0, **kw)
        shoot("flaw-" + name.split(" (")[0].replace(" ", "-"), best_mono, w, TEST_SEED + 1, f"One flaw: {name}. Everything else at its middle.", "first test seed")
    (CLIPS / "clips.json").write_text(json.dumps(made, indent=1))
    # each policy's page gets its own clip (under 8 MB): its longest try
    for k in pols:
        src = CLIPS / ("hero.mp4" if k == best_mono else f"{k}.mp4")
        if src.exists() and src.stat().st_size < 8e6:
            dst = paths.POLICIES / k / "clip.mp4"
            dst.write_bytes(src.read_bytes())
            card = paths.read_json(paths.POLICIES / k / "card.json")
            paths.write_json(paths.POLICIES / k / "card.json", {**card, "clip_note": f"Sim, real speed, its longest of {len(rows[k]['all']['rows'])} test tries (picked); arm drawn as plain shapes"})
    print(CLIPS / "clips.json")
    return 0


def _label(pid):
    if pid == "planner":
        return "Hand-written planner (no network)"
    c = paths.read_json(paths.POLICIES / pid / "card.json")
    return c.get("name", pid) if isinstance(c, dict) else pid


if __name__ == "__main__":
    raise SystemExit(main())
