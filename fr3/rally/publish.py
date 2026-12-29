"""Write a rally policy's card (rule 1: before training starts).   .venv/bin/python -m fr3.rally.publish fr3-rally2"""
from __future__ import annotations

import datetime
import sys

from fr3.dash import paths

from . import core


def card(pid: str) -> dict:
    n = len(core.NAMES)
    c = _card(pid, n)
    c.update(VERSIONS.get(pid, {}))
    return c


VERSIONS = {
    "fr3-rally2": {
        "name": "Rally 2: any angle, flat or spinning", "parent": "fr3-rally1",
        "one_line": "Rally 1 practised on side, flat and spinning shots, with a steeper paddle lean.",
        "eli5": "Rally 1 practised against one kind of shot. Rally 2 practises against shots from either side, flat or high, "
                "spinning or not. It may also tip its paddle further, so a flat ball can still go back up to you.",
        "different": ["Shots from up to 50 degrees each side, flat to high, spinning",
                      "Paddle may lean up to 49 degrees, not 30", "Starts from Rally 1's settings"],
    },
    "fr3-rally3": {
        "name": "Rally 3: your real seat", "parent": "fr3-rally2",
        "one_line": "Rally 2 aiming at where the cameras saw you sitting on the couch.",
        "eli5": "Rally 1 and 2 aimed at a guess of where you sit. Rally 3 aims at the place the two cameras saw you sitting on the couch "
                "during the Bounce runs, about 0.78 m from the robot's base and 55 cm past its paddle. Only that changed.",
        "different": ["Aims at your measured seat, not a guess",
                      "Your shots start 40 to 85 cm from its paddle", "Starts from Rally 2's settings"],
    },
}


def _card(pid: str, n: int) -> dict:
    return {
        "id": pid, "name": "Rally 1: you and the robot", "task": "rally", "robot": "fr3",
        "date": datetime.date.today().isoformat(), "status": "training", "parent": None, "sample": False,
        "one_line": "Hits your lob back to you on the couch, one hit each, all in the air.",
        "eli5": "You lob the ball from the couch. The robot watches it fly, works out where it will come down, and swings once "
                "to lob it back to you. Nobody has recorded your real shots yet, so it practises against a guess of you.",
        "different": ["First policy that plays with a person", "One hit each, not bouncing alone", "The base turns to reach sideways"],
        "glossary": {"Kalman filter": "a guesser that blends each new picture with where the ball should be by now"},
        "inputs": [{"name": "Ball place", "size": 3, "unit": "m", "from": "Kalman filter"},
                   {"name": "Ball speed", "size": 3, "unit": "m/s", "from": "Kalman filter"},
                   {"name": "Paddle place and lean", "size": 5, "unit": "m, rad", "from": "planner"}],
        "outputs": [{"name": "Joint targets, 100 times a second", "size": 6, "unit": "rad", "to": "clamper"}],
        "flow": {"nodes": [{"id": "cam", "label": "Cameras", "sub": "2 x 85 frames a second", "kind": "sense"},
                           {"id": "kf", "label": "Kalman filter", "sub": "where it comes down", "kind": "sense"},
                           {"id": "plan", "label": "Swing planner", "sub": "every 10 ms", "kind": "think"},
                           {"id": "clamp", "label": "Clamper", "sub": "120 deg/s, 10 in floor", "kind": "guard"},
                           {"id": "guard", "label": "Keep-out guard", "sub": "10 mm", "kind": "guard"},
                           {"id": "arm", "label": "FR3 arm", "sub": "balance home", "kind": "act"}],
                 "edges": [{"from": "cam", "to": "kf", "label": "ball pixel"}, {"from": "kf", "to": "plan", "label": "landing guess"},
                           {"from": "plan", "to": "clamp", "label": "joint targets"}, {"from": "clamp", "to": "guard", "label": "clamped targets"},
                           {"from": "guard", "to": "arm", "label": "safe targets"}]},
        "network": [{"label": "What the planner reads (no network)", "size": 11}, {"label": "Joint targets", "size": 6}],
        "training": {"algo": f"CMA-ES search over {n} planner settings (no network)", "steps": 60,
                     "loss_label": "Minus the mean score of every setting tried, per round",
                     "score_label": "Share of fair shots sent back where you can play them"},
        "results": [{"label": "Distance between the two paddles", "value": 0.85, "unit": "m", "kind": "guess"}],
    }


if __name__ == "__main__":
    f = paths.POLICIES / sys.argv[1] / "card.json"
    if f.exists():
        raise SystemExit("ids are never reused")
    paths.write_json(f, card(sys.argv[1]))
    print(f)


def finish(pid: str, x_path: str, exam_json: str, you=None, clip: str = ""):
    """After the exam: the settings (with the seat they aim at), the results, status trained."""
    import json
    import shutil

    import numpy as np
    d = paths.POLICIES / pid
    x = np.load(x_path)
    you = core.YOU if you is None else np.asarray(you, float)
    np.savez(d / "weights.npz", names=np.array(core.NAMES[:len(x)]), x=x, you=you)
    c = json.loads((d / "card.json").read_text())
    rows = {r["name"]: r for r in json.loads(open(exam_json).read())}
    res = []
    for name, label in (("you, as guessed", "casual player"), ("a steady you", "steady player")):
        if name in rows:
            res.append({"label": f"Typical rally, {label} (sim)", "value": rows[name]["median"], "unit": "returns", "kind": "sim"})
    if "a steady you" in rows:
        res.append({"label": "Steady-player rallies reaching 10 returns", "value": round(100 * rows["a steady you"]["reach10"]), "unit": "%", "kind": "sim"})
    n = sum(r["tries"] for r in rows.values())
    res.append({"label": f"Tries the keep-out guard refused, of {n}", "value": sum(r["why"].get("guard refused", 0) for r in rows.values()), "unit": "tries", "kind": "sim"})
    c["results"], c["status"] = res, "trained"
    paths.write_json(d / "card.json", c)
    if clip:
        shutil.copy(clip, d / "clip.mp4")
    return c
