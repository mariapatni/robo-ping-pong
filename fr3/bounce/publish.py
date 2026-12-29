"""Write a bounce policy's card (rule 1: before training starts).

    .venv/bin/python -m fr3.bounce.publish fr3-bounce-1
"""

from __future__ import annotations

import argparse
import datetime

from fr3.dash import paths

from . import core
from .sim import BOUNCE_HOME_DEG

VARIANTS = {
    "fr3-bounce-1": {"name": "Bounce 1, one camera", "parent": None, "world": "measured",
                     "one_line": "Tosses a resting ball and keeps it bouncing, with one camera.",
                     "different": ["First bouncing policy for the FR3", "Asked once per bounce, not every beat",
                                   "Corrects a hand-written hit planner and Kalman filter"]},
    "fr3-bounce-stereo-1": {"name": "Bounce 1, two cameras", "parent": "fr3-bounce-1", "world": "stereo",
                            "one_line": "The same bouncer with a second camera, so it can judge depth.",
                            "different": ["A second camera at a right angle (Camera B)", "Same network, same practice"]},
    "fr3-bounce-3": {"name": "Bounce 3, one camera, no dribbling", "parent": "fr3-bounce-1", "world": "measured",
                     "one_line": "Bounces from rest with one camera; low hops and re-tosses no longer pay.",
                     "different": ["A hop under 8 cm earns nothing", "Letting the ball lie costs 3, not 1",
                                   "Bounce 1 learned to dribble; this one must rally"]},
    "fr3-bounce-2": {"name": "Bounce 2, knocked about", "parent": "fr3-bounce-1", "world": "wide",
                     "one_line": "Bounces through a wilder world: every flaw 1.6 times wider.",
                     "different": ["Every random range 1.6 times wider", "Practised longer, from Bounce 1's start"]},
}


def card(pid: str) -> dict:
    v = VARIANTS[pid]
    two = v["world"] == "stereo"
    return {
        "id": pid, "name": v["name"], "task": "bounce", "robot": "fr3", "date": datetime.date.today().isoformat(),
        "status": "training", "parent": v["parent"], "sample": False,
        "one_line": v["one_line"],
        "eli5": "Imagine bouncing a ball on a bat: first you roll it to the middle, then a small toss, then each hit a bit "
                "higher. A helper watches the ball and guesses where it will land; the policy only says how high, how "
                "hard and which way to lean, once per bounce.",
        "different": v["different"],
        "glossary": {"Kalman filter": "a guesser that blends each new picture with where the ball should be by now",
                     "apex": "the top of the ball's flight", "residual": "a small correction to a hand-written plan",
                     "restitution": "how bouncy: the speed after a bounce divided by the speed before"},
        "inputs": [
            {"name": "Resting or tossing", "size": 1, "unit": "0 or 1", "from": "planner"},
            {"name": "Where it will land", "size": 2, "unit": "fraction of 10 cm", "from": "Kalman filter"},
            {"name": "How fast it will arrive", "size": 3, "unit": "fraction of 3 m/s", "from": "Kalman filter"},
            {"name": "Time until it lands", "size": 1, "unit": "fraction of 0.5 s", "from": "Kalman filter"},
            {"name": "How unsure the guess is", "size": 3, "unit": "fraction of 2 cm, 20 ms", "from": "Kalman filter"},
            {"name": "Ball height now", "size": 1, "unit": "fraction of 30 cm", "from": "Kalman filter"},
            {"name": "Last landing miss", "size": 2, "unit": "fraction of 2 cm", "from": "Kalman filter"},
            {"name": "Last height miss", "size": 1, "unit": "fraction of 10 cm", "from": "Kalman filter"},
            {"name": "Bounciness learnt", "size": 1, "unit": "minus 0.84, over 0.1", "from": "Kalman filter"},
            {"name": "Paddle place and lean", "size": 4, "unit": "fraction of 10 cm, 0.3 rad", "from": "planner"},
            {"name": "Bounces so far", "size": 1, "unit": "fraction of 20", "from": "planner"},
            {"name": "Resting ball place", "size": 2, "unit": "fraction of 5 cm", "from": "camera"},
            {"name": "Its last answer", "size": 5, "unit": "-1 to 1", "from": "policy"}] + ([
            {"name": "Paddle sideways speed", "size": 2, "unit": "fraction of 0.3 m/s", "from": "planner"},
            {"name": "Gravity's sideways pull learnt", "size": 2, "unit": "fraction of 0.5 m/s2", "from": "Kalman filter"},
            {"name": "Paddle angle error learnt", "size": 2, "unit": "fraction of 0.05 rad", "from": "planner"}] if core.N_OBS > 27 else []),
        "outputs": [{"name": "Aim height, pull to middle, lean x2, push speed", "size": 5, "unit": "-1 to 1", "to": "hit planner"}],
        "flow": {
            "nodes": [{"id": "cam", "label": "Cameras" if two else "Camera A", "sub": "85 frames a second", "kind": "sense"},
                      {"id": "kf", "label": "Kalman filter", "sub": "where and when it lands", "kind": "sense"},
                      {"id": "net", "label": "Policy", "sub": "once per bounce", "kind": "think"},
                      {"id": "plan", "label": "Hit planner", "sub": "every 10 ms", "kind": "think"},
                      {"id": "lim", "label": "Limiter", "sub": "180 deg/s at most", "kind": "guard"},
                      {"id": "arm", "label": "FR3 arm", "sub": "bounce home", "kind": "act"}],
            "edges": [{"from": "cam", "to": "kf", "label": "ball pixel and size"}, {"from": "kf", "to": "net", "label": "landing guess"},
                      {"from": "kf", "to": "plan", "label": "landing guess"}, {"from": "net", "to": "plan", "label": "5 corrections"},
                      {"from": "plan", "to": "lim", "label": "joint targets"}, {"from": "lim", "to": "arm", "label": "safe targets"},
                      {"from": "arm", "to": "kf", "label": "paddle pose"}]},
        "network": [{"label": "Input", "size": core.N_OBS}, {"label": "Hidden", "size": 64, "act": "tanh"},
                    {"label": "Hidden", "size": 64, "act": "tanh"}, {"label": "Output", "size": core.N_ACT}],
        "training": {"algo": "PPO", "steps": 0, "loss_label": "Training loss",
                     "score_label": "Mean hits per try over 48 unseen worlds, 30 s each"},
        "results": [{"label": "Asked once per bounce, about every", "value": 0.5, "unit": "s", "kind": "spec"}],
        "deploy": {"entry": "deploy:make", "weights": "weights.npz", "rate_hz": 100, "needs_calibration": True, "needs_ball": True,
                   "max_joint_speed_deg_s": 180, "targets": ["sim"], "home_deg": list(BOUNCE_HOME_DEG), "mount_deg": -90.0,
                   "cameras": 2 if two else 1},
        "world": v["world"],
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Publish a bounce policy's card.")
    p.add_argument("id", choices=sorted(VARIANTS))
    a = p.parse_args(argv)
    c = card(a.id)
    f = paths.POLICIES / c["id"] / "card.json"
    if f.exists():
        raise SystemExit(f"{c['id']} exists: ids are never reused")
    paths.write_json(f, c)
    print(f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
