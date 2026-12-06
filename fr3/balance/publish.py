"""Write a balance policy's card (rule 1: before training starts).

    .venv/bin/python -m fr3.balance.publish 100            fr3-balance-100ms, a new card, status "training"
"""

from __future__ import annotations

import argparse
import datetime

import numpy as np

from fr3.dash import paths

from . import core
from .env import HIST2, THREE, VMAX, home_for

FIRST = 100  # ms; the others are its children
WORDS = {20: "fifty times", 50: "twenty times", 100: "ten times", 200: "five times"}


def card(ms: int, two: bool = False, three: bool = False) -> dict:
    if three:
        return card_three(ms)
    n, tilt, v = WORDS.get(ms, f"{1000 / ms:g} times"), np.degrees(core.TILT), np.degrees(VMAX)
    first = ms == FIRST
    hist, base = (HIST2, "fr3-balance2") if two else (core.HIST, "fr3-balance")
    return {
        "id": f"{base}-{ms}ms", "name": f"Balance 2, every {ms} ms" if two else f"Balance, every {ms} ms", "task": "balance", "robot": "fr3",
        "date": datetime.date.today().isoformat(), "status": "training", "parent": f"fr3-balance-{ms}ms" if two else None if first else f"fr3-balance-{FIRST}ms", "sample": False,
        "one_line": f"Keeps a ball on the paddle even if the arm is slow, deciding {n} a second." if two else
                    f"Keeps an orange ball on the paddle, deciding {n} a second.",
        "eli5": f"Imagine keeping a marble on a plate, but you may only look and tilt {n} a second. "
                + ("Your arm is slow to start, so you act on where the marble will be. " if two else "It looks, thinks, and tips the plate a little so the ball rolls back. ")
                + ("Someone tells you how slow." if two else "Only the wrist moves."),
        "different": (["Practised with a hollow ball, arm 60 to 300 ms late", "Is told the arm's delay, as one extra input",
                       "Remembers 12 looks, not 8"] if two else (["First policy trained for the FR3", "Answers land on the beat, never sooner or later",
                       "Only two wrist joints move, four stay still"] if first else
                      [f"Decides every {ms} ms, not every {FIRST}", "Same inputs, same network, same practice time"])),
        "glossary": {"beat": f"one look and one answer, every {ms} ms", "inference": "the network working out its answer"},
        "inputs": [
            {"name": f"Ball on the paddle, last {hist} looks", "size": 2 * hist, "unit": f"fraction of {100 * core.SPAN:g} cm", "from": "camera"},
            {"name": f"Its own last {hist} answers", "size": 2 * hist, "unit": f"fraction of {tilt:g}°", "from": "policy"},
            {"name": "Paddle tilt now", "size": 2, "unit": f"fraction of {tilt:g}°", "from": "encoders"},
            {"name": "Ball place, slow average", "size": 2, "unit": f"fraction of {100 * core.SPAN:g} cm", "from": "camera"},
            *([{"name": "Arm's delay, as measured", "size": 1, "unit": f"fraction of {1e3 * core.DELAY_SPAN:g} ms", "from": "a test"}] if two else [])],
        "outputs": [{"name": "Paddle tilt, sideways and forwards", "size": 2, "unit": f"fraction of {tilt:g}°", "to": "joints 6 and 4"}],
        "flow": {
            "nodes": [{"id": "cam", "label": "Camera", "sub": "orange ball", "kind": "sense"},
                      {"id": "enc", "label": "Encoders", "sub": "6 joints", "kind": "sense"},
                      {"id": "net", "label": "Policy", "sub": f"asked every {ms} ms", "kind": "think"},
                      {"id": "gate", "label": "Beat gate", "sub": "waits for the beat", "kind": "guard"},
                      {"id": "lim", "label": "Limiter", "sub": f"{v:.0f}°/s at most", "kind": "guard"},
                      {"id": "arm", "label": "FR3 wrist", "sub": "joints 4 and 6", "kind": "act"}],
            "edges": [{"from": "cam", "to": "net", "label": "ball place"}, {"from": "enc", "to": "net", "label": "tilt"},
                      {"from": "net", "to": "gate", "label": "tilt wanted"}, {"from": "gate", "to": "lim", "label": f"one per {ms} ms"},
                      {"from": "lim", "to": "arm", "label": "safe targets"}, {"from": "arm", "to": "enc", "label": "moves"}]},
        "network": [{"label": "Input", "size": core.n_in(hist, two)}, {"label": "Hidden", "size": 64, "act": "tanh"},
                    {"label": "Hidden", "size": 64, "act": "tanh"}, {"label": "Output", "size": core.N_OUT}],
        "training": {"algo": "PPO", "steps": 0, "loss_label": "Training loss", "score_label": "Mean seconds over 96 tries in sim, stopped at 20"},
        "results": [{"label": "One answer every", "value": ms, "unit": "ms", "kind": "spec"}],
        "deploy": {"entry": "deploy:make", "weights": "weights.npz", "rate_hz": 1000 / ms, "beat_ms": ms, "needs_calibration": True,
                   "needs_ball": True, "max_joint_speed_deg_s": round(v), "targets": ["sim"] if two else ["sim", "real"], **({"sim_delay_ms": 280} if two else {})}}


def card_three(ms: int) -> dict:
    """Balance 3: Balance 1's network, practised on the arm as measured and the racket as it is really bolted on."""
    c = card(ms)
    n = WORDS.get(ms, f"{1000 / ms:g} times")
    c.update({
        "id": f"fr3-balance3-{ms}ms", "name": f"Balance 3, every {ms} ms", "parent": f"fr3-balance-{ms}ms",
        "date": datetime.date.today().isoformat(), "status": "training",
        "one_line": f"Keeps a ball on the real racket, as it is bolted on, deciding {n} a second.",
        "eli5": f"The same marble-on-a-plate game, practised on a copy of our own arm: how late it really answers, "
                f"the racket turned the way it is really mounted, and one camera across the room. It looks and tilts {n} a second.",
        "different": ["Practised on the measured arm: 15.5 ms late, 45 ms smoothing",
                      "Racket turned -90 deg as bolted on; home j6 at +90 deg",
                      "One camera 2 m away: 10 mm error, pictures 20-70 ms old"]})
    c["deploy"] = {**c["deploy"], "home_deg": [round(float(x), 3) for x in np.degrees(home_for(THREE.mount_deg))],
                   "mount_deg": THREE.mount_deg}
    return c


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Publish a balance policy's card.")
    p.add_argument("ms", type=int)
    p.add_argument("--two", action="store_true", help="Balance 2: a hollow ball and a slow arm")
    p.add_argument("--three", action="store_true", help="Balance 3: the measured arm and the racket as mounted")
    a = p.parse_args(argv)
    c = card(a.ms, a.two, a.three)
    f = paths.POLICIES / c["id"] / "card.json"
    if f.exists():
        raise SystemExit(f"{c['id']} exists: ids are never reused")
    paths.write_json(f, c)
    print(f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
