"""Play the newest bounce policy in the sim, over and over, for the dashboard's Live page (Sim side).

    .venv/bin/python -m fr3.bounce.loop                 # newest trained fr3-bounce-* policy, a new world every try
    .venv/bin/python -m fr3.bounce.loop --id fr3-bounce-1

Writes out/fr3/bounce/live/sim-bounce.jpg about ten times a second; cameras.json lists it as "Bounce (sim, on loop)".
Each try draws a fresh world from the policy's own ranges, so you see it cope with different balls, arms and cameras.
It picks up new weights when a training run saves a better check. Run it in tmux; it never touches the real arm.
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import replace

import cv2

from fr3.dash import paths

from .evaluate import brain_for

LIVE = paths.ROOT / "out" / "fr3" / "bounce" / "live"
FILE = LIVE / "sim-bounce.jpg"
ORDER = ["fr3-bounce-stereo-1", "fr3-bounce-1"]  # the two-camera policy really rallies; the one-camera ones dribble or drop


def newest(pref=None):
    for pid in ([pref] if pref else []) + ORDER:
        if pid and (paths.POLICIES / pid / "weights.npz").exists():
            return pid
    return "planner"


def main(argv=None) -> int:
    from .film import Painter, status_lines
    from .sim import Sim
    from .train import stages_of
    p = argparse.ArgumentParser()
    p.add_argument("--id")
    p.add_argument("--fps", type=float, default=10.0)
    a = p.parse_args(argv)
    LIVE.mkdir(parents=True, exist_ok=True)
    painter = Painter()
    seed, stamp, pid, brain, Bouncer, world = 7_000_000, None, None, None, None, None
    while True:
        want = newest(a.id)
        f = paths.POLICIES / want / "weights.npz"
        st = f.stat().st_mtime if f.exists() else 0
        if want != pid or st != stamp:
            pid, stamp = want, st
            brain, Bouncer = brain_for(pid)
            card = paths.read_json(paths.POLICIES / pid / "card.json") if pid != "planner" else {}
            # the first step of a staged policy's ladder is the rig as measured; its last (the training world) is the
            # hardest, where every controller drops in seconds, which makes a good policy look bad on the dashboard
            dep = (card or {}).get("deploy") or {}
            if dep.get("clamp") and dep.get("vel_deg_s"):  # Bounce 8 on: the rig as measured, its limiter included
                from .measured import MEASURED
                world = replace(MEASURED, seconds=40.0)
            else:
                world = replace(stages_of(card or {})[0][1], seconds=40.0)
            if dep.get("home_deg"):
                world = replace(world, home_deg=tuple(dep["home_deg"]))
            name = card.get("name", "Hand-written planner") if card else "Hand-written planner"
        sim = Sim(world, bouncer=Bouncer).reset(seed=seed)
        seed += 1
        t0, last = time.time(), 0.0
        while not sim.done:
            sim.tick()
            if sim.bot.wants_decision:
                sim.bot.decide(brain(sim.bot.obs(sim.t)))
            if time.time() - last >= 1.0 / a.fps:
                last = time.time()
                img = painter.draw(sim.arm.q, sim.ball.p, sim.bot, sim.t, f"{name}   try {seed - 7_000_000}", status_lines(sim))
                _write(img)
            lag = sim.t - (time.time() - t0)
            if lag > 0:
                time.sleep(lag)
        img = painter.draw(sim.arm.q, sim.ball.p, sim.bot, sim.t, f"{name}   try {seed - 7_000_000}", status_lines(sim) + [f"ended: {sim.cause}"])
        for _ in range(int(1.5 * a.fps)):
            _write(img)
            time.sleep(1.0 / a.fps)


def _write(img):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 82])
    if ok:
        tmp = FILE.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(buf.tobytes())
        os.replace(tmp, FILE)


if __name__ == "__main__":
    raise SystemExit(main())
