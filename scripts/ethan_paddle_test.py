"""Would Ethan's networks still work with our paddle? Scored in his simulation
with his routine evals (hold 10 s; hold 2 s then bounce to 10 cm), step by
step from his setup to ours:

    his        his 120 mm, 31 g paddle, his contact (bounciness 0.80, friction 0.01)
    tagged     our 150 mm, 70 g tagged paddle (81 mm down the wrist), his contact
    +e0.60     ... and the bounciness our sim gives bare PLA (sim/paddle.py tagged_paddle)
    +f0.35     ... and its friction

Each eval scores 0-1 (his routine.py); `score` is their mean, ~0.5 for a perfect
hold that never bounces. Runs on this machine's CPU, a few minutes.

    .venv/bin/python scripts/ethan_paddle_test.py                    # griffin
    .venv/bin/python scripts/ethan_paddle_test.py --kinds griffin gru cnn --seeds 5
    .venv/bin/python scripts/ethan_paddle_test.py --torque 0.8       # servos 20% weaker too

Writes out/ethan/paddle_test.json.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hw import ethan_bridge as eb  # noqa: E402  (puts his src on the path)

VARIANTS = {
    "his": dict(paddle=False),
    "tagged": dict(paddle=True),
    "+e0.60": dict(paddle=True, restitution=0.60),
    "+f0.35": dict(paddle=True, restitution=0.60, friction=0.35),
}


def _init(paddle: bool) -> None:
    import torch

    torch.set_num_threads(1)
    if paddle:
        eb.use_paddle()


def episode(job):
    """One of his routine evals (routine.episode, with our physics and paddle)."""
    checkpoint, name, seed, restitution, friction, torque = job
    from robo_ping_pong import routine
    from robo_ping_pong.agents import load_agent
    from robo_ping_pong.agents.base import controller_of
    from robo_ping_pong.control import AgentController
    from robo_ping_pong.simulation import Simulation, TargetSchedule

    height, hold, seconds = routine.EVALS[name]
    trained = controller_of(checkpoint)
    agent = load_agent(checkpoint, trained)
    sim = Simulation(eb.physics_with(restitution, friction), replace(trained, own_launch=True), seed,
                     offset=0.02, lateral_speed=0.03, controller_factory=partial(AgentController, agent=agent))
    sim.set_servo_strength(torque)
    sim.schedule = TargetSchedule(height, seconds if hold is None else hold, ramp=1.0)
    sim.reset(seed)
    m = sim.metrics
    sim.run(routine.SETTLE if not height else routine.STEADY)
    held, apex_sum, apex_count = m.hold_time, m.apex_sum, m.apex_count
    sim.run(seconds - sim.data.time)
    fail = m.failure_reason if m.failed else None
    if not height:
        return name, (m.hold_time - held) / (seconds - routine.SETTLE), fail
    if m.apex_count == apex_count:
        return name, 0.0, fail
    apex = (m.apex_sum - apex_sum) / (m.apex_count - apex_count)
    return name, m.duration / seconds * math.exp(-abs(apex - height) / 0.04), fail


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kinds", nargs="+", default=["griffin"], help="bundled networks, or policy.pt paths")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--torque", type=float, default=1.0, help="servo strength (0.8: 20%% weaker)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    args = p.parse_args(argv)

    from robo_ping_pong.routine import EVALS

    out = eb.ROOT / "out" / "ethan"
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    print(f"{'network':<20}{'setup':<10}{'hold':>7}{'10cm':>7}{'score':>7}   failures")
    for kind in args.kinds:
        ckpt = str(eb.policy_path(kind))
        for v in args.variants:
            spec = VARIANTS[v]
            jobs = [(ckpt, name, seed, spec.get("restitution"), spec.get("friction"), args.torque)
                    for name in EVALS for seed in range(args.seeds)]
            t0 = time.time()
            with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"),
                                     initializer=_init, initargs=(spec["paddle"],)) as pool:
                found = list(pool.map(episode, jobs))
            row = {name: round(sum(x for n, x, _ in found if n == name) / args.seeds, 3) for name in EVALS}
            row["score"] = round(sum(row[n] for n in EVALS) / len(EVALS), 3)
            fails = {}
            for n, _, f in found:
                if f:
                    fails[f"{n}: {f}"] = fails.get(f"{n}: {f}", 0) + 1
            row["failures"] = fails
            results.setdefault(kind, {})[v] = row
            print(f"{kind:<20}{v:<10}{row['hold']:>7.3f}{row['10cm']:>7.3f}{row['score']:>7.3f}   "
                  f"{', '.join(f'{k} x{c}' for k, c in fails.items()) or '-'}   ({time.time() - t0:.0f} s)",
                  flush=True)
    (out / "paddle_test.json").write_text(json.dumps(
        {"seeds": args.seeds, "torque": args.torque, "results": results}, indent=1))
    print(f"wrote {out / 'paddle_test.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
