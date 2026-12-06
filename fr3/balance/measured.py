"""The balance policies on an arm that answers like our real FR3 (measured 2026-12-03).

    .venv/bin/python -m fr3.balance.measured [--tries 96]   -> out/fr3/balance/eval-measured.json

Each policy, and the hand-written predictor at each beat, plays four arms, everything else as in
the world it trained in (Balance 1: World(); Balance 2 and the predictor: LATE), gentle pushes:
  trained:    the arm it practised on (delay drawn from its training range, no smoothing)
  measured:   the real arm as the sim now has it: 15.5 ms delay, 45 ms smoothing, 20 Hz servo
  no_smooth:  the measured delay without the smoothing, to see what the smoothing costs
  as_delay:   the same total (about 60 ms) as a pure delay, no smoothing: is a plain delay a fair
              stand-in when training?
  real:       (2026-12-05) the setup as it now is, the same for every policy: the measured arm, the racket turned
              -90 deg as bolted on, one camera 2 m away (Balance 3's camera: 10 mm constant error, 20-70 ms old)
Policies that are told the delay are told 60 ms (delay + smoothing) on the measured arms.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
from dataclasses import replace

from fr3.dash import paths
from fr3.sim import spec as S

from .env import LATE, THREE, World
from .evaluate import OUT, PROCS, Predictor, load_net, play

DELAY, TAU = round(S.LATENCY, 3), S.SERVO_TAU
TOLD = DELAY + TAU
GENTLE = {"push_low": None, "push_v": 0.03}


def arms(base: World) -> dict:
    told = {"tell_err": 0.0, "tell_as": TOLD}
    pinned = {"arm_delay": (DELAY, DELAY), "servo_hz": (S.SERVO_HZ, S.SERVO_HZ), "wobble": 0.0}
    return {"trained": replace(base, **GENTLE),
            "measured": replace(base, **GENTLE, **pinned, arm_tau=(TAU, TAU), **told),
            "no_smooth": replace(base, **GENTLE, **pinned, **(told | {"tell_as": DELAY})),
            "as_delay": replace(base, **GENTLE, **(pinned | {"arm_delay": (TOLD, TOLD)}), **told),
            "real": replace(THREE, **GENTLE, **pinned, arm_tau=(TAU, TAU), **told)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tries", type=int, default=96)
    p.add_argument("--out", default="eval-measured.json", help="file name in out/fr3/balance/")
    a = p.parse_args(argv)
    ids = sorted(i.name for i in paths.POLICIES.glob("fr3-balance*") if (i / "weights.npz").is_file())
    out = {"tries": a.tries, "delay_ms": 1e3 * DELAY, "smooth_ms": 1e3 * TAU, "rows": {}}
    with mp.get_context("spawn").Pool(PROCS) as pool:
        jobs = [(i, *load_net(i)) for i in ids]
        for beat in sorted({b for _, _, b in jobs}):
            r = max((play(pool, beat, Predictor(beat, r), LATE, tries=48, seed=500_000)["seconds"], r) for r in (.3, 1, 3, 10, 30))[1]
            jobs.append((f"predictor-{1e3 * beat:.0f}ms", Predictor(beat, r), beat))
        for key, net, beat in jobs:
            base = LATE if key.startswith(("fr3-balance2-", "predictor-")) else THREE if key.startswith("fr3-balance3-") else World()
            row = {"beat_ms": 1e3 * beat}
            for name, w in arms(base).items():
                row[name] = play(pool, beat, net, w, tries=a.tries)
            out["rows"][key] = row
            print(key, {k: round(100 * v["kept"]) for k, v in row.items() if k != "beat_ms"}, flush=True)
            paths.write_json(OUT / a.out, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
