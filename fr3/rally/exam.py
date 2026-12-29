"""The strict exam: the same player, one try at a time, through the real safety chain.

player -> LeadClamp (fr3/bounce: 120 deg/s, 1500 deg/s2, 10 in floor, self check) -> keep-out guard -> the arm model with
the client's own limiter (fr3/bounce/sim.Arm). The quick sim that tunes the player has none of these. Two differences from
Bounce 11's clamper, both needed here and both for the user to approve before a real run: the base may turn (it was
locked), and there are no soft walls at Bounce's room box (the paddle box in core.BOX keeps it on its side of the line).

    .venv/bin/python -m fr3.rally.exam --x out/fr3/rally/tune-a.npy --tries 60 --workers 4
"""
from __future__ import annotations

import argparse
import json
import warnings
from collections import Counter
from dataclasses import replace
from multiprocessing import get_context

import numpy as np

from . import core as C
from . import sim as R
from .core import TICK

_k = {}


class Chained(C.Player):
    """The player with the clamper, the guard and the client's limiter behind it; a refused target ends the try."""

    def arm_chain(s):
        from fr3.bounce.leadclamp import LeadClamp
        from fr3.comms.guard import shared
        if "clamp" not in _k:
            _k["clamp"] = LeadClamp(s.g.home, lock=None)
        s.clamp, s.guard = _k["clamp"], shared()
        s.clamp.reset(s.q[0])
        s.clamp.lead = True
        s.start_why = s.guard.why(np.degrees(s.q[0]))
        s.guard.begin(np.degrees(s.q[0]))
        s.refused, s.sp, s.sv, s.off, s.vpk, s.ylow = "", s.q[0].copy(), np.zeros(6), 0.0, 0.0, 9.0
        s.vlim, s.alim = np.radians(120.0), np.radians(1500.0)

    def tick(s, t, q=None):
        want = super().tick(t, q)[0]
        if not hasattr(s, "clamp"):
            s.arm_chain()
        out = s.clamp(want)
        s.refused = s.refused or s.guard.why(np.degrees(out))
        # the client's limiter, as fr3.bounce.sim.Arm.command
        d, b = out - s.sp, 0.8 * s.alim
        v = np.sqrt((b * TICK / 2) ** 2 + 2 * b * np.abs(d)) - b * TICK / 2
        w = np.copysign(np.minimum(np.minimum(v, s.vlim), np.abs(d) / TICK), d)
        s.sv = s.sv + np.clip(w - s.sv, -s.alim * TICK, s.alim * TICK)
        s.sp = s.sp + s.sv * TICK
        s.off = max(s.off, float(np.abs(s.sp - want).max()))
        s.vpk = max(s.vpk, float(np.abs(s.sv).max()))
        s.ylow = min(s.ylow, float(s.g.fk(s.sp[None])[0][0, 1]))
        return s.sp[None].copy()


def one(job):
    x, seed, pk, secs = job
    warnings.filterwarnings("ignore")
    if "g" not in _k:
        _k["g"] = R.setup()
    s = R.Sim(*_k["g"], 1, seed, x, person=replace(R.Person(), **pk), player=Chained)
    while s.alive.any() and s.t < secs and not getattr(s.bot, "refused", ""):
        s.tick()
    b = s.bot
    if b.refused:
        s.end(np.arange(1), "guard refused")
    s.end(np.arange(1), "still going")
    c = b.clamp
    on = np.isfinite(c.line)
    return dict(seed=seed, hits=int(s.hits[0]), why=s.why[0], guard=b.refused, start=b.start_why, off=np.degrees(b.off), v=np.degrees(b.vpk),
                y=b.ylow, low=float((c.low - c.line)[on].min()) * 1e3, n=dict(c.n), t=s.t)


def exam(P, x, n, seed=500_000, pk=None, secs=60.0, name=""):
    rows = P.map(one, [(x, seed + i, pk or {}, secs) for i in range(n)], chunksize=1)
    h = np.array([r["hits"] for r in rows])
    out = dict(name=name, tries=n, median=float(np.median(h)), mean=float(h.mean()), reach5=float((h >= 5).mean()), reach10=float((h >= 10).mean()),
               reach20=float((h >= 20).mean()), best=int(h.max()), why=dict(Counter(r["why"] for r in rows)),
               guard=[r["guard"] for r in rows if r["guard"]][:3], start=rows[0]["start"], floor_spare_mm=round(min(r["low"] for r in rows), 1),
               vmax=round(max(r["v"] for r in rows), 1), closest_to_you_y=round(min(r["y"] for r in rows), 3),
               changed_deg=round(float(np.median([r["off"] for r in rows])), 1),
               clamp={k: int(sum(r["n"][k] for r in rows)) for k in rows[0]["n"]}, hits=h.tolist())
    print(json.dumps({k: v for k, v in out.items() if k != "hits"}), flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--x", default="")
    p.add_argument("--tries", type=int, default=60)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default="")
    p.add_argument("--people", action="store_true", help="also a steadier and a wilder you")
    p.add_argument("--person", default="{}", help="the same for every set, e.g. {\"seat\": [0.48, -0.78, 0.33]}")
    p.add_argument("--mix", action="store_true", help="also shots from up to 50 deg each side, 18-70 cm up, spinning (what Rally 2 met)")
    a = p.parse_args()
    x = np.load(a.x) if a.x else C.START
    base = json.loads(a.person)
    res = []
    with get_context("spawn").Pool(a.workers) as P:
        res.append(exam(P, x, a.tries, pk=base, name="you, as guessed"))
        if a.people:
            res.append(exam(P, x, a.tries, pk={**base, **dict(aim_sd=(0.03, 0.05), spin_sd=6.0)}, name="a steady you"))
            res.append(exam(P, x, a.tries, pk={**base, **dict(aim_sd=(0.12, 0.18), spin_sd=20.0)}, name="a wild you"))
        if a.mix:
            res.append(exam(P, x, a.tries, pk={**base, **dict(side_deg=50.0, apex=(0.18, 0.70), spin_sd=24.0)}, name="any angle, flat or spinning"))
    if a.out:
        open(a.out, "w").write(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
