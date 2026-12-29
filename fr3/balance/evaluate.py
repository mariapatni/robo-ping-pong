"""Test balance policies on worlds they were not trained on, against two things that were never trained.

    .venv/bin/python -m fr3.balance.evaluate          every fr3-balance-* policy -> out/fr3/balance/eval.json

Every row plays the same seeds: same balls, same pushes, same made-up arms.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from dataclasses import replace
from pathlib import Path

import numpy as np

from fr3.dash import paths

from . import core
from .env import HIST2, LATE, BalanceEnv, World, fixed

OUT = paths.ROOT / "out" / "fr3" / "balance"
TEST_SEED = 1_000_000  # training seeds are far below
SECONDS = 20.0
PROCS = 6
DELAYS = (0.01, 0.05, 0.10, 0.15, 0.20, 0.30)


class Level:
    """Do nothing: keep the paddle where home puts it."""

    def __call__(self, o):
        return np.zeros(2)


class ByHand:
    """The classic: push back on place, speed and a slow average. Gains searched per beat, see tune()."""

    def __init__(self, beat, gains):
        self.beat, self.g = beat, gains

    def __call__(self, o):
        h = o[:2 * core.HIST].reshape(-1, 2)
        kp, kd, ki = self.g
        return np.clip(-(kp * h[0] + kd * (h[0] - h[1]) / self.beat + ki * o[-2:]), -1, 1)


class Predictor:
    """Hand-written and told the arm's delay: estimates the ball, rolls it forward over everything already on its
    way to the arm, then pushes back (LQR). The yardstick for a policy that is told the delay too."""
    hist, tell = HIST2, True
    DT, CAM, SWAY = 0.01, 0.05, 1.5e-3  # s; s, how old a picture is taken to be; m, how noisy

    def __init__(self, beat, r):
        self.beat, self.n, self.g = beat, round(beat / self.DT), 0.6 * 9.81
        Q, A, Bm, P = np.diag([1 / .0785 ** 2, .02 / .15 ** 2]) * beat, np.array([[1, beat], [0, 1]]), np.array([[self.g * beat ** 2 / 2], [self.g * beat]]), np.eye(2)
        for _ in range(3000):
            K = np.linalg.solve(r * beat / core.TILT ** 2 + Bm.T @ P @ Bm, Bm.T @ P @ A)
            P = Q + A.T @ P @ (A - Bm @ K)
        self.K = K[0]
        b = beat
        F, Qk = np.array([[1, b, b * b / 2], [0, 1, b], [0, 0, 1]]), np.diag([1e-8, .06 ** 2 / 4 * b + (.03 * b) ** 2, 1e-7 * b])
        Pk, H, self.L = np.diag([self.SWAY ** 2, .05 ** 2, (self.g * np.radians(1)) ** 2]), np.array([[1.0, 0, 0]]), []
        for _ in range(round(30 / beat)):
            Pp = F @ Pk @ F.T + Qk
            L = Pp @ H.T / (H @ Pp @ H.T + self.SWAY ** 2)
            Pk = (np.eye(3) - L @ H) @ Pp
            self.L.append(L[:, 0])

    def reset(self):
        self.k, self.sent, self.x, self.tilts, self.tilt = 0, [], None, [], np.zeros(2)

    def __call__(self, o):
        z, delay = o[:2] * core.SPAN, round(float(o[-1]) * core.DELAY_SPAN / self.DT)
        cam, now = round(self.CAM / self.DT), self.k * self.n
        end = now + self.n + delay  # when this answer starts to work
        while len(self.tilts) < end:  # what the arm is on its way to do, at a middling speed cap
            i = (len(self.tilts) - delay) // self.n - 1
            u = self.sent[i] if 0 <= i < len(self.sent) else np.zeros(2)
            self.tilt = self.tilt + np.clip(u - self.tilt, -np.radians(30) * self.DT, np.radians(30) * self.DT)
            self.tilts.append(self.tilt)
        def go(x, a, b):
            x = x.copy()
            for s in range(max(a, 0), b):
                ac = self.g * self.tilts[s] + x[2]
                x[0], x[1] = x[0] + self.DT * x[1], x[1] + self.DT * ac
            return x
        if self.x is None:
            self.x = np.stack([z, np.zeros(2), np.zeros(2)])
        else:
            self.x = go(self.x, now - self.n - cam, now - cam)
            self.x = self.x + self.L[min(self.k, len(self.L) - 1)][:, None] * (z - self.x[0])[None]
        y = go(self.x, now - cam, end)
        u = np.clip(-(self.K[0] * y[0] + self.K[1] * y[1]) - y[2] / self.g, -core.TILT, core.TILT)
        self.sent.append(u)
        self.k += 1
        return u / core.TILT


_envs: dict = {}


def _play(job):
    beat, brain, world, seeds, seconds = job
    hist, tell = getattr(brain, "hist", core.HIST), getattr(brain, "tell", False)
    key = (beat, seconds, hist, tell)
    if key not in _envs:
        _envs[key] = BalanceEnv(beat, seconds=seconds, hist=hist, tell=tell)
    env = _envs[key]
    env.cfg = world
    out = []
    for s in seeds:
        o, _ = env.reset(seed=int(s))
        if hasattr(brain, "reset"):
            brain.reset()
        offs, acts, done = [], [], False
        while not done:
            a = brain(o)
            o, _, te, tr, i = env.step(a)
            offs.append(i["off"])
            acts.append(np.clip(a, -1, 1))
            done = te or tr
        d = np.diff(acts, axis=0)
        out.append((i["t"], i["cause"] == "kept", float(np.sqrt(np.mean(np.square(offs)))), float(np.abs(d).mean()) if len(d) else 0.0))
    return out


def play(pool, beat, brain, world=None, tries=96, seed=TEST_SEED, seconds=SECONDS) -> dict:
    seeds = np.array_split(np.arange(seed, seed + tries), PROCS * 2)
    rows = [r for part in pool.map(_play, [(beat, brain, world or World(), s, seconds) for s in seeds]) for r in part]
    t, kept, off, _ = map(np.array, zip(*rows))
    k = kept.astype(bool)
    return {"tries": tries, "kept": float(k.mean()), "seconds": float(t.mean()),
            "off_mm": float(1e3 * np.median(off[k])) if k.any() else None}


def tune(pool, beat) -> tuple:
    """The best hand gains, searched on the training worlds (never the test seeds)."""
    best = (-1, None)
    for kp in (.1, .2, .3, .45, .6, .8):
        for kd in (.1, .2, .3, .45):
            for ki in (.1, .3):
                r = play(pool, beat, ByHand(beat, (kp, kd, ki)), tries=48, seed=500_000)
                best = max(best, (r["seconds"], (kp, kd, ki)))
    return best[1]


def load_net(pid: str):
    w = np.load(paths.POLICIES / pid / "weights.npz")
    net = core.Net([(w[f"W{i}"], w[f"b{i}"]) for i in range(sum(k.startswith("W") for k in w.files))],
                   int(w["hist"]) if "hist" in w.files else core.HIST, bool(w["tell"]) if "tell" in w.files else False)
    return net, float(w["beat"])


def late(pool, pid, tries) -> dict:
    """One policy, or the predictor when it is (beat,), in Balance 2's worlds with the arm's delay pinned."""
    net, beat = (None, pid[0]) if isinstance(pid, tuple) else load_net(pid)
    if net is None:
        best = max((play(pool, beat, Predictor(beat, r), LATE, tries=48, seed=500_000)["seconds"], r) for r in (.3, 1, 3, 10, 30))
        net = Predictor(beat, best[1])
    run = lambda **kw: play(pool, beat, net, replace(LATE, **kw), tries=tries)
    pin = lambda d: {"arm_delay": (d, d)}
    row = {"beat_ms": 1e3 * beat, "mixed": run()}
    for name, kw in (("calm", {"push_every": 0.0}), ("gentle", {"push_low": None, "push_v": 0.03}), ("hard", {"push_low": None, "push_v": 0.06})):
        row[name] = [run(**pin(d), **kw) for d in LATE_AT]
    g = {"push_low": None, "push_v": 0.03}
    row["told_60_low"], row["told_60_high"] = (run(**pin(.28), **g, tell_err=0.0, tell_bias=b) for b in (-.06, .06))
    row["told_exactly"] = run(**pin(.28), **g, tell_err=0.0)
    row["told_280_is_100"] = run(**pin(.10), **g, tell_as=.28)
    row["cap_20"] = run(**pin(.28), **g, vmax=(20.0, 20.0))
    return row


LATE_AT = (0.06, 0.10, 0.16, 0.20, 0.28, 0.30)
STILL = {"start_v": 0.0, "start_r": 0.010}  # set down by hand near the middle, not rolling


def starts(ids, tries) -> int:
    """Most drops at 280 ms come in the first 2 s. Is it the rolling start? Gentle pushes, arm 280 ms late."""
    g = {"arm_delay": (.28, .28), "push_low": None, "push_v": 0.03}
    out = {"tries": tries, "seconds": SECONDS, "arm_delay_ms": 280, "still": STILL, "rows": {}}
    with mp.get_context("spawn").Pool(PROCS) as pool:
        for pid in [*ids, *[(b,) for b in sorted({load_net(i)[1] for i in ids})]]:
            if isinstance(pid, str):
                (net, beat), key = load_net(pid), pid
            else:
                beat, key = pid[0], f"predictor-{1e3 * pid[0]:.0f}ms"
                net = Predictor(beat, max((play(pool, beat, Predictor(beat, r), LATE, tries=48, seed=500_000)["seconds"], r) for r in (.3, 1, 3, 10, 30))[1])
            out["rows"][key] = {"beat_ms": 1e3 * beat, "rolling": play(pool, beat, net, replace(LATE, **g), tries=tries),
                                "still": play(pool, beat, net, replace(LATE, **g, **STILL), tries=tries)}
            print(key, {k: round(100 * v["kept"]) for k, v in out["rows"][key].items() if k != "beat_ms"}, flush=True)
            paths.write_json(OUT / "eval-start.json", out)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Test the balance policies.")
    p.add_argument("--tries", type=int, default=192)
    p.add_argument("--late", action="store_true", help="every policy in Balance 2's worlds, with the predictor -> eval-late.json")
    p.add_argument("--start", action="store_true", help="a rolling start against a still one, arm 280 ms late -> eval-start.json")
    a = p.parse_args(argv)
    p2 = sorted((d.name for d in paths.POLICIES.glob("fr3-balance*-*ms") if (d / "weights.npz").exists()), key=lambda i: load_net(i)[1])
    if a.late:
        out = {"tries": a.tries, "seconds": SECONDS, "delays_ms": [1e3 * d for d in LATE_AT], "rows": {}}
        with mp.get_context("spawn").Pool(PROCS) as pool:
            for pid in [*p2, *[(b,) for b in sorted({load_net(i)[1] for i in p2})]]:
                key = pid if isinstance(pid, str) else f"predictor-{1e3 * pid[0]:.0f}ms"
                out["rows"][key] = late(pool, pid, a.tries)
                print(key, flush=True)
                paths.write_json(OUT / "eval-late.json", out)
        return 0
    if a.start:
        return starts(p2, a.tries)
    ids = sorted((d.name for d in paths.POLICIES.glob("fr3-balance-*") if (d / "weights.npz").exists()), key=lambda i: load_net(i)[1])
    out = {"tries": a.tries, "seconds": SECONDS, "delays_ms": [1e3 * d for d in DELAYS], "policies": {}}
    with mp.get_context("spawn").Pool(PROCS) as pool:
        for pid in ids:
            net, beat = load_net(pid)
            gains = tune(pool, beat)
            row = {"beat_ms": 1e3 * beat, "hand_gains": gains, "world": play(pool, beat, net, tries=a.tries),
                   "by_hand": play(pool, beat, ByHand(beat, gains), tries=a.tries),
                   "level": play(pool, beat, Level(), tries=a.tries)}
            row["by_delay"] = [play(pool, beat, net, fixed(arm_delay=(x, x)), tries=a.tries) for x in DELAYS]
            row["calm"] = play(pool, beat, net, fixed(push_every=0.0), tries=a.tries)
            row["levelled"] = play(pool, beat, net, fixed(level=np.radians(0.5)), tries=a.tries)
            out["policies"][pid] = row
            print(pid, json.dumps(row), flush=True)
    paths.write_json(OUT / "eval.json", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
