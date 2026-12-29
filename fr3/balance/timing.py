"""How long does one answer take on this computer?

    .venv/bin/python -m fr3.balance.timing              as found, then with every core kept busy

Times act() of every balance policy (look up the ball, run the network, make joint targets) on the wall
clock, paced at its own beat as it will be run, so caches are cold like they are for real.
Not in it, because no camera is connected: taking the picture and finding the ball. -> out/fr3/balance/timing.json
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import platform
import time

import numpy as np

from fr3.dash import paths, runtime
from fr3.dash.cards import load_policy
from fr3.sim import spec as S

from .evaluate import OUT


def burn(stop):
    x = np.random.rand(200, 200)
    while not stop.is_set():
        x = np.tanh(x @ x.T * 1e-2)


def measure(pid: str, calls: int, seconds: float) -> dict:
    pol = runtime.load({**load_policy(pid), "id": pid})
    rng, home = np.random.default_rng(0), np.array(S.HOME)
    T = pol.geo.face_T(home)
    obs = lambda t, ball: runtime.observation(t, home, np.zeros(6), home, T[:3, 3], None, ball)
    pol.reset(obs(0.0, None))
    n = min(calls, int(seconds / pol.beat))
    took, t0 = [], time.perf_counter()
    for k in range(-5, n):
        while (left := t0 + (k + 6) * pol.beat - time.perf_counter()) > 0:
            time.sleep(left)
        o = obs(100 + k * pol.beat, T[:3, 3] + T[:3, :3] @ np.r_[rng.normal(0, .02, 2), .02])
        a = time.perf_counter()
        pol.act(o)
        if k >= 0:
            took.append(time.perf_counter() - a)
    ms = 1e3 * np.array(took)
    return {"beat_ms": 1e3 * pol.beat, "calls": n, "median_ms": float(np.median(ms)), "p99_ms": float(np.percentile(ms, 99)),
            "worst_ms": float(ms.max()), "share_of_beat": float(ms.max() / (1e3 * pol.beat)), "late": int((ms > 1e3 * pol.beat).sum())}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Time one answer of every balance policy.")
    p.add_argument("--calls", type=int, default=1000)
    p.add_argument("--seconds", type=float, default=30.0, help="at most this long for each")
    a = p.parse_args(argv)
    ids = [d.name for d in paths.POLICIES.glob("fr3-balance*") if (d / "weights.npz").exists()]
    out = {"computer": f"{platform.system()} {platform.machine()}, {os.cpu_count()} cores", "kind": "real",
           "covers": "act() only: no camera, no ball finding, no link to the arm", "load_before": os.getloadavg()[0]}
    for name, n in (("as_found", 0), ("every_core_busy", os.cpu_count())):
        stop = mp.get_context("spawn").Event()
        ps = [mp.get_context("spawn").Process(target=burn, args=(stop,), daemon=True) for _ in range(n)]
        [x.start() for x in ps]
        time.sleep(3 if n else 0)
        out[name] = {i: measure(i, a.calls, a.seconds) for i in ids}
        stop.set()
        [x.join(5) for x in ps]
        for i, r in out[name].items():
            print(f"{name:<16}{i:<22}median {r['median_ms']:.3f}  p99 {r['p99_ms']:.3f}  worst {r['worst_ms']:.3f} ms of {r['beat_ms']:.0f}", flush=True)
    paths.write_json(OUT / "timing.json", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
