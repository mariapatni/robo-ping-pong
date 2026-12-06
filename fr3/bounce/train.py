"""Train one bounce policy with PPO: one step per bounce.

    .venv/bin/python -m fr3.bounce.train fr3-bounce-1 --steps 700000

The card must already be published with status "training" (rule 1). The Live page shows the newest network playing.
The best check on 48 unseen worlds is kept (score: mean hits per 30 s try).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import shutil
import threading
import time
from dataclasses import replace

import numpy as np

from fr3.dash import paths
from fr3.dash.training import Training
from fr3.sim import spec as S

from . import core
from .env import GAMMA, BounceEnv
from .evaluate import PROCS, one, summary
from .sim import World, geometry

N_ENVS = 14  # twice the cores: bounces take uneven time, and the workers step in lockstep
VALID_SEED = 900_000
OUT = paths.ROOT / "out" / "fr3" / "bounce"


def world_of(card: dict) -> World:
    w = card.get("world", "measured")
    return {"measured": World(), "stereo": World(stereo=True), "wide": World(scale=1.6)}[w]


def layers_of(m) -> list:
    f = lambda l: (l.weight.detach().numpy().astype(float).copy(), l.bias.detach().numpy().astype(float).copy())
    net = m.policy.mlp_extractor.policy_net
    return [f(net[0]), f(net[2]), f(m.policy.action_net)]


def save(path, layers, card):
    g = geometry()
    arrays = {f"{k}{i}": v for i, l in enumerate(layers) for k, v in zip(("W", "b"), l)}
    tmp = path.with_suffix(".part.npz")
    np.savez(tmp, **arrays, dh_a=S.DH_A, dh_d=S.DH_D, dh_alpha=S.DH_ALPHA, face=g.face, home=g.home, mount_deg=-90.0,
             cameras=card["deploy"].get("cameras", 1))
    tmp.replace(path)


def load_into(m, pid):
    """Start from another policy's actor (its value net starts fresh)."""
    import torch
    w = np.load(paths.POLICIES / pid / "weights.npz")
    net = m.policy.mlp_extractor.policy_net
    with torch.no_grad():
        for i, lin in enumerate([net[0], net[2], m.policy.action_net]):
            lin.weight.copy_(torch.tensor(w[f"W{i}"]))
            lin.bias.copy_(torch.tensor(w[f"b{i}"]))


class Viewer(threading.Thread):
    """Plays the newest network in real time, for the Live page."""

    def __init__(self, t, world):
        super().__init__(daemon=True)
        self.t, self.world, self.net, self.on = t, world, None, True

    def run(self):
        from .film import Painter, status_lines
        from .sim import Sim
        painter = Painter()
        sim = Sim(replace(self.world, seconds=40.0))
        seed = 5_000_000
        while self.on:
            if self.net is None:
                time.sleep(0.2)
                continue
            net = self.net
            sim.reset(seed=seed)
            seed += 1
            t0 = time.time()
            while not sim.done and self.on:
                sim.tick()
                if sim.bot.wants_decision:
                    sim.bot.decide(net(sim.bot.obs(sim.t)))
                if time.time() - self.t._last_frame > 0.2:
                    self.t.frame(painter.draw(sim.arm.q, sim.ball.p, sim.bot, sim.t, self.t.info["name"] + " (training)", status_lines(sim)))
                lag = sim.t - (time.time() - t0)
                if lag > 0:
                    time.sleep(lag)
        painter.close()


def make(world, seed):
    return lambda: BounceEnv(world, seed=seed)


def main(argv=None) -> int:
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

    p = argparse.ArgumentParser(description="Train one bounce policy.")
    p.add_argument("id")
    p.add_argument("--steps", type=int, default=700_000, help="bounces (decisions) in all")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init", help="start from this policy's network")
    a = p.parse_args(argv)
    d = paths.POLICIES / a.id
    card = paths.read_json(d / "card.json")
    world = world_of(card)
    torch.set_num_threads(1)
    envs = VecMonitor(SubprocVecEnv([make(world, 1000 * a.seed + i) for i in range(N_ENVS)], start_method="spawn"),
                      info_keywords=("hits",))
    m = PPO("MlpPolicy", envs, seed=a.seed, n_steps=256, batch_size=512, n_epochs=10, device="cpu",
            learning_rate=lambda f: 5e-5 + 2.5e-4 * f, gamma=GAMMA, gae_lambda=0.95, ent_coef=0.0, clip_range=0.2,
            policy_kwargs={"net_arch": {"pi": [64, 64], "vf": [128, 128]}, "log_std_init": -1.0, "activation_fn": torch.nn.Tanh})
    if a.init:
        load_into(m, a.init)
    pool = mp.get_context("spawn").Pool(PROCS)
    per_update = 256 * N_ENVS
    every = max(1, a.steps // per_update // 24)  # about 24 checks
    OUT.mkdir(parents=True, exist_ok=True)
    log = open(OUT / f"train-{a.id}.jsonl", "a")

    def check(layers, tries=48):
        # each try plays with this network: write it where one() can find it, in a scratch policy folder
        tmp = paths.ROOT / "out" / "fr3" / "bounce" / "check" / a.id
        tmp.mkdir(parents=True, exist_ok=True)
        save(tmp / "weights.npz", layers, card)
        shutil.copyfile(core.__file__, tmp / "deploy.py")
        rows = pool.map(_one_at, [(str(tmp), VALID_SEED + i, replace(world, seconds=30.0)) for i in range(tries)])
        return summary(rows)

    class Log(BaseCallback):
        best, n = -1.0, 0

        def _on_step(self):
            return True

        def _on_rollout_start(self):
            layers = layers_of(self.model)
            view.net = core.Net(layers)
            loss = self.logger.name_to_value.get("train/loss")
            if loss is None:
                return
            self.n += 1
            score, s = None, None
            if self.n % every == 0:
                s = check(layers)
                score = s["hits_mean"]
                print(self.num_timesteps, {k: v for k, v in s.items()}, flush=True)
                if score > self.best:
                    self.best = score
                    save(d / "weights.npz", layers, card)
            ep = [e["r"] for e in self.model.ep_info_buffer] if self.model.ep_info_buffer else []
            hits = [e["hits"] for e in self.model.ep_info_buffer] if self.model.ep_info_buffer else []
            log.write(json.dumps({"step": self.num_timesteps, "loss": loss, "ep_reward": float(np.mean(ep)) if ep else None,
                                  "ep_hits": float(np.mean(hits)) if hits else None, "check": s, "time": time.time()}) + "\n")
            log.flush()
            t.point(self.num_timesteps, loss, score)

    try:
        with Training(a.id, a.steps) as t:
            shutil.copyfile(core.__file__, d / "deploy.py")  # frozen with this policy
            (d / "curves.csv").unlink(missing_ok=True)
            # the hand-written planner alone, as the starting point on the same check
            base = check([(np.zeros((64, core.N_OBS)), np.zeros(64)), (np.zeros((64, 64)), np.zeros(64)), (np.zeros((core.N_ACT, 64)), np.zeros(core.N_ACT))])
            print("planner alone", base, flush=True)
            log.write(json.dumps({"step": 0, "planner": base, "time": time.time()}) + "\n")
            view = Viewer(t, world)
            view.start()
            m.learn(a.steps, callback=Log(), log_interval=1)
            view.on = False
            s = check(layers_of(m))  # the last network too: kept if it beats the best check
            if s["hits_mean"] > Log.best:
                save(d / "weights.npz", layers_of(m), card)
            card = paths.read_json(d / "card.json")
            paths.write_json(d / "card.json", {**card, "training": {**card["training"], "steps": int(m.num_timesteps)}})
    finally:
        pool.terminate()
        envs.close()
    return 0


def _one_at(args):
    """evaluate.one for a network kept in a scratch folder (same frozen-core loading as a published policy)."""
    import importlib.util
    from pathlib import Path
    from .sim import Sim
    folder, seed, world = args
    folder = Path(folder)
    spec = importlib.util.spec_from_file_location("bounce_check", folder / "deploy.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    w = np.load(folder / "weights.npz")
    net = mod.Net([(w[f"W{i}"], w[f"b{i}"]) for i in range(3)])
    s = Sim(world, bouncer=mod.Bouncer).reset(seed=seed)
    while s.run_until_decision():
        s.bot.decide(net(s.bot.obs(s.t)))
    apex = [L["seen_apex"] for L in s.bot.log if L.get("seen_apex") is not None]
    err = [np.hypot(*L["err_mm"]) for L in s.bot.log if L.get("err_mm") is not None and L["kind"] == "hit"]
    return {"seed": seed, "cause": s.cause, "t": s.t, "hits": s.bot.n_bounce, "launches": sum(L["kind"] == "launch" for L in s.bot.log),
            "big": int(sum(x > 0.15 for x in apex)), "err_mm": float(np.median(err)) if err else None}


if __name__ == "__main__":
    raise SystemExit(main())
