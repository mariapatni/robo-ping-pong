"""Train one balance policy at one beat, with PPO.

    .venv/bin/python -m fr3.balance.train fr3-balance-100ms

The card must already be published with status "training" (rule 1). Watch it on the dashboard's Live page.
The beat is read from the card's deploy.beat_ms. The best check on the validation tries is kept.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import shutil
import threading
import time

import numpy as np

from fr3.dash import paths
from fr3.dash.training import Training
from fr3.sim import spec as S

from . import core
from .env import BalanceEnv, geometry, home_for, model, setup
from .evaluate import PROCS, play

N_ENVS, HOURS = 8, 60.0  # HOURS of sim time, the same for every beat
VALID_SEED = 700_000


def layers_of(m) -> list:
    f = lambda l: (l.weight.detach().numpy().astype(float).copy(), l.bias.detach().numpy().astype(float).copy())
    net = m.policy.mlp_extractor.policy_net
    return [f(net[0]), f(net[2]), f(m.policy.action_net)]


def save(path, layers, beat, hist, tell, mount_deg=0.0):
    m = model(mount_deg)
    g = geometry(m)
    arrays = {f"{k}{i}": v for i, l in enumerate(layers) for k, v in zip(("W", "b"), l)}
    import mujoco
    R = float(m.geom_size[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "paddle_blade"), 0])
    tmp = path.with_suffix(".part.npz")
    np.savez(tmp, **arrays, hist=hist, tell=tell, beat=beat, radius=R, dh_a=S.DH_A, dh_d=S.DH_D, dh_alpha=S.DH_ALPHA, face=g.face,
             **({"home": home_for(mount_deg), "mount_deg": mount_deg} if mount_deg else {}))
    tmp.replace(path)


class Viewer(threading.Thread):
    """Plays the newest network in real time, for the Live page."""

    def __init__(self, t, beat, how):
        super().__init__(daemon=True)
        self.how = how
        self.t, self.beat, self.net, self.on = t, beat, None, True

    def run(self):
        import mujoco
        env = BalanceEnv(self.beat, self.how[0], seed=1, hist=self.how[1], tell=self.how[2])
        env.m.vis.global_.offwidth, env.m.vis.global_.offheight = 960, 720
        cam = mujoco.mj_name2id(env.m, mujoco.mjtObj.mjOBJ_CAMERA, "front")
        with mujoco.Renderer(env.m, 720, 960) as ren:
            while self.on:
                if self.net is None:
                    time.sleep(0.2)
                    continue
                o, _ = env.reset()
                done = False
                while not done and self.on:
                    t0 = time.time()
                    o, _, te, tr, _ = env.step(self.net(o))
                    done = te or tr
                    if time.time() - self.t._last_frame > 0.2:
                        ren.update_scene(env.d, camera=cam)
                        self.t.frame(ren.render())
                    time.sleep(max(0, self.beat - (time.time() - t0)))


def make(beat, seed, how):
    return lambda: BalanceEnv(beat, how[0], seed=seed, hist=how[1], tell=how[2])


def main(argv=None) -> int:
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

    p = argparse.ArgumentParser(description="Train one balance policy.")
    p.add_argument("id")
    p.add_argument("--hours", type=float, default=HOURS, help="hours of sim time")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    d = paths.POLICIES / a.id
    beat = paths.read_json(d / "card.json")["deploy"]["beat_ms"] / 1000
    how = setup(a.id)  # the worlds, the memory, and whether it is told the arm's delay
    total = int(a.hours * 3600 / beat)
    torch.set_num_threads(2)
    envs = VecMonitor(SubprocVecEnv([make(beat, 1000 * a.seed + i, how) for i in range(N_ENVS)], start_method="spawn"))
    rollout = int(max(256, 25.6 / beat))  # beats per env per update
    m = PPO("MlpPolicy", envs, seed=a.seed, n_steps=rollout, batch_size=512, n_epochs=8, device="cpu",
            learning_rate=lambda f: 5e-5 + 2.5e-4 * f, gamma=float(np.exp(-beat / 2.5)), gae_lambda=0.95, ent_coef=0.0,
            policy_kwargs={"net_arch": {"pi": [64, 64], "vf": [128, 128]}, "log_std_init": -1.2, "activation_fn": torch.nn.Tanh})
    pool = mp.get_context("spawn").Pool(PROCS)
    every = max(1, int(total / (rollout * N_ENVS) / 30))  # about 30 checks

    class Log(BaseCallback):
        best, n = -1.0, 0

        def _on_step(self):
            return True

        def _on_rollout_start(self):
            layers = layers_of(self.model)
            view.net = core.Net(layers, *how[1:])
            loss = self.logger.name_to_value.get("train/loss")
            if loss is None:
                return
            self.n += 1
            score = None
            if self.n % every == 0:
                r = play(pool, beat, core.Net(layers, *how[1:]), how[0], tries=96, seed=VALID_SEED)
                score = r["seconds"]
                print(self.num_timesteps, r, flush=True)
                if score > self.best:
                    self.best = score
                    save(d / "weights.npz", layers, beat, *how[1:], how[0].mount_deg)
            t.point(self.num_timesteps, loss, score)

    try:
        with Training(a.id, total) as t:
            shutil.copyfile(core.__file__, d / "deploy.py")  # frozen with this policy
            (d / "curves.csv").unlink(missing_ok=True)  # a restart draws its own line
            view = Viewer(t, beat, how)
            view.start()
            m.learn(total, callback=Log(), log_interval=1)
            view.on = False
            card = paths.read_json(d / "card.json")
            paths.write_json(d / "card.json", {**card, "training": {**card["training"], "steps": int(m.num_timesteps)}})
    finally:
        pool.terminate()
        envs.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
