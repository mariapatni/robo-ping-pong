"""Train the keep-up policy: PPO, a small MLP, CPU only.

    .venv/bin/python scripts/train_keepup.py                 # 5M steps
    .venv/bin/python scripts/train_keepup.py --steps 1e6 --run smoke
    .venv/bin/python scripts/train_keepup.py --randomize --steps 1e7 --run v2

This is its own policy, kept apart from the return policy in
docs/reward-design.md: its own env (sim/keepup.py), its own reward, its own
checkpoints under policies/keepup/<run>/. Nothing here reads or writes the
return policy's weights or reward terms.

Measured before training, so the curve has something to be judged against:
holding the paddle level (a zero action) averages 3.9 bounces, and uniform
random actions 0.9. A policy that does not clear 3.9 has learned nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def config(randomize: bool, episode_s: float | None, plant: str = "sim"):
    from sim.keepup import KeepUpConfig

    over = {} if episode_s is None else {"episode_s": episode_s}
    if plant == "real":
        return KeepUpConfig.real(**over)
    if plant == "dead":
        return KeepUpConfig.dead(**over)
    if plant == "string":
        return KeepUpConfig.string(**over)
    if plant == "wild":
        return KeepUpConfig.wild(**over)
    if plant == "balance":
        from sim.balance import balance_config
        return balance_config(**over)
    if plant == "balance_hard":
        from sim.balance import balance_hard_config
        return balance_hard_config(**over)
    if plant == "balance_string":
        from sim.balance import balance_config
        return balance_config(**over)
    return KeepUpConfig.randomized(**over) if randomize else KeepUpConfig(**over)


def env_class(plant: str):
    """The task: keep-up, or holding the ball still on the paddle."""
    if plant == "balance":
        from sim.balance import BalanceEnv
        return BalanceEnv
    if plant == "balance_hard":
        from sim.balance import BalanceHardEnv
        return BalanceHardEnv
    if plant == "balance_string":
        from sim.balance import BalanceStringEnv
        return BalanceStringEnv
    from sim.keepup import KeepUpEnv
    return KeepUpEnv


def make_env(rank: int, seed: int, randomize: bool = False, episode_s: float | None = None, plant: str = "sim"):
    def thunk():
        env = env_class(plant)(config(randomize, episode_s, plant))
        env.reset(seed=seed + rank)
        return env

    return thunk


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", type=float, default=5e6)
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run", default="default", help="subdirectory of policies/keepup/")
    p.add_argument("--randomize", action="store_true",
                   help="wide drops, randomised physics, sensor noise and pushes")
    p.add_argument("--resume", type=int, default=None,
                   help="continue this run from its checkpoint at this step count")
    p.add_argument("--plant", choices=("sim", "real", "dead", "string", "wild", "balance", "balance_hard", "balance_string"), default="sim",
                   help="real: the arm as it is now - printed 150 mm PLA paddle, camera noise and lag "
                        "(KeepUpConfig.real); dead: the same with a face that barely bounces (KeepUpConfig.dead)")
    p.add_argument("--reset-std", type=float, default=None,
                   help="on resume, set the policy's action noise (std, in action units) to this")
    p.add_argument("--start-stage", type=int, default=0, help="curriculum stage to start at")
    p.add_argument("--episode-s", type=float, default=None,
                   help="episode time limit; longer practises the drift that ends long rallies")
    p.add_argument("--gamma", type=float, default=0.99,
                   help="discount; 0.99 looks ~3 s ahead at 30 Hz, 0.995 ~7 s")
    p.add_argument("--lr", type=float, default=3e-4, help="learning rate at the start of this run")
    p.add_argument("--lr-end", type=float, default=0.0,
                   help="learning rate at the end; tapering lets PPO settle instead of wobbling")
    p.add_argument("--eval-every", type=float, default=2e6, help="steps between keep-the-best evaluations")
    p.add_argument("--eval-episodes", type=int, default=48)
    p.add_argument("--eval-limit-s", type=float, default=300.0, help="time limit of an evaluation episode")
    p.add_argument("--preview-every", type=float, default=1e6,
                   help="steps between short sim previews of the current policy on the dashboard (0: none)")
    p.add_argument("--max-stage", type=int, default=9,
                   help="last curriculum stage; past 5 almost nothing is catchable in time")
    args = p.parse_args(argv)

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
    from stable_baselines3.common.evaluation import evaluate_policy
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

    torch.set_num_threads(1)  # the sim is the bottleneck; keep torch off its cores
    out = ROOT / "policies" / "keepup" / args.run
    out.mkdir(parents=True, exist_ok=True)

    venv = SubprocVecEnv([make_env(i, args.seed, args.randomize, args.episode_s, args.plant) for i in range(args.envs)])
    venv = VecMonitor(venv, info_keywords=("bounces",))
    # Observations span joint angles in rad and ball velocities in m/s, so
    # they are normalised. Rewards are not: a bounce is worth 1 and that unit
    # is what makes the logged return readable.
    if args.resume:
        venv = VecNormalize.load(str(out / "ckpt" / f"keepup_vecnormalize_{args.resume}_steps.pkl"), venv)
        venv.training = True
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=10.0)

    class Bounces(BaseCallback):
        """Log what the task is actually about - bounces per episode, and why
        episodes end - rather than only the shaped return."""

        def __init__(self):
            super().__init__()
            self.causes = {}

        def _on_step(self) -> bool:
            for info in self.locals["infos"]:
                if "episode" in info:
                    self.logger.record_mean("keepup/bounces", info["bounces"])
                    if "home_dist" in info:
                        self.logger.record_mean("keepup/home_dist_cm", 100 * info["home_dist"])
                        self.logger.record_mean("keepup/start_dist_cm", 100 * info["start_dist"])
                    if "apex_mean" in info:
                        self.logger.record_mean("keepup/apex_cm", 100 * info["apex_mean"])
                    cause = info.get("cause", "?")
                    self.causes[cause] = self.causes.get(cause, 0) + 1
            return True

        def _on_rollout_end(self) -> None:
            n = max(1, sum(self.causes.values()))
            for k, v in self.causes.items():
                self.logger.record(f"keepup/end_{k.replace(' ', '_')}", v / n)
            self.causes = {}

    class Curriculum(BaseCallback):
        """Widen where the ball drops from only once the policy has earned it.

        Stage 0 drops every ball at one spot, the centre. Each stage after
        adds a ring 6 cm wider, until the drops cover the whole footprint
        (0.54 m from the centre at its far corners, so 9 stages).

        A stage is judged on its NEWEST RING only: it is passed when the last
        `window` episodes whose drop came from that ring average `bar`
        bounces. The first version judged the mean over all episodes, and as
        only ~15% of drops came from the new ring, the easy distances carried
        the average - it passed stages 5 and 6 in 50k steps each without
        having learned them. The env also sends half the off-centre drops to
        the newest ring, so it is practised, not diluted.

        Gated on skill rather than on a clock: a timed
        schedule widens on time whether or not the policy can bounce yet, and
        a ball at the far edge of the horseshoe is almost never caught by a
        policy that cannot, so it teaches nothing.

        Writes the stage to curriculum.json in the run directory, so the live
        viewer can play the same drops training is on.
        """

        stages, ring, radius = 9, 0.06, 0.60
        bar, window = 15.0, 200  # stage 0: all episodes, all at the centre
        ring_bar, ring_window = 12.0, 100  # later stages: newest-ring episodes only

        def __init__(self, start_stage: int = 0, max_stage: int = 9):
            super().__init__()
            from collections import deque

            self.stages = max_stage
            self.stage, self.history = start_stage, []
            self.recent = deque(maxlen=self.window)

        def _on_training_start(self) -> None:
            self._apply()

        def _on_step(self) -> bool:
            inner = (self.stage - 1) * self.ring
            for info in self.locals["infos"]:
                if "episode" in info and (self.stage == 0 or info.get("spawn_dist", 0.0) > inner):
                    self.recent.append(info["bounces"])
            return True

        def _on_rollout_end(self) -> None:
            mean = float(np.mean(self.recent)) if self.recent else 0.0
            self.logger.record("keepup/stage", self.stage)
            self.logger.record("keepup/stage_mean_bounces", mean)
            need, bar = (self.window, self.bar) if self.stage == 0 else (self.ring_window, self.ring_bar)
            if self.stage < self.stages and len(self.recent) >= need and mean >= bar:
                self.stage += 1
                from collections import deque

                self.recent = deque(maxlen=self.ring_window)  # judged on its own ring
                self._apply()

        def _apply(self) -> None:
            scale = self.stage * self.ring / self.radius
            prev = max(0, self.stage - 1) * self.ring / self.radius
            self.training_env.set_attr("spawn_scale", scale)
            self.training_env.set_attr("spawn_scale_prev", prev)
            if self.stage > 0 and self.recent.maxlen != self.ring_window:
                from collections import deque  # a resumed run starting past stage 0

                self.recent = deque(maxlen=self.ring_window)
            self.history.append({"stage": self.stage, "spawn_scale": scale, "timesteps": self.num_timesteps})
            print(f"curriculum: stage {self.stage}/{self.stages} at {self.num_timesteps:,} steps", flush=True)
            (out / "curriculum.json").write_text(json.dumps(
                {"stage": self.stage, "stages": self.stages, "spawn_scale": scale,
                 "spawn_scale_prev": prev, "bar_bounces": self.bar if self.stage == 0 else self.ring_bar,
                 "history": self.history}, indent=2))

    class KeepBest(BaseCallback):
        """Score the policy every `--eval-every` steps and keep the best one.

        v7 showed why: with a fixed learning rate it plateaued and wobbled -
        checkpoints between 64 and 136 s median survival - and the final one
        landed on a dip. The last policy a run writes is not its best.

        Every evaluation plays the same `--eval-episodes` drops (fixed seeds),
        deterministically, on the full task with `--eval-limit-s` episodes, in
        its own environments so training's curriculum and statistics are not
        disturbed. The score is mean survival time. The best policy so far is
        saved as best.zip with its observation statistics, and every result is
        logged to best.json.
        """

        def __init__(self):
            super().__init__()
            self.last, self.best, self.history = -np.inf, -np.inf, []

        def _on_training_start(self) -> None:
            env = SubprocVecEnv([make_env(1000 + i, 0, args.randomize, args.eval_limit_s, args.plant)
                                 for i in range(args.envs)])
            self.eval_env = VecNormalize(env, training=False, norm_obs=True, norm_reward=False, clip_obs=10.0)

        def _on_step(self) -> bool:
            if self.num_timesteps - self.last >= args.eval_every:
                self.last = self.num_timesteps
                self._evaluate()
            return True

        def _on_training_end(self) -> None:
            self._evaluate()
            self.eval_env.close()

        def _evaluate(self) -> None:
            import copy

            self.eval_env.obs_rms = copy.deepcopy(venv.obs_rms)  # see what training sees
            self.eval_env.seed(12345)  # the same drops every time
            _, lengths = evaluate_policy(self.model, self.eval_env, n_eval_episodes=args.eval_episodes,
                                         deterministic=True, return_episode_rewards=True)
            secs = np.array(lengths) / 30.0  # ~30 decisions a second
            full = float(np.mean(secs >= 0.98 * args.eval_limit_s))
            rec = {"timesteps": int(self.num_timesteps), "mean_s": round(float(secs.mean()), 1),
                   "median_s": round(float(np.median(secs)), 1), "full": round(full, 3)}
            self.logger.record("keepup/eval_mean_s", rec["mean_s"])
            self.logger.record("keepup/eval_median_s", rec["median_s"])
            if rec["mean_s"] > self.best:
                self.best, rec["best"] = rec["mean_s"], True
                self.model.save(out / "best")
                venv.save(str(out / "best_vecnormalize.pkl"))
            self.history.append(rec)
            print(f"eval at {self.num_timesteps:,}: mean {rec['mean_s']} s, median {rec['median_s']} s, "
                  f"full {100 * full:.0f}%" + ("  <- best" if rec.get("best") else ""), flush=True)
            (out / "best.json").write_text(json.dumps({"best_mean_s": self.best, "history": self.history},
                                                      indent=2))

    class Dashboard(BaseCallback):
        """Report the run to the lab dashboard (lab/dashboard.py, Live page).

        After every update: the losses PPO just trained on, the episode
        return, length and bounces, the curriculum stage and the keep-the-best
        evaluations, as numbers and as curves. Every `--preview-every` steps
        it also plays the current policy for a few seconds in its own
        environment and streams that, so the card shows what the policy is
        actually doing now. The losses are read at the start of a rollout:
        SB3 records them during train() and only writes them at the next
        log dump, so that is the one moment they are all there.
        """

        def __init__(self):
            super().__init__()
            self.live, self.t0, self.n0, self.last_preview = None, 0.0, 0, -np.inf

        def _on_training_start(self) -> None:
            from lab.live import Live
            what = (f"PPO on the keep-up task, run {args.run}: {args.steps / 1e6:g}M steps on {args.envs} envs"
                    + (f", resumed from {args.resume / 1e6:g}M" if args.resume else "")
                    + (", randomised world" if args.randomize else "")
                    + (f", {args.episode_s:g} s episodes" if args.episode_s else "") + f", gamma {args.gamma}."
                    " Curves: PPO losses, episode return and length, bounces per episode, and the"
                    " keep-the-best evaluation (mean seconds kept up). The view is a short preview of"
                    " the current policy, refreshed every " + f"{args.preview_every / 1e6:g}M steps.")
            self.live = Live(f"train_{args.run}", f"Training keep-up {args.run}", what, kind="training")
            self.t0, self.n0 = time.time(), self.num_timesteps

        def _on_rollout_start(self) -> None:
            if self.live is None or self.n_calls == 0:
                return
            x = self.num_timesteps / 1e6
            vals = self.model.logger.name_to_value
            for key, name in (("train/loss", "loss"), ("train/value_loss", "value loss")):
                if key in vals:
                    self.live.point(name, x, vals[key])
            eps = list(self.model.ep_info_buffer)
            fields = {}
            if eps:
                fields["ep_return"] = round(float(np.mean([e["r"] for e in eps])), 2)
                fields["ep_seconds"] = round(float(np.mean([e["l"] for e in eps])) / 30.0, 1)
                self.live.point("episode return", x, fields["ep_return"])
                self.live.point("episode seconds", x, fields["ep_seconds"])
                if "bounces" in eps[0]:
                    fields["bounces"] = round(float(np.mean([e["bounces"] for e in eps])), 1)
                    self.live.point("bounces", x, fields["bounces"])
            done = self.num_timesteps - self.n0
            rate = done / max(1e-6, time.time() - self.t0)
            target = (args.resume or 0) + args.steps
            fields.update(steps=f"{self.num_timesteps / 1e6:.2f}M of {target / 1e6:g}M",
                          steps_per_s=round(rate), eta_min=round((target - self.num_timesteps) / max(rate, 1) / 60, 1))
            for key in ("train/loss", "train/value_loss", "train/approx_kl", "train/learning_rate"):
                if key in vals:
                    fields[key.split("/")[1]] = float(f"{vals[key]:.4g}")
            if keep_best.history:
                h = keep_best.history[-1]
                fields["eval_mean_s"], fields["best_mean_s"] = h["mean_s"], keep_best.best
                if not self.live._curves.get("eval mean s") or self.live._curves["eval mean s"][-1][0] != h["timesteps"] / 1e6:
                    self.live.point("eval mean s", h["timesteps"] / 1e6, h["mean_s"])
            if curriculum is not None:
                fields["curriculum_stage"] = f"{curriculum.stage}/{curriculum.stages}"
            self.live.status(**fields)
            if args.preview_every and self.num_timesteps - self.last_preview >= args.preview_every:
                self.last_preview = self.num_timesteps
                self._preview()

        def _preview(self, seconds: float = 8.0) -> None:
            """A few seconds of the current policy, streamed to the card."""
            import cv2
            from sim.keepup import KeepUpEnv
            env = env_class(args.plant)(config(args.randomize, args.episode_s, args.plant), render_size=(640, 480))
            obs, _ = env.reset(seed=int(self.num_timesteps) % 100_000)
            for _ in range(int(seconds * 30)):
                a, _ = self.model.predict(venv.normalize_obs(obs), deterministic=True)
                obs, _, term, trunc, info = env.step(a)
                if self.live.due():
                    img = cv2.cvtColor(env.render(), cv2.COLOR_RGB2BGR)
                    cv2.putText(img, f"{args.run} @ {self.num_timesteps / 1e6:.2f}M steps   bounces {info['bounces']}",
                                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
                    self.live.frame(img)
                if term or trunc:  # dropped: drop another, so the preview runs its full length
                    obs, _ = env.reset(seed=int(self.num_timesteps + _) % 100_000)
            env.close()

        def _on_step(self) -> bool:
            return True

        def _on_training_end(self) -> None:
            if self.live is not None:
                self.live.done(best_mean_s=keep_best.best if keep_best.history else None,
                               steps=f"{self.num_timesteps / 1e6:.2f}M")

    def lr_schedule(start: int):
        """Linear from --lr to --lr-end over THIS run's steps.

        SB3 hands a schedule its progress over the whole step count, so a run
        resumed at 40M steps of 60M would start the taper a third of the way
        down. `p0` is that starting progress; this rescales from it.
        """
        p0 = args.steps / (start + args.steps)
        return lambda p: args.lr_end + (args.lr - args.lr_end) * float(np.clip(p / p0, 0.0, 1.0))

    model = PPO(
        "MlpPolicy",
        venv,
        n_steps=1024,
        batch_size=2048,
        n_epochs=10,
        learning_rate=lr_schedule(0),
        gamma=args.gamma,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        # Start near "hold level", which already earns ~4 bounces, rather than
        # thrashing at unit std and spending the first million steps
        # rediscovering stillness.
        policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64]), log_std_init=-1.0),
        seed=args.seed,
        verbose=1,
        tensorboard_log=None,
    )

    ckpt = CheckpointCallback(save_freq=max(1, 500_000 // args.envs), save_path=str(out / "ckpt"),
                              name_prefix="keepup", save_vecnormalize=True)
    if args.resume:
        model = PPO.load(out / "ckpt" / f"keepup_{args.resume}_steps", env=venv, device="cpu")
        model.gamma = model.rollout_buffer.gamma = args.gamma  # a resume may lengthen the horizon
        model.learning_rate = lr_schedule(model.num_timesteps)
        model._setup_lr_schedule()
        print(f"resumed {args.run} from {args.resume:,} steps", flush=True)
        if args.reset_std:
            # A policy trained long enough explores with almost no noise; a new
            # task it must discover (a ball hanging still, to be hit first)
            # needs some back.
            import math
            with torch.no_grad():
                model.policy.log_std.fill_(math.log(args.reset_std))
            print(f"exploration noise reset to {args.reset_std}", flush=True)
    # Losses and rewards to progress.csv as well as the terminal, for the
    # dashboard's Training page. A resumed run keeps the earlier file under
    # its own name; the dashboard joins them.
    from stable_baselines3.common.logger import configure
    if (out / "progress.csv").exists():
        (out / "progress.csv").rename(out / f"progress_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    model.set_logger(configure(str(out), ["stdout", "csv"]))

    keep_best = KeepBest()
    curriculum = Curriculum(args.start_stage, args.max_stage) if args.randomize else None
    dashboard = Dashboard()
    callbacks = [Bounces(), ckpt, keep_best] + ([curriculum] if curriculum else []) + [dashboard]
    try:
        model.learn(total_timesteps=int(args.steps), callback=callbacks, progress_bar=False,
                    reset_num_timesteps=not args.resume)
    except BaseException as e:
        if dashboard.live is not None:
            dashboard.live.failed(repr(e))
        raise

    model.save(out / "policy")
    venv.save(str(out / "vecnormalize.pkl"))
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    print(f"saved {out / 'policy.zip'}")
    venv.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
