"""Play a keep-up policy in the sim, live on the dashboard, and save the video.

    .venv/bin/python -m lab.render_policy --run v5 --seed 10000 --episodes 2
    .venv/bin/python -m lab.render_policy --run v9 --plant dead --follow   # a run while it trains, until stopped

Every frame goes to the dashboard's Live page as it is rendered; the finished
video lands in out/dashboard/videos/<run>_seed<seed>.mp4, which the Policies
page lists under that version.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def main(argv=None) -> int:
    import cv2
    import imageio.v2 as imageio
    from eval_keepup import load_policy

    from lab.live import Live
    from sim.keepup import KeepUpConfig, KeepUpEnv

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", default="v5")
    p.add_argument("--seed", type=int, default=10_000)
    p.add_argument("--episodes", type=int, default=2)
    p.add_argument("--episode-s", type=float, default=60.0)
    p.add_argument("--plant", choices=("sim", "real", "dead", "string", "wild", "balance", "balance_hard", "balance_string"), default="sim",
                   help="the world to play in, as scripts/train_keepup.py --plant")
    p.add_argument("--follow", action="store_true",
                   help="keep playing drops, each with the run's newest checkpoint, until stopped (no video)")
    a = p.parse_args(argv)
    from train_keepup import config, env_class

    if a.follow:
        return follow(a, config, load_policy, Live, env_class(a.plant))
    live = Live(f"policy_{a.run}", f"Policy {a.run}, drop seed {a.seed}",
                f"Keep-up policy {a.run} in the randomised world, {a.episodes} drop(s) from seed {a.seed}, up to "
                f"{a.episode_s:.0f} s each. Each drop: the ball falls from somewhere over the paddle; the policy has "
                "to catch it and keep it bouncing over the centre spot.", kind="policy")
    try:
        env = env_class(a.plant)(config(True, a.episode_s, a.plant), render_size=(800, 600))
        act, label = load_policy(a.run, None)
        frames, results = [], []
        for ep in range(a.episodes):
            obs, _ = env.reset(seed=a.seed + ep)
            done = False
            while not done:
                obs, _, term, trunc, info = env.step(act(obs))
                done = term or trunc
                f = env.render()
                frames.append(f)
                live.frame(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
                live.status(drop=f"{ep + 1}/{a.episodes}", seconds=round(env.t * env.dt, 1), bounces=info["bounces"])
            results.append((env.t * env.dt, info["bounces"], info["cause"]))
            live.log(f"drop {ep + 1}: {env.t * env.dt:.1f} s, {info['bounces']} bounces, ended: {info['cause']}")
            frames.extend([frames[-1]] * 15)
        out = ROOT / "out" / "dashboard" / "videos" / f"{a.run}_seed{a.seed}.mp4"
        out.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(out, frames, fps=env.metadata["render_fps"], macro_block_size=1)
        live.done(video=str(out.relative_to(ROOT)), mean_seconds=float(np.mean([r[0] for r in results])))
    except Exception as e:
        live.failed(repr(e))
        raise
    return 0


def follow(a, config, load_policy, Live, KeepUpEnv) -> int:
    """A run as it trains: drop after drop, each played by its newest
    checkpoint, streamed continuously - the training card itself only shows
    an 8 s preview every 1M steps."""
    import re
    import time

    import cv2
    ck = ROOT / "policies" / "keepup" / a.run / "ckpt"
    live = Live(f"watch_{a.run}", f"Watching {a.run} train ({a.plant} world)",
                f"Keep-up {a.run} playing drop after drop in the {a.plant} world, each with the newest checkpoint "
                "it has saved, so the sim view stays live while it trains.", kind="policy", max_fps=30)
    env = KeepUpEnv(config(True, a.episode_s, a.plant), render_size=(800, 600))
    ep = 0
    try:
        while True:
            steps = max((int(m.group(1)) for f in ck.glob("keepup_*_steps.zip")
                         if (m := re.search(r"keepup_(\d+)_steps", f.name))), default=None)
            if steps is None:  # nothing saved yet: wait for the first checkpoint
                live.status(waiting="for the run's first checkpoint")
                time.sleep(20)
                continue
            act, label = load_policy(a.run, str(steps))
            obs, _ = env.reset(seed=a.seed + ep)
            done = False
            while not done:
                t0 = time.perf_counter()
                obs, _, term, trunc, info = env.step(act(obs))
                done = term or trunc
                img = cv2.cvtColor(env.render(), cv2.COLOR_RGB2BGR)
                cv2.putText(img, f"{label}   drop {ep + 1}   {env.t * env.dt:.1f} s   bounces {info['bounces']}",
                            (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
                live.frame(img)
                time.sleep(max(0.0, env.dt - (time.perf_counter() - t0)))  # real time
            live.log(f"drop {ep + 1} ({label}): {env.t * env.dt:.1f} s, {info['bounces']} bounces, "
                     f"ended: {info['cause']}")
            live.point("seconds kept up, per drop", ep + 1, env.t * env.dt)
            live.status(drop=ep + 1, checkpoint=label)
            ep += 1
    except KeyboardInterrupt:
        live.done(drops=ep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
