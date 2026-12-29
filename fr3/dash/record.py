"""Film a deployable policy in the sim, for its page.

    .venv/bin/python -m fr3.dash.record fr3-wave --seconds 12

Writes fr3/policies/<id>/clip.mp4 and labels it as sim in the card.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess

import mujoco
import numpy as np

from . import paths, runtime
from .cards import load_policy
from .robot import Arm, Limiter


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Film a deployable policy in the sim.")
    p.add_argument("id")
    p.add_argument("--camera", default="front")
    p.add_argument("--seconds", type=float, default=12.0)
    p.add_argument("--from-home", action="store_true", help="start at home instead of 25 deg away from it")
    a = p.parse_args(argv)
    card = load_policy(a.id)
    if card is None or not shutil.which("ffmpeg"):
        raise SystemExit("no such policy" if card is None else "ffmpeg is needed")
    card = {**card, "id": a.id}
    arm = Arm(paths.SCENE)
    arm.m.vis.global_.offwidth, arm.m.vis.global_.offheight = 960, 600
    policy, dep, d = runtime.load(card), card["deploy"], arm.fresh()
    if not a.from_home:
        q = arm.home + np.radians([25, 12, -15, 10, 20, 25])
        d.qpos[arm.qadr] = q
        arm.command(d, q)
        mujoco.mj_forward(arm.m, d)
    cam = arm.camera(a.camera)
    W = arm.base_T(d)
    cam_base = W[:3, :3].T @ (d.cam_xpos[arm.camera("front")] - W[:3, 3]) if dep.get("needs_calibration") else None
    lim, dt, fps = Limiter(arm, dep["max_joint_speed_deg_s"], arm.q(d)), 1 / dep["rate_hz"], 30
    obs = lambda t: runtime.observation(t, arm.q(d), arm.qd(d), arm.home, arm.home_tool, cam_base)
    if hasattr(policy, "reset"):
        policy.reset(obs(0))
    out = paths.POLICIES / a.id / "clip.mp4"
    tmp = out.with_suffix(".part.mp4")
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "960x600", "-r", str(fps),
                           "-i", "-", "-pix_fmt", "yuv420p", "-crf", "22", "-movflags", "+faststart", str(tmp)], stdin=subprocess.PIPE)
    with mujoco.Renderer(arm.m, 600, 960) as ren:
        t, shown = 0.0, 0
        while t < a.seconds:
            arm.advance(d, dt, lim.step(policy.act(obs(t)), dt))
            t += dt
            if t * fps >= shown:
                ren.update_scene(d, camera=cam)
                ff.stdin.write(ren.render().tobytes())
                shown += 1
    ff.stdin.close()
    if ff.wait():
        raise SystemExit("ffmpeg failed")
    tmp.replace(out)
    paths.write_json(paths.POLICIES / a.id / "card.json", {**card, "clip_note": "Sim"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
