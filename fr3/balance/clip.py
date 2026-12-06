"""Film a trained balance policy in the sim, with pushes, for its page.

    .venv/bin/python -m fr3.balance.clip fr3-balance-100ms
"""

from __future__ import annotations

import argparse
import subprocess

import mujoco

from fr3.dash import paths

from dataclasses import replace

from .env import BalanceEnv, fixed, setup
from .evaluate import load_net

FPS, SIZE = 30, (960, 600)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Film a balance policy in the sim.")
    p.add_argument("id")
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=3_000_000, help="an unseen world; not picked for looks")
    a = p.parse_args(argv)
    net, beat = load_net(a.id)
    world, hist, tell = setup(a.id)
    late = tell  # Balance 2 is filmed with the arm 280 ms late and gentle pushes, the case it was made for
    world = replace(world, push_every=3.0, arm_delay=(.28, .28), push_low=None, push_v=0.03) if late else fixed(push_every=3.0)
    if a.id.startswith("fr3-balance3-"):  # its own world: the measured arm, the turned racket, one camera; gentle pushes
        world = replace(setup(a.id)[0], push_every=3.0, push_low=None, push_v=0.03)
    env = BalanceEnv(beat, world, seconds=a.seconds + 1, hist=hist, tell=tell)
    env.m.vis.global_.offwidth, env.m.vis.global_.offheight = SIZE
    o, _ = env.reset(seed=a.seed)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = env.d.site_xpos[env.s_face] + [-0.10, 0, -0.02]
    cam.distance, cam.azimuth, cam.elevation = 0.85, 130, -28
    out = paths.POLICIES / a.id / "clip.mp4"
    tmp = out.with_suffix(".part.mp4")
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", str(FPS),
                           "-i", "-", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", str(tmp)], stdin=subprocess.PIPE)
    with mujoco.Renderer(env.m, SIZE[1], SIZE[0]) as ren:
        shown = 0

        def frame():  # called between ticks: a 200 ms beat still films smoothly
            nonlocal shown
            while env.t * FPS >= shown:
                ren.update_scene(env.d, camera=cam)
                ff.stdin.write(ren.render().tobytes())
                shown += 1
        env.on_tick = frame
        done = False
        while not done and env.t < a.seconds:
            o, _, te, tr, i = env.step(net(o))
            done = te or tr
    ff.stdin.close()
    if ff.wait():
        raise SystemExit("ffmpeg failed")
    tmp.replace(out)
    card = paths.read_json(paths.POLICIES / a.id / "card.json")
    why = "" if not done or i["cause"] == "kept" else f", {i['cause']} at {i['t']:.0f} s"
    paths.write_json(paths.POLICIES / a.id / "card.json", {**card, "clip_note": f"Sim, real speed, {'arm 280 ms late, gently ' if late else 'measured arm, turned racket, gently ' if a.id.startswith('fr3-balance3-') else ''}pushed every few seconds{why}"})
    print(out, i)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
