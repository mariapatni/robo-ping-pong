"""Pictures of the model and a short clip of the goto benchmark.  python -m fr3.bench.render"""

from __future__ import annotations

import shutil
import subprocess

import mujoco
import numpy as np
from PIL import Image

from fr3.sim import spec as S

from .backend import SimBackend, SimParams
from .common import RENDERS, trapezoid
from .goto import HEADROOM, TARGETS

FPS, W, H = 30, 960, 540


def opt():
    o = mujoco.MjvOption()
    o.geomgroup[3] = 0
    o.sitegroup[4] = 0
    return o


def stills():
    RENDERS.mkdir(parents=True, exist_ok=True)
    b = SimBackend(scene=True)
    r = mujoco.Renderer(b.model, 900, 1440)
    # reach: upper arm and forearm in line, paddle forward
    reach = np.deg2rad([0.0, -160, 0, -20, 90, 0])
    for name, cam, q in (("home", "front", S.HOME), ("reach", "side", reach), ("top", "top", S.HOME), ("photo", "side", S.PHOTO_POSE)):
        b.connect()
        b.data.qpos[:6] = q
        mujoco.mj_forward(b.model, b.data)
        c = b.model.camera(cam).id
        keep = b.model.cam_pos[c].copy()
        if name == "reach":  # stand back so the paddle stays in frame
            b.model.cam_pos[c] += [0.18, -0.30, 0.04]
            mujoco.mj_forward(b.model, b.data)
        r.update_scene(b.data, cam, opt())
        b.model.cam_pos[c] = keep
        Image.fromarray(r.render()).save(RENDERS / f"{name}.png")
        print("wrote", RENDERS / f"{name}.png", "contacts", b.data.ncon)
    r.close()


def clip(acc=360.0):
    ff = shutil.which("ffmpeg")
    if not ff:
        print("ffmpeg not found, no clip")
        return
    b = SimBackend(SimParams(amax=HEADROOM * np.deg2rad(acc)), scene=True)
    b.connect()
    r = mujoco.Renderer(b.model, H, W)
    path = RENDERS / "goto.mp4"
    p = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r",
                          str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "24", "-preset", "slow", "-pix_fmt", "yuv420p",
                          "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
    frame, period = 0, S.SERVOJ_CMDT
    q = S.HOME

    def play(f, T):
        nonlocal frame
        t0, k = b.now(), 0
        while k * period < T:
            b.send_joint(f(k * period + period))
            b.wait_until(t0 + (k + 1) * period)
            k += 1
            while frame / FPS <= b.now():
                r.update_scene(b.data, "front", opt())
                p.stdin.write(r.render().tobytes())
                frame += 1

    for name, off in TARGETS:
        if "small" in name:
            continue
        for goal in (S.HOME + np.deg2rad(np.array(off, float)), S.HOME):
            T, f = trapezoid(q, goal, S.VMAX[0], np.deg2rad(acc))
            play(f, T + 0.25)
            q = goal
    p.stdin.close()
    p.wait()
    r.close()
    print(f"wrote {path} {path.stat().st_size / 1e6:.2f} MB, {frame / FPS:.1f} s")


if __name__ == "__main__":
    stills()
    clip()
