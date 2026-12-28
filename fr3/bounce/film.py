"""Draw a bounce run: the FR3 and its racket from the MuJoCo scene, the true ball, and what the controller believes.

    green disc     where the controller predicts the ball will come down (its next hit)
    white ghost    where the Kalman filter thinks the ball is now
    orange ball    where it really is

Used by the training's live view, the clips, and the dashboard's loop (fr3/bounce/loop.py).

    .venv/bin/python -m fr3.bounce.film --id fr3-bounce-1 --seconds 30 --out out/fr3/bounce/clips/x.mp4
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import cv2
import mujoco
import numpy as np


from . import core
from .sim import arm_model

SIZE = (960, 600)
GREEN, WHITE = (0.20, 0.85, 0.40, 1.0), (1.0, 1.0, 1.0, 0.35)
PHASE_TEXT = {core.SETTLE: "going home", core.CENTER: "rolling the ball to the middle", core.LAUNCH: "tossing",
              core.RALLY: "rally", core.DONE: "done"}


class Painter:
    """safe=True draws the arm from its plain collision shapes (group 3) instead of FAIRINO's meshes (group 2), which
    have no licence and stay out of anything shared (artifacts, the public repo). The dashboard, on this Mac, uses the meshes."""

    def __init__(self, size=SIZE, view="side", safe=False):
        self.m = arm_model(-90.0)
        self.safe = safe
        if safe:
            for g in range(self.m.ngeom):
                if self.m.geom_group[g] == 3:
                    self.m.geom_rgba[g] = (0.86, 0.85, 0.82, 1.0)
        self.m.vis.global_.offwidth, self.m.vis.global_.offheight = max(size[0], 640), max(size[1], 480)
        self.d = mujoco.MjData(self.m)
        self.size = size
        j = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, "ball")
        self.bq = self.m.jnt_qposadr[j]
        self.ren = mujoco.Renderer(self.m, size[1], size[0])
        self.cam = mujoco.MjvCamera()
        self.opt = mujoco.MjvOption()
        if safe:
            self.opt.geomgroup[1], self.opt.geomgroup[2], self.opt.geomgroup[3] = 0, 0, 1  # no room, no meshes: plain shapes
        self.view(view)

    def view(self, which, centre=(0.62, -0.10, 0.50)):
        c = self.cam
        c.lookat[:] = centre
        if which == "side":
            c.distance, c.azimuth, c.elevation = 1.2, 120, -8
        elif which == "close":
            c.distance, c.azimuth, c.elevation = 0.9, 135, -20
        else:
            c.distance, c.azimuth, c.elevation = 1.8, 45, -18

    def close(self):
        self.ren.close()

    def _marker(self, kind, pos, size, rgba, mat=None):
        s = self.ren.scene
        if s.ngeom >= s.maxgeom:
            return
        g = s.geoms[s.ngeom]
        mujoco.mjv_initGeom(g, kind, np.asarray(size, float), np.asarray(pos, float), (np.eye(3) if mat is None else mat).ravel(),
                            np.asarray(rgba, np.float32))
        g.category = mujoco.mjtCatBit.mjCAT_DECOR
        g.emission, g.specular, g.shininess, g.reflectance = 0.4, 0.2, 0.3, 0.0
        g.transparent = 1 if rgba[3] < 1 else 0
        s.ngeom += 1

    def draw(self, q, ball, bot=None, t=0.0, label="", lines=()):
        d = self.d
        d.qpos[:6] = q
        d.qpos[self.bq:self.bq + 3], d.qpos[self.bq + 3:self.bq + 7] = ball, [1, 0, 0, 0]
        mujoco.mj_kinematics(self.m, d)
        self.ren.update_scene(d, camera=self.cam, scene_option=self.opt)
        if bot is not None:
            e = bot.est
            if e.mode == "fly":
                x = e.now(t)
                self._marker(mujoco.mjtGeom.mjGEOM_SPHERE, x[:3], [core.BALL_R * 1.05] * 3, WHITE)
            p = bot.plan
            if p is not None and p.pred is not None:
                spot = np.r_[p.pred[1][:2], p.c[2] + 0.003]
                self._marker(mujoco.mjtGeom.mjGEOM_ELLIPSOID, spot, [0.022, 0.022, 0.0025], GREEN)
        img = self.ren.render().copy()
        y = 30
        for text in ([label] if label else []) + list(lines):
            cv2.putText(img, text, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (27, 67, 50), 2, cv2.LINE_AA)
            y += 28
        return img


def status_lines(sim):
    b = sim.bot
    apex = [L.get("seen_apex") for L in b.log if L.get("seen_apex") is not None]
    return [f"{PHASE_TEXT.get(b.phase, b.phase)}   t = {sim.t:4.1f} s   hits: {b.n_bounce}",
            f"last height: {100 * apex[-1]:.0f} cm" if apex else ""]


# the tracking panel (top right): what each camera handed the controller, the last WINDOW seconds, newest on the right
WINDOW = 2.0
SHADE = {"seen": (60, 200, 90), "wrong blob": (220, 60, 50), "missed": (230, 160, 40), "behind paddle": (70, 70, 70),
         "out of view": (70, 70, 70), "lost": (0, 0, 0), "both lost": (0, 0, 0), "blind": (0, 0, 0)}
IN_FLIGHT = (200, 200, 200)  # taken, not yet arrived: this stretch is the camera's delay


def track_panel(img, sim):
    """Draw, for each camera, a strip of its frames (green: the ball; black: lost or occluded; grey: on its way, so the
    grey's width is the delay) with its share seen, its delay and its clock error, and the filter's newest frame's age."""
    frames = getattr(sim, "frames", [])
    if not frames or not hasattr(frames[0], "hist"):
        return img
    t = sim.t
    W, x0, y0, row = 300, img.shape[1] - 318, 14, 58
    cv2.rectangle(img, (x0 - 8, y0 - 6), (img.shape[1] - 6, y0 + row * len(frames) + 30), (250, 250, 248), -1)
    for k, f in enumerate(frames):
        y = y0 + k * row
        hist = [h for h in f.hist if h[0] >= t - WINDOW]
        now_seen = next((h[3] for h in reversed(hist) if h[1] <= t), "lost")
        for taken, arrives, _, why in hist:
            xa = x0 + int(W * (1 - (t - taken) / WINDOW))
            col = IN_FLIGHT if arrives > t else SHADE.get(why, (0, 0, 0))
            cv2.rectangle(img, (xa, y + 22), (xa + 2, y + 40), col, -1)
        got = [h for h in hist if h[1] <= t]
        share = 100.0 * sum(h[3] == "seen" for h in got) / max(len(got), 1)
        whole = 100.0 * f.count[1] / max(sum(f.count), 1)
        delay = 1e3 * np.mean([h[1] - h[0] for h in hist]) if hist else 0.0
        clock = 1e3 * np.mean([h[2] for h in hist]) if hist else 0.0
        badge = (60, 200, 90) if now_seen == "seen" else (0, 0, 0)
        cv2.rectangle(img, (x0, y + 2), (x0 + 14, y + 16), badge, -1)
        txt = f"Cam {'AB'[k] if k < 2 else k}  {'ball' if now_seen == 'seen' else now_seen}"
        cv2.putText(img, txt, (x0 + 20, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
        cv2.putText(img, f"seen {share:3.0f}% (2 s) {whole:3.0f}% (try)", (x0 + 140, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (20, 20, 20), 1, cv2.LINE_AA)
        cv2.putText(img, f"delay {delay:3.0f} ms  clock {clock:+.0f} ms", (x0 + 140, y + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (20, 20, 20), 1, cv2.LINE_AA)
    e = getattr(getattr(sim, "bot", None), "est", None)
    if e is not None:
        age = 1e3 * (t - e.last_seen) if e.last_seen > -1e8 else float("nan")
        y = y0 + row * len(frames)
        col = (20, 20, 20) if age < 80 else (200, 40, 30)
        cv2.putText(img, f"filter: newest ball {age:4.0f} ms old   frames refused {e.gated}", (x0, y + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
    return img


class Film:
    """Pipe frames to ffmpeg at a fixed rate."""

    def __init__(self, out: Path, fps=30, size=SIZE):
        out.parent.mkdir(parents=True, exist_ok=True)
        self.out, self.tmp, self.fps = out, out.with_suffix(".part.mp4"), fps
        self.ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
                                    "-r", str(fps), "-i", "-", "-pix_fmt", "yuv420p", "-crf", "24", "-movflags", "+faststart", str(self.tmp)],
                                   stdin=subprocess.PIPE)

    def add(self, img):
        self.ff.stdin.write(np.ascontiguousarray(img).tobytes())

    def close(self):
        self.ff.stdin.close()
        if self.ff.wait():
            raise RuntimeError("ffmpeg failed")
        self.tmp.replace(self.out)


def film_run(sim, brain, out: Path, seconds=30.0, fps=30, label="", slow=1.0, view="side", seed=None, tail=1.0, safe=True):
    """Play one try and film it at real speed (slow > 1 slows it down). Returns the sim afterwards."""
    painter = Painter(view=view, safe=safe)
    f = Film(out, fps)
    sim.world = sim.world.__class__(**{**sim.world.__dict__, "seconds": seconds})
    sim.reset(seed=seed, brain=None)
    shown, step = 0, 1.0 / (fps / slow)
    try:
        while not sim.done:
            sim.tick()
            if sim.bot.wants_decision:
                sim.bot.decide(brain(sim.bot.obs(sim.t)))
            while sim.t >= shown * step:
                f.add(painter.draw(sim.arm.q, sim.ball.p, sim.bot, sim.t, label, status_lines(sim)))
                shown += 1
        end = sim.cause
        for _ in range(int(tail * fps)):  # hold the last picture with why it ended
            f.add(painter.draw(sim.arm.q, sim.ball.p, sim.bot, sim.t, label, status_lines(sim) + [f"ended: {end}"]))
    finally:
        f.close()
        painter.close()
    return sim


def main(argv=None) -> int:
    from .evaluate import brain_for
    from .sim import Sim, World
    p = argparse.ArgumentParser()
    p.add_argument("--id", default="planner")
    p.add_argument("--seconds", type=float, default=30.0)
    p.add_argument("--seed", type=int, default=3_000_000)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--stereo", action="store_true")
    p.add_argument("--label", default="")
    p.add_argument("--slow", type=float, default=1.0)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    brain, Bouncer = brain_for(a.id)
    sim = Sim(World(scale=a.scale, stereo=a.stereo), bouncer=Bouncer)
    s = film_run(sim, brain, Path(a.out), a.seconds, label=a.label or a.id, slow=a.slow, seed=a.seed)
    print(a.out, s.cause, round(s.t, 1), "hits", s.bot.n_bounce)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
