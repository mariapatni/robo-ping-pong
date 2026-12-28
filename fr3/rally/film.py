"""Film one strict-exam try: you (a green paddle on the couch side), the line, the arm, the ball.

    .venv/bin/python -m fr3.rally.film --x out/fr3/rally/tune-b.npy --seed 500000 --out out/fr3/rally/rally.mp4

safe=True: plain shapes, no FAIRINO meshes and no room, so the clip may be shared.
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import cv2
import mujoco
import numpy as np

from fr3.bounce.film import Film, Painter

from . import core as C
from . import sim as R
from .exam import Chained


def film(x, seed, out, seconds=25.0, label="", person=R.Person(), fps=30):
    warnings.filterwarnings("ignore")
    s = R.Sim(*R.setup(), 1, seed, x, person=person, player=Chained)
    P = Painter(safe=True)
    P.cam.lookat[:] = (0.40, -0.45, 0.45)
    P.cam.distance, P.cam.azimuth, P.cam.elevation = 2.0, 172, -8
    F, shown = Film(Path(out), fps), 0
    ball, disc, box = mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_ELLIPSOID, mujoco.mjtGeom.mjGEOM_BOX
    draw_ball = P.ren.render

    def extra():
        for k, p in enumerate(trail):
            P._marker(ball, p, [0.006] * 3, (1.0, 0.5, 0.1, 0.15 + 0.5 * k / len(trail)))
        P._marker(disc, you, [C.BLADE_R, C.BLADE_R, 0.006], (0.11, 0.40, 0.25, 1.0))
        P._marker(box, [0.5, C.LINE_Y, 0.30], [0.45, 0.003, 0.003], (0.11, 0.26, 0.20, 1.0))
        return draw_ball()

    P.ren.render = extra
    you, trail = s.you.copy() - [0, 0, C.BALL_R], []
    try:
        while s.alive.any() and s.t < seconds and not getattr(s.bot, "refused", ""):
            s.tick()
            trail = (trail + [s.p[0].copy()])[-25:]
            if s.side[0] == 0 and s.v[0, 2] < 0:  # you move under the ball as it comes down (drawn only; the sim judges by distance)
                _, land, _ = C.down_to(s.p, s.v, np.array([s.you[2]]))
                d = land[0, :2] - s.you[:2]
                want = s.you[:2] + d * min(1.0, s.H.far / max(np.linalg.norm(d), 1e-9))
                you[:2] += 0.12 * (want - you[:2])
            if s.t >= shown / fps:
                F.add(P.draw(s.smooth[0], s.p[0], label=label, lines=[f"returns in a row: {s.hits[0]}   t = {s.t:.1f} s"]))
                shown += 1
        why = s.why[0] or "still going"
        img = P.draw(s.smooth[0], s.p[0], label=label, lines=[f"returns in a row: {s.hits[0]}", f"ended: {why}"])
        for _ in range(fps):
            F.add(img)
    finally:
        F.close()
        P.close()
    return int(s.hits[0]), why, img


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--x", default="")
    p.add_argument("--seed", type=int, default=500_000)
    p.add_argument("--seconds", type=float, default=25.0)
    p.add_argument("--out", required=True)
    p.add_argument("--label", default="Rally 1 (sim)")
    a = p.parse_args()
    h, why, img = film(np.load(a.x) if a.x else C.START, a.seed, a.out, a.seconds, a.label)
    cv2.imwrite(str(Path(a.out).with_suffix(".png")), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    print(a.out, h, "returns,", why)
