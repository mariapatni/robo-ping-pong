"""The scene with the real racket, also before fr3/sim has it.

fr3/sim is being moved from the stand-in paddle (135 mm out) to the real racket in its holder. What the
ball feels was settled first, and is here; the holder's own boxes and its mass were not, so the mass is
drawn from MASS in training. Once the scene itself has the racket, load() changes nothing.
"""

from __future__ import annotations

import mujoco
import numpy as np

from fr3.dash import paths

REACH, RADIUS, HALF_THICK = 0.1815, 0.0785, 0.007  # m: flange to blade centre, blade, half its thickness
PLATE = ((0.0, -0.0255, 0.047), (0.046, 0.0025, 0.046))  # m: the marker plate beside the face, centre and half sizes
MASS = (0.33, 0.45)  # kg, racket and holder together


def load(scene=None) -> tuple:
    """(model, True if the racket had to be put in here)."""
    sp = mujoco.MjSpec.from_file(str(scene or paths.SCENE))
    site, blade = sp.site("paddle_face"), sp.geom("paddle_blade")
    if site.pos[2] > 0.15:
        return sp.compile(), False
    blade.size[:2] = [RADIUS, HALF_THICK]
    blade.pos = [0, 0, REACH]
    site.pos = [0, -HALF_THICK, REACH]
    neck = sp.geom("paddle_neck")
    a, b = 0.02, REACH - RADIUS + 0.01
    neck.size[2], neck.pos = (b - a) / 2, [0, 0, (a + b) / 2]
    sp.body("paddle").add_geom(name="marker_plate", type=mujoco.mjtGeom.mjGEOM_BOX, pos=PLATE[0], size=PLATE[1], mass=0.02, group=2,
                               rgba=[0.96, 0.95, 0.92, 1], contype=1, conaffinity=1)
    return sp.compile(), True


def set_mass(m, kg: float, ref: dict):
    """The tool's mass, its inertia scaled with it. `ref` keeps what the model started with."""
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "paddle")
    if not ref:
        ref.update(mass=float(m.body_mass[b]), inertia=np.array(m.body_inertia[b]))
    m.body_mass[b] = kg
    m.body_inertia[b] = ref["inertia"] * kg / ref["mass"]
