"""Ethan's trained networks (github.com/cyeb/robo-ping-pong) in our stack.

His repo is a separate clone, next to this one by default (ETHAN_REPO overrides
it); this module puts its `src/` on the path, so `robo_ping_pong` imports from
our .venv (torch, gymnasium and mujoco are all there).

His networks were trained with his paddle: a 120 mm, 31 g disc, its face centre
68 mm down the wrist and 15 mm off the roll axis. Ours is the 150 mm, 70 g
tagged paddle, 81 mm down and 12.5 mm off. `use_paddle` swaps ours into his
simulation, placed the way his is (face along +x of the wrist-roll link), so
his IK solves the home pose for it and his evals score his network on it.

The frames, ours to his. Ours (sim/paddle.py): x down the roll axis, the
hitting face z = 0 facing -z, the roll axis at z = axis_offset. His
(assets/paddle.xml): z the roll axis with the blade toward -z, the face
toward +x. So x_his = axis_offset - z_ours, y_his = -y_ours, z_his = -x_ours.
"""

from __future__ import annotations

import copy
import os
import sys
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ETHAN = Path(os.environ.get("ETHAN_REPO", ROOT.parent / "robo-ping-pong-ethan")).resolve()

if not (ETHAN / "src" / "robo_ping_pong").is_dir():
    raise ImportError(f"Ethan's repo isn't at {ETHAN}: clone github.com/cyeb/robo-ping-pong there "
                      "or set ETHAN_REPO")
if str(ETHAN / "src") not in sys.path:
    sys.path.insert(0, str(ETHAN / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Ours to his, as a rotation (columns: our x, y, z in his frame).
OURS_TO_HIS = np.array([[0.0, 0.0, -1.0], [0.0, -1.0, 0.0], [-1.0, 0.0, 0.0]])


def policy_path(name: str) -> Path:
    """A bundled network by kind ('griffin', 'gru', ...) or a path to a policy.pt."""
    p = Path(name)
    if p.suffix == ".pt" and p.exists():
        return p.resolve()
    bundled = ETHAN / "src" / "robo_ping_pong" / "assets" / "policies" / name / "policy.pt"
    if not bundled.exists():
        kinds = sorted(d.name for d in bundled.parents[1].iterdir() if d.is_dir())
        raise SystemExit(f"no bundled network {name!r}; bundled: {', '.join(kinds)}")
    return bundled


def paddle_xml(cfg) -> str:
    """Our paddle `cfg` (sim.paddle.PaddleConfig) as his paddle.xml body, in
    his link frame. His visual mesh stays (it only draws); the face geom, its
    site, and the mass and inertia are ours."""
    ax, t = cfg.axis_offset, cfg.blade_thickness
    r, cx = cfg.blade_diameter / 2, cfg.blade_centre_x
    face_x = ax - cfg.face_pos[2]  # the hitting surface's distance from the roll axis
    com = OURS_TO_HIS @ np.asarray(cfg.plastic_com, float) + [ax, 0.0, 0.0]
    ixx, iyy, izz, ixy, ixz, iyz = cfg.plastic_inertia
    inertia = OURS_TO_HIS @ np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]]) @ OURS_TO_HIS.T
    full = " ".join(f"{v:.6e}" for v in (inertia[0, 0], inertia[1, 1], inertia[2, 2],
                                         inertia[0, 1], inertia[0, 2], inertia[1, 2]))
    return f"""<body name="paddle_mount">
  <inertial pos="{com[0]:.6f} {com[1]:.6f} {com[2]:.6f}" mass="{cfg.plastic_mass:.6f}" fullinertia="{full}"/>
  <geom name="paddle_mount_visual" type="mesh" mesh="paddle_mount" contype="0" conaffinity="0"
        group="2" rgba="0.04 0.72 0.65 1"/>
  <geom name="paddle_neck" type="box" pos="0.00075 0 -0.0035" size="0.01425 0.007 0.0045" mass="0"
        group="3" condim="3"/>
  <geom name="paddle_face" type="cylinder" pos="{face_x - t / 2:.6f} 0 {-cx:.6f}"
        quat="0.707106781 0 0.707106781 0" size="{r:.6f} {t / 2:.6f}" mass="0"
        rgba="0.05 0.05 0.05 1" condim="3"/>
  <site name="paddle_center" pos="{face_x:.6f} 0 {-cx:.6f}" quat="0.707106781 0 0.707106781 0"
        size="0.003" rgba="1 1 1 1"/>
</body>"""


_original_scene_xml = None


def use_paddle(cfg=None) -> None:
    """From now on his simulation builds its arm with our paddle `cfg`
    (default: the tagged paddle on the real arm); None restores his own."""
    global _original_scene_xml
    from robo_ping_pong import physics

    if _original_scene_xml is None:
        _original_scene_xml = physics.scene_xml
    if cfg is False:
        physics.scene_xml = _original_scene_xml
        return
    if cfg is None:
        from sim.paddle import tagged_paddle

        cfg = tagged_paddle()
    parts = list(ET.fromstring(paddle_xml(cfg)))

    def scene_xml(p=physics.DEFAULT_PHYSICS):
        # His scene_xml renames the wrist-roll link "paddle_mount" and puts his
        # paddle.xml's children in it beside the joint: replace those children.
        root = ET.fromstring(_original_scene_xml(p))
        link = root.find(".//body[@name='paddle_mount']")
        if link is None or link.find("geom[@name='paddle_face']") is None:
            raise RuntimeError("his scene's paddle wasn't found: has physics.scene_xml changed?")
        for child in list(link):
            if child.tag != "joint":
                link.remove(child)
        link.extend(copy.deepcopy(parts))
        return ET.tostring(root, encoding="unicode")

    physics.scene_xml = scene_xml


def physics_with(restitution=None, friction=None):
    """His default physics with the ball-paddle bounciness and friction ours models."""
    from robo_ping_pong.physics import DEFAULT_PHYSICS, restitution_damping

    p = DEFAULT_PHYSICS
    if restitution is not None:
        p = replace(p, damping=restitution_damping(restitution, p.stiffness))
    if friction is not None:
        p = replace(p, friction=friction)
    return p
