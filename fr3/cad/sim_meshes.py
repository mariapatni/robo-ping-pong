"""Looks for the sim: the printed holder and a generic racket.  python -m fr3.cad.sim_meshes

Writes fr3/sim/models/meshes/tool_*.stl in millimetres, in the tool0 frame (the lid in its own frame).
Looks only: collisions and masses are the boxes and the disc in fr3/sim/spec.py TOOL_PARTS.
"""
from __future__ import annotations

from . import racket_holder as R

MESHES = R.ROOT / "fr3" / "sim" / "models" / "meshes"


def blade(z0: float, wood=6.0, rubber=4.0):
    """(wood, two rubbers) of a 150 x 157 mm head starting at z0."""
    from build123d import Bezier, Face, Line, Plane, Pos, Wire, extrude
    from build123d import Vector as V
    def half(s):
        return [Line(V(s * 14, -8), V(s * 14, 2)), Bezier(V(s * 14, 2), V(s * 18, 12), V(s * 45, 12), V(s * 62, 38)),
                Bezier(V(s * 62, 38), V(s * 86, 76), V(s * 77, 157), V(0, 157))]
    edges = half(-1) + half(1) + [Line(V(-14, -8), V(14, -8))]
    pl = Plane((0, 0, z0), x_dir=(1, 0, 0), z_dir=(0, -1, 0))
    face = Face(Wire(edges))
    rub = Face(Wire([Line(V(-44, 22), V(44, 22)), Bezier(V(-44, 22), V(-52, 26), V(-58, 32), V(-62, 38)),
                     Bezier(V(44, 22), V(52, 26), V(58, 32), V(62, 38)), half(-1)[2], half(1)[2]]))
    solid = lambda f, y0, y1: Pos(0, (y0 + y1) / 2, 0) * extrude(pl * f, amount=(y1 - y0) / 2, both=True)
    w = wood / 2
    return solid(face, -w, w), solid(rub, -w - rubber, -w), solid(rub, w, w + rubber)


def main():
    from build123d import export_stl
    h = R.HANDLES["flared, Stiga Master shape"]
    wood, front, back = blade(R.Z_BUTT + h[6])
    # The sim draws the marker itself, up to 0.6 mm deeper than the plate's face: leave 1 mm of the looks off.
    body = R.build_body() - R._box(-60, 60, R.Y_FRONT - 1, R.Y_FRONT + 1, -1, 100)
    lid = R.build_lid() - R._box(-60, 60, R.CAP_TOP - 2, R.CAP_TOP + 1, -60, 60)
    for n, s in (("body", body), ("lid", lid), ("handle", R.build_handle(h, n=20)),
                 ("wood", wood), ("front", front), ("back", back)):
        export_stl(s, str(MESHES / f"tool_{n}.stl"), tolerance=.25, angular_tolerance=.5)
        print(n, s.bounding_box())


if __name__ == "__main__":
    main()
