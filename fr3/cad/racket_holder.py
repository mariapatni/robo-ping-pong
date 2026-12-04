"""Holder for a REAL table tennis racket on the FAIRINO FR3 flange, with a printed STag on both sides.

    .venv/bin/python -m fr3.cad.racket_holder

    fr3/cad/out/holder_body.3mf        black body + white front marker (Bambu Studio)
    fr3/cad/out/holder_lid.3mf         black lid + white back marker
    fr3/cad/out/holder.step            both, for Fusion / FreeCAD
    fr3/cad/out/holder.json            markers, racket datum, mass, fit table

FRAME (mm) = the FR3 tool0 frame: z out of the flange, the flange's pin hole at +y. Hitting side = -y,
like fr3/sim. The racket lies along z, its faces square to y.

TWO PARTS, SIX BOLTS, ANY ORDER. Four M6 x 12 to the flange and two M6 x 35 for the lid; one 5 mm key.
The flange bolts sit in their pockets and the key reaches them past the handle, under and over the
blade, so the racket can be clamped on the bench or on the robot, and the whole thing comes off in one
piece. Nothing covers a screw.

HOW IT HOLDS. Real handles are curved, so only short zones touch.
  lands    four printed patches under one sheet of 2 mm rubber: two near the butt, two further out
  lid      one part with two short crowned V ridges over the lands. Its two screws sit midway between the
           ridges, so it tilts like a see-saw until both ridges press equally, whatever the curve between.
  stop     the butt pushes on a 2 mm web lying on the flange
Two optional wood screws go through the lid's tongue into the handle.
(Version 4 had two saddles on four screws and a cover on four more. Version 2's long flat cap rocked.)

PRINT. Both parts marker face down; the files are turned that way. Body: a small support under the ring.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent / "out"

# --- flange: spec (fr3/docs/specs.json; checked against the STEP) -----------------------------
BOLT_XY = 25.0 / np.sqrt(2)  # 4 x M6 on a 50 circle, 45 deg from the pin
SPIGOT_D, SPIGOT_H = 31.2, 5.0  # bore is 31.5 H7 x 6.2
# --- base -------------------------------------------------------------------------------------
# The butt goes BETWEEN the four bolts, into a window in the base, and stops on a 2 mm web lying on
# the flange. (The first design had the butt on top of the bolt heads, 18 mm out.)
BASE_X, BASE_Y1, BASE_T, WEB = 27.0, 26.5, 12.0, 2.0
HEAD_D, HEAD_Z = 11.2, 4.0  # M6 socket head + 11 mm washer, seated on 4 mm of plastic
M6_CLEAR = 6.6
M6_LEN, M6_WASHER = 12.0, 1.6  # reach into the flange = 12 - 1.6 - 4 = 6.4; the manual's limit is 8
WIN_X, WIN_Y1, WIN_R = 20.3, 15.4, 11.0  # window: half width, top, radius of its two top corners
# --- marker: flat front face of the body ------------------------------------------------------
Y_FRONT = -28.0
PLATE, PLATE_T, PLATE_Z0 = 92.0, 5.0, 1.0
WHITE, TAG, TAG_ID, TAG_HD = 88.0, 70.0, 8, 21
INLAY, RELIEF = 0.8, 0.08
# --- trough -----------------------------------------------------------------------------------
Z_END = 67.0
HALF_X, TROUGH = 27.0, 20.5  # body half width; half width of the trough
Y_FLOOR, PAD, Y_WALL = -14.4, 2.0, -2.0  # top of the lands, rubber sheet on them, top of the side walls
PAD_X, LAND_Z, LAND_LOW = (4.5, 12.0), 7.0, 1.5  # lands: |x| range, half length; how far the rest of the floor is lower
STOP_PAD = 1.0  # a bit of the same rubber under the butt
EAR_X, EAR_Z = 50.0, (27.0, 53.0)  # the two ears that take the lid's screws
KEY_D = 6.6  # room for a 5 mm hex key to every flange bolt, with the racket and lid in place
# --- lid: in its own frame y = 0 at the V's apex, z = 0 at the screws -------------------------------
V_DEG, V_FLAT, V_X = 35.0, 5.0, 14.3  # slope of each side; half width of the flat top; half width of the V block
CAP_BOT, CAP_TOP, LID_HALF = -12.2, 21.0, 26.5
ARCH_X, ARCH_Y = 21.7, 8.8  # the key runs under the lid's arms: between the V block and this x, below this y
RIDGE, RIDGE_R, RELIEF_V = 21.0, 40.0, 3.0  # ridges at +-RIDGE from the screws, their radius, depth between them
SCREW_X, SCREW_Z = 42.5, 40.0
SUP_Z = (SCREW_Z - RIDGE, SCREW_Z + RIDGE)
EAR = 12.0  # plastic under the screw head
M6_BIG, M6_HEAD2 = 8.0, 12.6  # loose hole so that the lid can tilt; pocket for a 12 mm washer
NUT_AF, NUT_Y = 10.3, (-11.4, -6.0)
CL_LEN, CL_WASHER, CL_NUT, WELL_D, WELL_Y = 35.0, 1.6, 5.2, 6.8, -25.0
TILT_MAX = float(np.rad2deg(np.arctan((M6_BIG - 6.0) / EAR)))
BACK_ID, BACK_TAG, BACK_WHITE, LID_PLATE, LID_PLATE_T = 9, 56.0, 70.0, (72.0, 72.0), 4.0
TONGUE_Z, TONGUE_X, TONGUE_Y, WOOD_X, WOOD_HOLE, WOOD_HEAD, WOOD_SINK = (26.0, 47.5), 12.0, 2.0, 6.0, 4.5, 10.0, 10.0  # optional wood screws, past the marker
DENSITY_PLA, FILL = 1.24e-3, 0.62  # g/mm3; solid fraction with 5 walls and 30 % infill (guess)

TAN, COS = np.tan(np.deg2rad(V_DEG)), np.cos(np.deg2rad(V_DEG))
Z_BUTT = WEB + STOP_PAD
Y_REST = Y_FLOOR + PAD

# --- real handles -------------------------------------------------------------------------------
# Butterfly lists 118 shakehand handles: 21-26 mm thick, widest 27-35, length 92-100 (penhold 82).
# Players measure a Stiga Legend flare at 36-37 x 26. The curve itself is measured off product photos
# (megaspin.net), taking the handle as 100 mm long:
#   Der Materialspezialist, face-on     butt 1.38 x the waist, waist at 0.51, exponent 1.28 (fit 0.5 px)
#   Stiga Master, slightly oblique      butt 1.49 x the waist, waist at 0.69, exponent 1.46 (fit 0.6 px)
#   JOOLA BASEline, edge-on             22.2 mm thick at the waist, 24.8 at the butt
# A handle is:  T thickness at the waist, dT extra at the butt, Wb butt width, Ww waist width,
# n roundness of the section (2 = ellipse, 5 = boxy), swell = extra width at the palm, L length,
# uw waist position (0 butt .. 1 blade), p exponent of the flare.
#                       T     dT   Wb    Ww    n   swell  L      uw   p
HANDLES = {
    "straight": (23.0, 0.0, 29.0, 29.0, 4.0, 0.0, 100.0, .6, 1.5),
    "thin straight": (21.0, 0.0, 27.0, 27.0, 4.0, 0.0, 100.0, .6, 1.5),
    "flared, DM shape": (22.2, 2.6, 34.0, 24.6, 3.5, 0.0, 100.0, .51, 1.28),
    "flared, Stiga Master shape": (22.0, 2.0, 35.0, 25.5, 3.5, 0.0, 100.0, .69, 1.46),
    "big flare, Legend size": (24.0, 2.0, 37.0, 27.5, 3.5, 0.0, 100.0, .65, 1.4),
    "anatomic swell": (22.0, 0.5, 30.0, 27.0, 2.6, 4.0, 100.0, .6, 1.5),
    "penhold (short)": (22.0, 1.0, 31.5, 28.0, 3.0, 0.0, 82.0, .6, 1.5),
    "limit, smallest": (20.0, 0.0, 26.0, 26.0, 4.0, 0.0, 70.0, .6, 1.5),
    "limit, largest": (24.5, 2.5, 39.0, 29.0, 3.2, 0.0, 105.0, .65, 1.4),
}
_TH = np.linspace(0, 2 * np.pi, 721)


def _prof(h, u, waist, butt, neck, swell):
    """Smooth along the handle (u = 0 butt .. 1 blade): concave flare from a waist, plus a palm swell."""
    uw, p = h[7], h[8]
    v = waist + (butt - waist) * np.clip((uw - u) / uw, 0, None) ** p + (neck - waist) * np.clip((u - uw) / (1 - uw), 0, None) ** 2
    return v + swell * np.exp(-((u - .4) / .18) ** 2)


def width_at(h, q):
    return float(_prof(h, q / h[6], h[3], h[2], h[3] + 1.5, h[5]))


def thick_at(h, q):
    return float(_prof(h, q / h[6], h[0], h[0] + h[1], h[0], .4 * h[5]))


def section(h, q):
    """Points round the handle q mm from the butt, about its own centre."""
    a, b, c, s = width_at(h, q) / 2, thick_at(h, q) / 2, np.cos(_TH), np.sin(_TH)
    return a * np.sign(c) * abs(c) ** (2 / h[4]), b * np.sign(s) * abs(s) ** (2 / h[4])


def rest_depth(h, z):
    """How far the handle's centre sits above the pads at z: the lowest point over the pads' width."""
    x, y = section(h, z - Z_BUTT)
    m = (abs(x) >= PAD_X[0]) & (abs(x) <= PAD_X[1]) & (y < 0)
    return float(-y[m].min())


def handle_pose(h):
    """Centre line of the racket: (y at z = 0, slope). It rests on the two pairs of lands."""
    d = [rest_depth(h, z) for z in SUP_Z]
    s = (d[1] - d[0]) / (SUP_Z[1] - SUP_Z[0])
    return Y_REST + d[0] - s * SUP_Z[0], s


def apex_at(h, z):
    """Where a V's apex must be to touch the handle at z, and where across it touches."""
    c, s = handle_pose(h)
    x, y = section(h, z - Z_BUTT)
    v = y + TAN * abs(x)
    k = int(v.argmax())
    return c + s * z + float(v[k]), float(abs(x[k]))


def ridge(dz):
    """How much further the V opens, dz from the screws."""
    return np.minimum(np.minimum((dz - RIDGE) ** 2, (dz + RIDGE) ** 2) / (2 * RIDGE_R), RELIEF_V)


def lid_pose(h):
    """(apex y at the screws, slope, where the lid touches): pressed at its middle until it is stable."""
    z = np.linspace(SCREW_Z - LID_HALF, SCREW_Z + LID_HALF, 107)
    z = z[z <= Z_BUTT + h[6]]
    c0, s0 = handle_pose(h)
    g = np.array([apex_at(h, q)[0] for q in z])
    dz = z - SCREW_Z
    f = lambda s: (g - ridge(dz) - s * dz).max()
    lo, hi = -.3, .3  # convex in s
    for _ in range(60):
        a, b = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        lo, hi = (lo, b) if f(a) < f(b) else (a, hi)
    s = (lo + hi) / 2
    c = f(s)
    gap = c + s * dz + ridge(dz) - g
    return c, s, z[gap < .03], z, gap


def fit(h):
    c, s, touch, z, gap_z = lid_pose(h)
    tilt = abs(np.arctan(s))
    gap = c + CAP_BOT - Y_WALL
    grip = CL_WASHER + EAR + gap + (Y_WALL - NUT_Y[1])
    pc, ps = handle_pose(h)
    win, side = 9e9, 9e9
    for q in np.linspace(0, BASE_T - Z_BUTT, 5):  # the butt end must pass between the bolts
        x, y = section(h, q)
        y = y + pc + ps * (q + Z_BUTT)
        cx, cy = WIN_X - WIN_R, WIN_Y1 - WIN_R
        m = np.where((abs(x) > cx) & (y > cy), WIN_R - np.hypot(abs(x) - cx, y - cy), np.minimum(WIN_X - abs(x), WIN_Y1 - y))
        win = min(win, float(m.min()), float((y - Y_FLOOR).min()))
    for q in np.linspace(0, min(Z_END - Z_BUTT, h[6]), 14):
        x, y = section(h, q)
        side = min(side, TROUGH - float(abs(x).max()), float((y + pc + ps * (q + Z_BUTT) - Y_FLOOR).min()))
    return dict(gap=float(gap - LID_HALF * np.tan(tilt)), past_nut=float(CL_LEN - grip - CL_NUT), tilt=float(np.rad2deg(tilt)),
                tip_y=float(c + CAP_BOT + EAR + CL_WASHER - CL_LEN), touch=[float(touch.min()), float(touch.max())],
                touch_x=max(apex_at(h, float(q))[1] for q in SUP_Z), window=win, side=side,
                pitch_deg=float(np.rad2deg(np.arctan(ps))), apex=float(c), slope=float(s))


def ok(f):
    return bool(f["gap"] > 0 and f["past_nut"] > 0 and f["tip_y"] > WELL_Y and f["touch_x"] < -CAP_BOT / TAN and f["window"] > 0
                and f["side"] > .3 and f["tilt"] < TILT_MAX and f["touch"][0] < SCREW_Z - 10 and f["touch"][1] > SCREW_Z + 10)


# --- solids ---------------------------------------------------------------------------------------
def _box(x0, x1, y0, y1, z0, z1):
    from build123d import Box, Pos
    return Pos((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2) * Box(x1 - x0, y1 - y0, z1 - z0)


def _cyl_z(x, y, d, z0, z1):
    from build123d import Cylinder, Pos
    return Pos(x, y, (z0 + z1) / 2) * Cylinder(d / 2, z1 - z0)


def _cyl_y(x, z, d, y0, y1):
    from build123d import Cylinder, Pos, Rot
    return Pos(x, (y0 + y1) / 2, z) * Rot(90, 0, 0) * Cylinder(d / 2, y1 - y0)


def tag_polys(tag_id=TAG_ID, tag=TAG, cz=PLATE_Z0 + PLATE / 2):
    """Black regions of a marker as seen from outside: (right, up = z) in mm. Right is +x in front, -x on the back."""
    import cv2
    from sim.fiducials import BORDER, marker
    n = int(round(tag * 24 * (1 + 2 * BORDER)))
    img = marker(tag_id, hd=TAG_HD, size=n, supersample=2)
    b = int(round(n * BORDER / (1 + 2 * BORDER)))
    sq = img[b:n - b, b:n - b] < 128
    mm, half = tag / sq.shape[0], sq.shape[0] / 2
    cs, hier = cv2.findContours(sq.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

    def xy(c):
        c = cv2.approxPolyDP(c, .35, True).reshape(-1, 2).astype(float)
        return np.c_[(c[:, 0] + .5 - half) * mm, cz + (half - c[:, 1] - .5) * mm]
    out = []
    for i, h in enumerate(hier[0]):
        if h[3] == -1:
            holes, j = [], h[2]
            while j != -1:
                holes.append(xy(cs[j]))
                j = hier[0][j][0]
            out.append((xy(cs[i]), holes))
    return out


def build_body():
    from build123d import Axis, Plane, Polygon, Pos, Rectangle, RegularPolygon, Rot, Vector, chamfer, extrude, fillet
    p1 = PLATE_Z0 + PLATE
    body = _box(-BASE_X, BASE_X, Y_FRONT, BASE_Y1, 0, BASE_T)
    body += _box(-HALF_X, HALF_X, Y_FRONT, Y_FLOOR, 0, Z_END)
    for s in (-1, 1):
        a, b = sorted((s * TROUGH, s * HALF_X))
        body += _box(a, b, Y_FLOOR, Y_WALL, 0, Z_END)
        a, b = sorted((s * TROUGH, s * EAR_X))
        body += _box(a, b, Y_FRONT, Y_WALL, *EAR_Z)
    body = chamfer(body.edges().filter_by(Axis.Y).filter_by(lambda e: e.center().Z > Z_END - 1), 2.0)
    body = chamfer(body.edges().filter_by(Axis.Z).filter_by(lambda e: e.center().Y > BASE_Y1 - 1), 8.0)
    plate = _box(-PLATE / 2, PLATE / 2, Y_FRONT, Y_FRONT + PLATE_T, PLATE_Z0, p1)
    plate = fillet(plate.edges().filter_by(Axis.Y), 4.0)
    body += plate
    for x in (-24.0, 0.0, 24.0):  # ribs that stiffen the marker plate past the end of the body
        rib = Polygon((Y_FRONT + PLATE_T - 1, Z_END - 1), (Y_FLOOR - 1.5, Z_END - 1), (Y_FRONT + PLATE_T - 1, p1 - 3), align=None)
        pl = Plane((x - 2, 0, 0), x_dir=(0, 1, 0), z_dir=(1, 0, 0))
        body += extrude(pl * rib, amount=4)
    body += _cyl_z(0, 0, SPIGOT_D, -SPIGOT_H, 1)
    body = chamfer(body.edges().filter_by(lambda e: abs(e.center().Z + SPIGOT_H) < 1e-6), 0.8)
    win = _box(-WIN_X, WIN_X, Y_FLOOR, WIN_Y1, WEB, BASE_T + 1)
    win = fillet(win.edges().filter_by(Axis.Z).filter_by(lambda e: e.center().Y > WIN_Y1 - 1), WIN_R)
    body -= win
    for sx in (-1, 1):
        for sy in (-1, 1):
            x, y = sx * BOLT_XY, sy * BOLT_XY
            body -= _cyl_z(x, y, M6_CLEAR, -1, HEAD_Z + 1)
            body -= _cyl_z(x, y, HEAD_D, HEAD_Z, (p1 + 1) if sy < 0 else BASE_T + 1)
            if sy < 0:  # the lower tunnels open into the trough
                a, b = sorted((sx * BOLT_XY - sx * HEAD_D / 2, sx * TROUGH))
                body -= _box(a, b, y, Y_FLOOR + 1, HEAD_Z, Z_END + 1)
    low = _box(-12.2, 12.2, Y_FLOOR - LAND_LOW, Y_FLOOR + 1, WEB, Z_END + 1)  # the floor, lowered; the lands stay
    for sx in (-1, 1):
        for z in SUP_Z:
            a, b = sorted((sx * PAD_X[0], sx * (PAD_X[1] + 1)))
            low -= _box(a, b, Y_FLOOR - LAND_LOW, Y_FLOOR + 1, z - LAND_Z, z + LAND_Z)
    body -= low
    for sx in (-1, 1):
        x, z, (y0, y1) = sx * SCREW_X, SCREW_Z, NUT_Y
        body -= _cyl_y(x, z, WELL_D, WELL_Y, Y_WALL + 1)
        hexa = extrude(Plane((x, y0, z), x_dir=(1, 0, 0), z_dir=(0, 1, 0)) *
                       RegularPolygon(NUT_AF / 2, 6, major_radius=False, rotation=0), y1 - y0)
        a, b = sorted((x, sx * (EAR_X + 1)))
        body -= hexa + _box(a, b, y0, y1, z - NUT_AF / 2, z + NUT_AF / 2)
    return body


def build_white():
    from build123d import Plane, Polygon, Pos, RectangleRounded, extrude
    cz = PLATE_Z0 + PLATE / 2
    pl = Plane((0, Y_FRONT - RELIEF, 0), x_dir=(1, 0, 0), z_dir=(0, -1, 0))  # seen from outside: right = +x, up = +z
    region = Pos(0, cz) * RectangleRounded(WHITE, WHITE, 3.0)
    for outer, holes in tag_polys():
        blob = Polygon(*[tuple(p) for p in outer], align=None)
        for h in holes:
            blob = blob - Polygon(*[tuple(p) for p in h], align=None)
        region = region - blob
    return extrude(pl * region, amount=-(INLAY + RELIEF))


def build_lid():
    from build123d import Axis, Plane, Polygon, chamfer, fillet, loft
    px, pz = LID_PLATE[0] / 2, LID_PLATE[1] / 2
    plate = _box(-px, px, CAP_TOP - LID_PLATE_T, CAP_TOP, -pz, pz)
    lid = fillet(plate.edges().filter_by(Axis.Y), 4.0)
    lid += _box(-V_X, V_X, CAP_BOT, CAP_TOP, -LID_HALF, LID_HALF)  # V block
    lid += _box(-px, px, ARCH_Y, CAP_TOP, -LID_HALF, LID_HALF)  # the arms, arching over the key's path
    for s in (-1, 1):
        a, b = sorted((s * (px - 2), s * EAR_X))
        lid += _box(a, b, CAP_BOT, CAP_TOP, EAR_Z[0] - SCREW_Z, EAR_Z[1] - SCREW_Z)
    lid += _box(-TONGUE_X, TONGUE_X, TONGUE_Y, CAP_TOP, *TONGUE_Z)
    w = -CAP_BOT / TAN + 9
    zs = np.linspace(-LID_HALF, LID_HALF, 25)
    zs[0], zs[-1] = zs[0] - .01, zs[-1] + .01
    for z0, z1 in zip(zs[:-1], zs[1:]):  # the V, crowned at each ridge, as ruled slices
        secs = []
        for z in (z0, z1):
            dy = float(ridge(z))
            pts = [(-w, dy - TAN * w), (w, dy - TAN * w), (V_FLAT, dy - TAN * V_FLAT), (-V_FLAT, dy - TAN * V_FLAT)]
            secs.append(Plane((0, 0, float(z)), x_dir=(1, 0, 0), z_dir=(0, 0, 1)) * Polygon(*pts, align=None))
        lid -= loft(secs, ruled=True)
    for s in (-1, 1):
        lid -= _cyl_y(s * SCREW_X, 0, M6_BIG, CAP_BOT - 1, CAP_TOP + 1)
        lid -= _cyl_y(s * SCREW_X, 0, M6_HEAD2, CAP_BOT + EAR, CAP_TOP + 1)
        lid -= _cyl_y(s * WOOD_X, TONGUE_Z[1] - 6, WOOD_HOLE, CAP_BOT - 1, CAP_TOP + 1)
        lid -= _cyl_y(s * WOOD_X, TONGUE_Z[1] - 6, WOOD_HEAD, CAP_TOP - WOOD_SINK, CAP_TOP + 1)
    return lid


def build_lid_white():
    from build123d import Plane, Polygon, RectangleRounded, extrude
    pl = Plane((0, CAP_TOP + RELIEF, 0), x_dir=(-1, 0, 0), z_dir=(0, 1, 0))  # seen from outside: right = -x, up = +z
    region = RectangleRounded(BACK_WHITE, BACK_WHITE, 3.0)
    for outer, holes in tag_polys(BACK_ID, BACK_TAG, 0.0):
        blob = Polygon(*[tuple(p) for p in outer], align=None)
        for h in holes:
            blob = blob - Polygon(*[tuple(p) for p in h], align=None)
        region = region - blob
    return extrude(pl * region, amount=-(INLAY + RELIEF))


def build_handle(h, n=13):
    from build123d import Plane, Polygon, loft
    c, s = handle_pose(h)
    secs = []
    for q in np.linspace(0, h[6], n):
        x, y = section(h, q)
        k = slice(0, 720, 12)
        pl = Plane((0, c + s * (Z_BUTT + q), Z_BUTT + q), x_dir=(1, 0, 0), z_dir=(0, 0, 1))
        secs.append(pl * Polygon(*[(float(a), float(b)) for a, b in zip(x[k], y[k])], align=None))
    return loft(secs, ruled=True)


def place_lid(part, h):
    from build123d import Pos, Rot
    c, s = lid_pose(h)[:2]
    return Pos(0, c, SCREW_Z) * Rot(-np.rad2deg(np.arctan(s)), 0, 0) * part


def main() -> int:
    from build123d import Compound, export_step, export_stl
    sys.path.insert(0, str(ROOT / "cad"))
    from threemf import write_3mf, write_plain_3mf
    from paddle import read_stl
    OUT.mkdir(exist_ok=True)
    from build123d import Rot
    body, white, lid, lwhite = build_body(), build_white(), build_lid(), build_lid_white()
    for n, black, w, rot in (("body", body - white, white, 90), ("lid", lid - lwhite, lwhite, -90)):  # marker down
        for c, s in (("black", black), ("white", w)):
            export_stl(Rot(rot, 0, 0) * s, str(OUT / f"holder_{n}_{c}.stl"), tolerance=.03, angular_tolerance=.15)
        parts = {c: read_stl(OUT / f"holder_{n}_{c}.stl") for c in ("black", "white")}
        write_3mf(OUT / f"holder_{n}.3mf", parts, name=f"racket_holder_{n}")
        write_plain_3mf(OUT / f"holder_{n}_plain.3mf", parts)
    typical = HANDLES["flared, Stiga Master shape"]
    export_step(Compound([body, place_lid(lid, typical)]), str(OUT / "holder.step"))
    quads = [(a, b) for a in (-1, 1) for b in (-1, 1)]
    heads = [_cyl_z(a * BOLT_XY, b * BOLT_XY, 11, HEAD_Z, HEAD_Z + M6_WASHER + 6) for a, b in quads]
    keys = [_cyl_z(a * BOLT_XY, b * BOLT_XY, 5.8, HEAD_Z + 3, 270) for a, b in quads]  # 5 mm hex, across its corners
    sheet = _box(-12, 12, Y_FLOOR, Y_REST, 2, Z_END)
    blade = _box(-75, 75, -7, 7, 103, 260)
    hit = lambda a, b: (lambda i: 0.0 if i is None else float(sum(s.volume for s in i.solids())))(a & b)
    print("key against body, rubber and blade:", [round(hit(k, q), 2) for k in keys for q in (body, sheet, blade)])
    fits = {}
    for n, h in HANDLES.items():
        f = fit(h)
        hd, L = build_handle(h), place_lid(lid, h)
        f["overlap_mm3"] = dict(lid_handle=hit(L, hd), body_handle=hit(body, hd), lid_body=hit(L, body),
                                heads=sum(hit(q, s) for q in heads for s in (hd, L)), key=sum(hit(k, s) for k in keys for s in (hd, L)))
        c, s, *_ = lid_pose(h)
        pc, ps = handle_pose(h)
        d = TONGUE_Z[1] - 6
        f["wood_to_handle"] = float(c + s * d + CAP_TOP - WOOD_SINK - (pc + ps * (SCREW_Z + d) + thick_at(h, SCREW_Z + d - Z_BUTT) / 2))
        f["ok"] = ok(f)
        fits[n] = f
        print(f"{n:27s} {'ok ' if f['ok'] else 'NO '} gap {f['gap']:5.1f} past nut {f['past_nut']:5.1f} tip {f['tip_y']:6.1f} tilt "
              f"{f['tilt']:4.1f} touch z {f['touch'][0]:4.1f} {f['touch'][1]:4.1f} x {f['touch_x']:4.1f} window {f['window']:4.1f} "
              f"side {f['side']:4.1f} pitch {f['pitch_deg']:5.2f} wood {f['wood_to_handle']:4.1f}",
              {k: round(v, 2) for k, v in f["overlap_mm3"].items() if v > .005})
    mass = {"body_g": body.volume * DENSITY_PLA * FILL, "lid_g": lid.volume * DENSITY_PLA * FILL}
    cz = PLATE_Z0 + PLATE / 2
    js = dict(frame="tool0, mm", marker=dict(family=f"HD{TAG_HD}", id=TAG_ID, edge=TAG, centre=[0, Y_FRONT - RELIEF, cz],
              right=[1, 0, 0], up=[0, 0, 1], outward=[0, -1, 0]),
              marker_back=dict(family=f"HD{TAG_HD}", id=BACK_ID, edge=BACK_TAG, note="on the lid, so its place depends on the handle: calibrate it"),
              racket=dict(y_rest=Y_REST, z_butt=Z_BUTT, note="measure the hitting plane once per racket: its offset AND its pitch"),
              bolt_reach=M6_LEN - M6_WASHER - HEAD_Z, tilt_max_deg=TILT_MAX, mass=mass, fits=fits)
    (OUT / "holder.json").write_text(json.dumps(js, indent=1) + "\n")
    print("solids", [len(s.solids()) for s in (body, lid)], "valid", body.is_valid, lid.is_valid,
          {k: round(v) for k, v in mass.items()}, "tilt max", round(TILT_MAX, 1), body.bounding_box(), lid.bounding_box())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
