"""Every number the FR3 model is built from, with where it came from.

Three labels, used everywhere in fr3/sim and fr3/bench:

    spec        published by FAIRINO, with a URL
    model       computed from this MuJoCo model
    assumption  a guess, and the benchmark shows how much it matters
"""

from __future__ import annotations

import numpy as np

COMMIT = "eea6fb85abd4f3d6beb5913eaab37bf2161a220b"
URDF_URL = (f"https://github.com/FAIR-INNOVATION/frcobot_ros2/blob/{COMMIT}"
            "/fairino_description/urdf/fairino3_v6.urdf")
_DOC = "https://fairino-doc-en.readthedocs.io/latest"
MANUAL_URL = f"{_DOC}/CobotsManual/robot_brief_introduction.html"
LOAD_URL = f"{_DOC}/CobotsManual/installation.html"
SERVOJ_URL = f"{_DOC}/SDKManual/PythonRobotMovement.html"

JOINTS = ("j1", "j2", "j3", "j4", "j5", "j6")
LINKS = ("shoulder_link", "upperarm_link", "forearm_link", "wrist1_link", "wrist2_link", "wrist3_link")
TOOL = "tool0"

# --- spec: manual table 2.4-1. Standard DH, T = Rz(theta) Tz(d) Tx(a) Rx(alpha) -------------
DH_A = np.array([0.0, -0.280, -0.240, 0.0, 0.0, 0.0])
DH_D = np.array([0.140, 0.0, 0.0, 0.102, 0.102, 0.100])
DH_ALPHA = np.array([np.pi / 2, 0.0, 0.0, np.pi / 2, -np.pi / 2, 0.0])

# --- spec: manual table 2.1-1 ---------------------------------------------------------------
SOFT_LOWER = np.deg2rad([-175.0, -265, -150, -265, -175, -175])
SOFT_UPPER = np.deg2rad([175.0, 85, 150, 85, 175, 175])
HARD_LOWER = np.deg2rad([-179.0, -269, -152, -269, -179, -179])
HARD_UPPER = np.deg2rad([179.0, 89, 152, 89, 179, 179])
VMAX = np.deg2rad([180.0] * 6)
TCP_SPEED_TYPICAL = 1.0  # m/s. "Typical TCP speed"; whether ServoJ enforces it is not stated
WEIGHT_KG = 15.0  # "about 15 kg"
PAYLOAD_KG = 3.0
REACH_M = 0.622

# --- spec: installation manual 3.4.5.1. The acceleration the rated 3 kg load curve is drawn at.
# It is an operating point, NOT a published maximum.
LOAD_CURVE_ACC = np.deg2rad(360.0)

# --- spec: installation manual, stopping from 180 deg/s at full stretch with the maximum payload
# (safety stop). v^2 / 2d is the only published evidence of how hard the joints can really brake.
STOP_DISTANCE = np.array([0.49, 0.63, 0.58, 0.32, 0.12, 0.09])  # rad
STOP_DECEL = np.deg2rad(180.0) ** 2 / (2 * STOP_DISTANCE)

# --- spec: SDK ServoJ. cmdT default 8 ms; the doc prints "recommended [0.001~0.0016]", which
# looks like a typo for 0.016 (the default would fall outside its own range).
SERVOJ_CMDT = 0.008

# --- spec: manual table 2.4-1 (masses, centres of mass) and URDF (inertias, base) ------------
# The manual gives each centre of mass in that link's own DH frame, which sits at the FAR end of
# the link. The URDF copies the same digits into its link frames, which sit at the NEAR end, so
# its centres of mass are in the wrong place (the upper arm's is 140 mm behind the shoulder).
# build.py converts them; tests check the result lies inside the mesh.
MASS = np.array([2.24, 4.94, 2.29, 1.56, 1.56, 0.36])
COM_DH = np.array([[-0.05, -15.92, 2.26], [139.39, 0, 99.54], [58.99, 0.08, 12.99],
                   [0.05, -2.33, 14.67], [-0.05, 2.33, 14.67], [-0.55, -1.11, -20.05]]) * 1e-3
# ixx iyy izz ixy ixz iyz, about the centre of mass, DH axes
INERTIA_DH = np.array([
    [0.00303904, 0.00223536, 0.00296223, -3.46e-06, -1.029e-05, 8.62e-05],
    [0.0068126, 0.09321437, 0.09150689, 6.06e-06, -3.661e-05, 2.4e-07],
    [0.00263873, 0.02074603, 0.02039086, 2.077e-05, -1.4132e-04, -1.86e-06],
    [0.00162646, 0.00158068, 0.00125531, -2.85e-06, -3.48e-06, 6.122e-05],
    [0.00162646, 0.00158068, 0.00125531, -2.85e-06, 3.48e-06, -6.122e-05],
    [0.00023024, 0.00023033, 0.0003593, 2.3e-07, -5.8e-07, -1.16e-06]])
BASE_MASS = 0.78393
BASE_COM = np.array([-0.00049027, -0.00045095, 0.032527])
BASE_INERTIA = np.array([0.0013854, 0.0013849, 0.001977, 1.1455e-05, -1.0642e-05, -9.7435e-06])

# The URDF's effort limits. Word for word the same on FAIRINO's FR3, FR5 and FR10 (10 kg), and the
# same as the UR5's, so they read as a template value and are only used as an optimistic bound.
URDF_TORQUE = np.array([150.0, 150, 150, 28, 28, 28])

# --- assumption: not published ---------------------------------------------------------------
# Geared rotor inertia: frameless motors of about 3.5e-5 (j1-j3) and 0.9e-5 kg m2 (j4-j6), plus
# the wave generator, through a 101:1 harmonic drive. Uncertain by a factor of two either way.
ARMATURE = np.array([0.40, 0.40, 0.40, 0.10, 0.10, 0.10])
DAMPING = np.array([2.0, 2.0, 2.0, 0.5, 0.5, 0.5])  # N m s/rad, joint friction after compensation
# Peak torque. The least that can carry the rated 3 kg at 360 deg/s2 is about 23, 79, 33, 7, 4 and
# 1 N m (model; fr3.sim.check torque_floor). Joints that look like the same module are given the
# same number: j1 = j2 = 1.4 x the j2 floor, j3 = 1.8 x its floor, wrists below a size-14 harmonic
# drive's peak (28). The benchmark shows 0.75x, 1x, 1.5x and the URDF numbers.
TORQUE = np.array([110.0, 110.0, 60.0, 20.0, 20.0, 20.0])
SERVO_HZ = 20.0  # natural frequency of the joint position loop
SERVO_ZETA = 1.0
# --- real: measured on our arm, calibration step C, 2026-12-03 (fr3-servo-measured). Every joint
# follows a streamed target as a pure delay then a first-order lag, no overshoot: 36 ms + 47 ms
# from the Mac's send to the Mac seeing the joint. These two are fitted *inside the sim* (replay of
# the real recording through SimBackend, fr3.sysid.replay): the 8 ms command ramp and the 20 Hz
# loop above already add about 20 ms, so the sim's own delay is smaller than 36. Replay error on
# the unseen wiggle: 0.05-0.06 deg, against 0.44 with the old 8 ms, no-filter guess.
LATENCY = 0.0155  # s, command sent to command acting (was an 8 ms assumption)
SERVO_TAU = 0.045  # s, the controller's smoothing of each target, first order
ACC_FAST = np.deg2rad(1000.0)  # a brisk cobot joint; the manual's operating point is 360

# --- assumption: the tool. A real racket in the printed holder (fr3/cad/racket_holder.py, version 3).
# Shapes of the holder are its CAD; the racket is a standard one, not bought yet. Masses are guesses:
# print 84 + 76 g, screws about 55 g, racket 180 g. Weigh it all when it exists.
PADDLE_RADIUS = 0.0785  # half of a 157 mm head. The head is 150 wide, so this is 3.5 mm too wide: safe side
PADDLE_REACH = 0.1815  # flange to the middle of the head: 3 mm gap + 100 mm handle + 78.5 mm
PADDLE_HALF_THICK = 0.007  # 6 mm wood and two 4 mm rubbers
PADDLE_Y = 0.0  # offset of the blade's middle plane from the flange axis; within about 4 mm, and a
# racket that is thicker at the butt sits up to 2 deg tilted. Measure both on the real racket.
# collision shape and mass of each part, flange frame: name, half sizes, centre (m), mass (kg)
TOOL_PARTS = (
    ("holder_base", (.0270, .02725, .0060), (0, -.00075, .0060), .050),  # with the four M6 bolts
    ("holder_body", (.0270, .0130, .0335), (0, -.0150, .0335), .030),
    ("holder_plate", (.0460, .0025, .0460), (0, -.0255, .0470), .015),  # carries the front marker
    ("holder_ears", (.0500, .0130, .0130), (0, -.0150, .0400), .014),
    ("lid", (.0360, .0165, .0265), (0, .0220, .0400), .045),
    ("lid_ears", (.0500, .0170, .0130), (0, .0215, .0400), .051),  # with the two M6 screws
    ("lid_plate", (.0360, .0035, .0420), (0, .0355, .0455), .010),  # carries the back marker; with the tongue
    ("paddle_handle", (.0175, .0125, .0500), (0, 0, .0530), .055),
)
BLADE_MASS = 0.125
PADDLE_MASS = sum(p[3] for p in TOOL_PARTS) + BLADE_MASS
LID_POSE = (.0165, -.066, .0400)  # looks: apex y, slope, z of the lid on a Stiga Master shaped handle
# The printed STag: family HD21, black edge, and where its middle is. It looks along -y, up is +z.
HOLDER_TAG_ID, HOLDER_TAG_MM, HOLDER_TAG_POS = 8, 70.0, (0.0, -0.02808, 0.047)
BACK_TAG_ID, BACK_TAG_MM = 9, 56.0  # on the lid, so its place follows the handle; nominal:
BACK_TAG_POS, BACK_TAG_TILT = (0.0, 0.0375, 0.0414), -0.066
BALL_RADIUS, BALL_MASS = 0.020, 0.0027  # spec: ITTF ball
# Pose for play: blade flat, face up, in front of the base. j4 pitches the blade, j6 rolls it.
HOME = np.deg2rad([0.0, -110.0, -115.0, 45.0, 90.0, 0.0])


# --- assumption from photo (fr3/docs/photos/mount_2026-11-24.jpg, private): where the arm stands ---
# Fitted by matching the joint caps, flange, base and table rim, scaled by the 128 mm base (spec).
# Replace with a tape measure. World origin = centre of the base's mounting face = table top.
TABLE_RADIUS = 0.40  # best fit 0.40; 0.39 to 0.44 depending on the lens assumed
TABLE_APRON = 0.09  # rim thickness seen in the photo
TABLE_HEIGHT = 0.42  # guess; the one foot in view suggests 0.40 to 0.42
TABLE_LEG_TOP = 0.33  # leg circle under the top
TABLE_FOOT_CIRCLE = 0.38  # legs splay a little; one foot in view suggests 0.36 to 0.41
TABLE_LEG_AZIMUTHS = np.deg2rad([-125.0, -35.0, 55.0, 145.0])  # four legs; the fourth is hidden
TABLE_MASS = 25.0  # kg, guess; the mount benchmark tries 15, 25 and 40
WINDOW_AZIMUTH = np.deg2rad(110.0)  # direction from the base to the middle window
WINDOW_DIST = 1.35  # m, guess
SILL_HEIGHT = 0.24  # m above the table top, from the photo if the wall is at WINDOW_DIST
FLOOR_M, FLOOR_TRIP_M = 0.03, 0.01  # second: if the real motion ever gets this low, stop; our choice: no part of the arm or paddle goes lower than this above the table (sim/floor.py)
BASE_RADIUS, BOLT_CIRCLE_RADIUS = 0.064, 0.055  # spec: 128 mm base, 4 bolts on a 110 mm circle
# The folded pose in the photo. Fit: 44, 0, -157, -126, -9, j6 not visible; j3 is held at the
# 150 deg soft limit and j4 moved to keep the wrist's direction. Good to 5-10 deg, j5 to 10.
PHOTO_POSE = np.deg2rad([44.0, 0.0, -149.5, -133.0, -9.0, 0.0])


def dh_transform(i: int, q: float) -> np.ndarray:
    c, s, ca, sa = np.cos(q), np.sin(q), np.cos(DH_ALPHA[i]), np.sin(DH_ALPHA[i])
    return np.array([[c, -s * ca, s * sa, DH_A[i] * c], [s, c * ca, -c * sa, DH_A[i] * s],
                     [0, sa, ca, DH_D[i]], [0, 0, 0, 1.0]])


def dh_fk(q) -> np.ndarray:
    T = np.eye(4)
    for i in range(6):
        T = T @ dh_transform(i, q[i])
    return T
