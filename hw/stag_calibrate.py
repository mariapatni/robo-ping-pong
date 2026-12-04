"""Calibrate the camera from the STag on the back of the paddle alone.

    .venv/bin/python -m hw.stag_calibrate --preview          live camera + detections on the dashboard
    .venv/bin/python -m hw.stag_calibrate                    move the arm, collect, solve, report
    .venv/bin/python -m hw.stag_calibrate --refit out/hw/stag_cal/<run>
    SO101_ARM=arm2 .venv/bin/python -m hw.stag_calibrate --camera "Global Shutter Camera" --f-guess 700

The camera is opened by name (hw.vision.NamedCamera), never by index.

No ChArUco board yet, so the lens is not handed in: it is solved together
with the hand-eye fit (hw/handeye.py, `lens=True`) - focal length, image
centre and two radial terms, next to the camera pose, four joint offsets and
the paddle mount. Only marker id 1 (88 mm, the back face) is used; the
hitting-face print failed.

The run:
  1. search - the camera's place is unknown, so the arm turns the back face
     toward a ring of guessed camera positions until the marker is read. One
     reading, PnP'd with the guessed lens, gives a rough camera pose.
  2. collect - poses planned against that rough camera (hw.handeye.plan_poses),
     visited nearest-first; at each the arm settles, its encoders are read and
     the corners are averaged over several frames.
  3. solve - the lens + hand-eye fit on ~3/4 of the views; the rest held out.
  4. report - reprojection error per image (fit and held out), and 3D: each
     held-out marker's corners located by the camera alone (PnP with the
     solved lens) against where the arm says they are.

Everything streams to the dashboard's Live page (lab.live) and lands in
out/hw/stag_cal/<run>/.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "hw" / "stag_cal"
TAG = 1  # the back face: the only marker that printed well
EDGE_PX = 12.0
# The camera, by name, and a first guess at its focal length in px at
# 1280x720. Only the search and the pose plan use the guess - the fit solves
# it. FaceTime HD (MacBook Pro 13in M2): Apple publishes no field of view,
# ~70 deg across is typical, so 900. Set from the command line.
CAMERA = "Global Shutter Camera"
FPS = 30  # the camera mode the calibration is taken in (--fps); saved in capture.json
# Roll (deg) of the paddle on the wrist relative to the CAD, if known: arm 2's
# sits half a turn round. The search finds 0 or 180 itself, but only when the
# marker is not already in view at the start.
PADDLE_ROLL = 0.0
F_GUESS = 900.0
APPROACH = 0.05  # rad: each pose is reached from this far below
STILL_PX = 0.4  # corner spread (px) over FRAMES that counts as the paddle at rest
TABLE_MM = 60.0  # no pose or move may bring the paddle or arm nearer the table than this
GAINS_FILE = None  # --gains: a pid_tune best.json to run under (reverted to factory at the end)
OSC_TICKS = 6  # --osc-ticks: a joint swinging more than this peak-to-peak while settled stops the run
JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
SETTLE_S = 2.0  # s still before the frames are taken: 1 s left some views ringing (user, 2026-10-22)
FRAMES = 15  # frames averaged per pose: corner noise ~0.5 px a frame -> ~0.15


def refine(gray: np.ndarray, c: np.ndarray, band: float = 3.0) -> np.ndarray:
    """Sub-pixel corners from the marker's outer border: along each side,
    find the black-to-white edge to a fraction of a pixel (peak of the
    intensity gradient across the side, parabola-fitted), fit a straight line
    through those points, and intersect neighbouring lines. Many edge samples
    per side average the noise a corner detector sees at one point."""
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 0.8)
    centre = c.mean(0)
    lines = []
    for k in range(4):
        a, b = c[k], c[(k + 1) % 4]
        d = (b - a) / np.linalg.norm(b - a)
        n = np.array([-d[1], d[0]])
        if n @ (centre - a) > 0:
            n = -n  # outward
        L = np.linalg.norm(b - a)
        pts = []
        for s in np.linspace(0.12, 0.88, max(8, int(L * 0.76))):
            base = a + s * (b - a)
            offs = np.arange(-band, band + 0.01, 0.25)
            xy = base + offs[:, None] * n
            prof = cv2.remap(g, xy[:, 0:1].astype(np.float32), xy[:, 1:2].astype(np.float32),
                             cv2.INTER_LINEAR).ravel()
            grad = np.gradient(prof)  # inside (dark) to outside (light): rising
            i = int(np.argmax(grad))
            if 0 < i < len(grad) - 1 and grad[i] > 2.0:
                y0, y1, y2 = grad[i - 1], grad[i], grad[i + 1]
                den = y0 - 2 * y1 + y2
                sub = 0.5 * (y0 - y2) / den if den < 0 else 0.0
                pts.append(base + (offs[i] + sub * 0.25) * n)
        if len(pts) < 6:
            return c
        P = np.array(pts)
        m = P.mean(0)
        _, _, vt = np.linalg.svd(P - m)
        dirn = vt[0]
        # one pass of outlier rejection (a shadow or the connector on one side)
        r = (P - m) @ np.array([-dirn[1], dirn[0]])
        keep = np.abs(r) < max(0.5, 3 * np.median(np.abs(r)))
        if keep.sum() >= 6:
            m = P[keep].mean(0)
            dirn = np.linalg.svd(P[keep] - m)[2][0]
        lines.append((m, dirn))
    out = []
    for k in range(4):  # corner k is where side k-1 meets side k
        (p1, d1), (p2, d2) = lines[k - 1], lines[k]
        A = np.c_[d1, -d2]
        if abs(np.linalg.det(A)) < 1e-6:
            return c
        s1 = np.linalg.solve(A, p2 - p1)[0]
        out.append(p1 + s1 * d1)
    out = np.array(out)
    return out if np.abs(out - c).max() < 3.0 else c


def detect(img) -> np.ndarray | None:
    """Corners (4, 2) of marker TAG, STag order, or None. A marker cut by the
    frame edge decodes with its lost corners guessed, so it is refused."""
    import stag
    corners, ids, _ = stag.detectMarkers(img, 21)
    if ids is None:
        return None
    h, w = img.shape[:2]
    for c, i in zip(corners, np.ravel(ids)):
        c = c.reshape(4, 2).astype(float)
        if int(i) == TAG and np.all((c > EDGE_PX) & (c < [w - EDGE_PX, h - EDGE_PX])):
            return refine(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), c)
    return None


def draw(img, corners, text: list[str], fit_uv=None) -> np.ndarray:
    out = img.copy()
    if corners is not None:
        cv2.polylines(out, [np.int32(np.round(corners))], True, (0, 255, 0), 2, cv2.LINE_AA)
        for k, c in enumerate(corners):
            cv2.circle(out, tuple(np.int32(np.round(c))), 5, (0, 255, 0), -1, cv2.LINE_AA)
            cv2.putText(out, "TL TR BR BL".split()[k], tuple(np.int32(c) + [6, -6]), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 255, 0), 1, cv2.LINE_AA)
    if fit_uv is not None:
        for c in fit_uv:
            cv2.drawMarker(out, tuple(np.int32(np.round(c))), (255, 0, 255), cv2.MARKER_CROSS, 16, 2)
    banner = (0, 140, 0) if corners is not None else (0, 0, 170)
    cv2.rectangle(out, (0, 0), (out.shape[1], 30 + 26 * len(text)), banner, -1)
    for k, s in enumerate(text):
        cv2.putText(out, s, (12, 26 + 26 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def facetime_index() -> int:
    """OpenCV's index for the FaceTime camera, from the device names alone
    (nothing is opened). OpenCV lists an iPhone (Continuity) camera first
    when one is in range, which pushes FaceTime to 1; with none it is 0."""
    from .camera import avfoundation_devices
    names = [n for n in avfoundation_devices() if not n.startswith("Capture screen")]
    if "FaceTime HD Camera" not in names:
        raise RuntimeError(f"no FaceTime camera listed: {names}")
    return 1 if len(names) > 1 else 0


def preview(seconds: float) -> int:
    from lab.live import Live
    from .vision import NamedCamera
    live = Live("stag_preview", f"STag preview ({CAMERA})",
                f"The live {CAMERA} frame with the paddle's back marker (STag HD21 id 1) outlined when it is "
                "read. Green banner = detected; red = not. Use it to aim the laptop so the arm's reach is in "
                "frame.", kind="calibration", max_fps=8)
    cam = NamedCamera(CAMERA, fps=FPS)
    n, hits, t0, last = 0, 0, time.time(), 0
    try:
        while seconds <= 0 or time.time() - t0 < seconds:
            img, _, last = cam.read(after=last)
            c = detect(img)
            n += 1
            hits += c is not None
            if live.due():
                if c is not None:
                    edge = np.linalg.norm(np.roll(c, -1, 0) - c, axis=1)
                    txt = [f"id {TAG} DETECTED  edges {edge.min():.0f}-{edge.max():.0f} px  "
                           f"centre ({c[:, 0].mean():.0f}, {c[:, 1].mean():.0f})"]
                else:
                    txt = [f"id {TAG} not detected"]
                txt.append(f"{hits}/{n} frames read the marker")
                live.frame(draw(img, c, txt))
                live.status(detected=c is not None, frames=n, hit_rate=round(hits / n, 3))
    except KeyboardInterrupt:
        pass
    finally:
        cam.close()
        live.done(frames=n, hit_rate=round(hits / max(n, 1), 3))
    return 0


class Watcher:
    """Reads the camera on its own thread, detects the marker in every frame,
    and streams the annotated frame to the dashboard - so the card stays live
    while the arm moves. `grab` waits for fresh detections after a stop."""

    def __init__(self, live):
        import threading
        from .vision import NamedCamera
        self.cam, self.live = NamedCamera(CAMERA, fps=FPS), live
        self.text = ["starting"]
        self.fit_uv = None  # the fit's prediction for the current pose, once there is one
        self.recent: list[tuple[int, np.ndarray | None]] = []  # (frame number, corners)
        self.last_img = None
        self._lock = threading.Lock()
        self._stop = False
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self):
        last = 0
        while not self._stop:
            try:
                img, _, last = self.cam.read(after=last)
            except TimeoutError:
                continue
            c = detect(img)
            with self._lock:
                self.recent = (self.recent + [(last, c)])[-30:]
                self.last_img = img
            if self.live.due():
                txt = [f"id {TAG} {'DETECTED' if c is not None else 'not detected'}"] + self.text
                self.live.frame(draw(img, c, txt, self.fit_uv))

    def grab(self, n: int = 6, timeout: float = 3.0) -> tuple[np.ndarray | None, float, np.ndarray]:
        """Median corners over the next n frames (None if fewer than half
        read the marker), their spread in px, and the last image."""
        with self._lock:
            start = self.recent[-1][0] if self.recent else 0
        t0 = time.time()
        while time.time() - t0 < timeout:
            with self._lock:
                new = [c for k, c in self.recent if k > start]
                img = self.last_img
            if len(new) >= n:
                break
            time.sleep(0.02)
        got = [c for c in new if c is not None]
        if len(got) < max(2, len(new) // 2 + 1):
            return None, float("nan"), img
        C = np.array(got)
        med = np.median(C, 0)
        return med, float(np.sqrt(((C - med) ** 2).sum(-1).mean())), img

    def close(self):
        self._stop = True
        self._t.join(timeout=2)
        self.cam.close()


def rough_camera(q, corners, world, K):
    """World -> camera (R, t) from one marker reading and the nominal arm."""
    from .handeye import rot
    P = world.kin.points(q, world.tags[TAG].corners(), np.zeros(5), np.zeros(3), np.eye(3))
    ok, rv, tv = cv2.solvePnP(P, corners, K, None, flags=cv2.SOLVEPNP_IPPE)
    return rot(rv), tv.ravel()


def order_nearest(q0, plan):
    """Visit poses nearest-first in joint space: short moves, less to go wrong."""
    left, out, q = list(plan), [], np.asarray(q0, float)
    while left:
        k = int(np.argmin([np.abs(p[0] - q).max() for p in left]))
        out.append(left.pop(k))
        q = out[-1][0]
    return out


def run(n1: int, n2: int, held_frac: float, seed: int, speed: float, out: Path) -> int:
    from lab.live import Live
    from sim.paddle import tagged_paddle
    from .handeye import View, NominalWorld, fit, lens_of, unpack, plan_poses, project, N_PARAMS
    from .so101 import SO101, SimCheck

    out.mkdir(parents=True, exist_ok=True)
    # The camera mode this calibration holds for: hw.play_ethan opens the camera the same way.
    (out / "capture.json").write_text(json.dumps({"camera": CAMERA, "fps": FPS, "width": 1280, "height": 720}))
    live = Live("stag_cal", "Camera calibration from the paddle STag (real arm)",
                f"The arm shows the back-face STag (id 1) to the {CAMERA} from many poses. No lens "
                "calibration is handed in: one fit solves the focal length, image centre and two radial terms "
                "together with the camera pose, four joint offsets and the paddle mount. Green = the marker as "
                "detected; magenta crosses = where the current fit says its corners are.",
                kind="calibration", max_fps=8)
    logf = open(out / "log.txt", "w")

    def log(s=""):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()
        if s.strip():
            live.log(s)

    rng = np.random.default_rng(seed)
    world = NominalWorld()
    K0 = np.array([[F_GUESS, 0, 640.0], [0, F_GUESS, 360.0], [0, 0, 1]])
    watch = Watcher(live)
    arm = SO101(check=SimCheck(paddle=tagged_paddle()), log=lambda s: None)
    from .table_clearance import Clearance
    clearance = Clearance()  # the real gap to the table, through the latest calibration
    out.mkdir(parents=True, exist_ok=True)
    # Every encoder read (through arm.ticks) and every command, stamped, with the pose being
    # visited: an aborted run still shows which joint moved where (joints.npz).
    rec = {"t": [], "ticks": [], "label": [], "cmd_t": [], "cmd": []}
    t_rec0 = time.perf_counter()
    cur = {"label": "start"}
    _ticks, _write = arm.ticks, arm.write_ticks

    def ticks_logged():
        v = _ticks()
        rec["t"].append(time.perf_counter() - t_rec0)
        rec["ticks"].append(np.array(v, float))
        rec["label"].append(cur["label"])
        return v

    def write_logged(tk):
        rec["cmd_t"].append(time.perf_counter() - t_rec0)
        rec["cmd"].append(np.array(tk, float))
        return _write(tk)

    arm.ticks, arm.write_ticks = ticks_logged, write_logged
    tuned = json.loads(Path(GAINS_FILE).read_text()) if GAINS_FILE else {}
    factory = {"P": 16, "D": 32, "I": 0, "punch": 16}
    regs = {"P": (21, 1), "D": (22, 1), "I": (23, 1), "punch": (24, 2)}

    def set_gains(name, g):
        sid = JOINT_NAMES.index(name) + 1
        arm.bus.write(sid, (55, 1), 0)
        for k, v in g.items():
            arm.bus.write(sid, regs[k], int(v))
        arm.bus.write(sid, (55, 1), 1)

    for name, r in tuned.items():
        set_gains(name, r["gains"])
    if tuned:
        log("running under tuned gains: " + ", ".join(f"{n} {r['gains']}" for n, r in tuned.items()))

    swings = []

    def settle_watch(phase, k, qc):
        """SETTLE_S of encoder reads at the bus's full rate in place of a sleep; stop the run if
        any joint swings past OSC_TICKS peak-to-peak in the last second (a gain gone unstable)."""
        cur["label"] = f"{phase} {k + 1} settle"
        t0 = time.perf_counter()
        buf = []
        while time.perf_counter() - t0 < SETTLE_S:
            buf.append((time.perf_counter() - t0, np.array(arm.ticks(), float)))
        tt = np.array([b[0] for b in buf])
        tk = np.array([b[1] for b in buf])
        late = tk[tt > SETTLE_S - 1.0] if (tt > SETTLE_S - 1.0).sum() > 5 else tk
        ptp = np.ptp(late, axis=0).astype(int)
        log(f"  {phase} {k + 1}: pose {np.round(qc, 3).tolist()}  settled p-p ticks "
            + " ".join(f"{JOINT_NAMES[j].split('_')[-1]} {ptp[j]}" for j in range(5)))
        bad = [j for j in range(5) if ptp[j] > OSC_TICKS]
        if bad:
            arm.hold()
            for name in tuned:
                set_gains(name, factory)
            raise Oscillating(f"{phase} {k + 1}: oscillating - "
                               + ", ".join(f"{JOINT_NAMES[j]} {ptp[j]} ticks p-p" for j in bad)
                               + f" at pose {np.round(qc, 3).tolist()}; every tuned joint set back to factory")
    # The planner keeps inside the sim's limits and the arm's own, with room.
    a, b = arm.to_rad(arm.lo), arm.to_rad(arm.hi)
    lo = np.maximum(arm.check.lower, np.minimum(a, b) + 0.05)
    hi = np.minimum(arm.check.upper, np.maximum(a, b) - 0.05)
    lo[4], hi[4] = arm.check.lower[4], arm.check.upper[4]  # roll has no stops
    views: list[View] = []
    images: list[np.ndarray] = []
    x = None
    # The paddle may sit on the wrist turned half a turn from the CAD. Every
    # angle the model sees is the arm's own plus this on the roll joint (0 or
    # pi), found by the search and confirmed by the first fits; commands are
    # the model's angles minus it.
    flip = np.radians(PADDLE_ROLL)  # the search may still change it

    def F():
        return np.array([0, 0, 0, 0, flip])

    def command(q_model):
        """Arm angles for a model pose; the roll wrapped into its range."""
        q = np.asarray(q_model, float) - F()
        r = (q[4] + np.pi) % (2 * np.pi) - np.pi
        q[4] = np.clip(r, lo[4], hi[4])
        return q

    def reachable(q_model) -> bool:
        """The roll the arm would be sent is the one asked for, not clipped."""
        r = (q_model[4] - flip + np.pi) % (2 * np.pi) - np.pi
        return lo[4] <= r <= hi[4]

    def visit(plan, phase):
        nonlocal x
        for k, (q, _) in enumerate(order_nearest(arm.q() + F(), plan)):
            watch.text = [f"{phase}: pose {k + 1}/{len(plan)}, {len(views)} views kept"]
            if x is not None:  # show where the current fit expects the corners
                Kf, dist = lens_of(x, K0)
                R, t, off, mt, mR = unpack(x[:N_PARAMS])
                watch.fit_uv = project(Kf, R, t, world.kin.points(q, world.tags[TAG].corners(), off, mt, mR),
                                       dist)[0]
            try:
                # Every pose approached from the same side - 0.05 rad below on
                # lift, elbow, wrist flex and roll, then up - so each joint's
                # 0.2-0.6 deg hysteresis (hw.actuator_verify, 12 V) is the
                # same in every view; approached one way they repeat to a tick.
                qc = command(q)
                cur["label"] = f"{phase} {k + 1} move"
                gap, who = clearance.path_min_mm(arm.q(), qc)
                if gap < TABLE_MM:
                    raise RuntimeError(f"refused: the {who} would pass {gap:.0f} mm above the table")
                pre = qc - [0, APPROACH, APPROACH, APPROACH, APPROACH]
                pre[4] = max(pre[4], lo[4])
                arm.move_to(pre, speed=speed)
                arm.move_to(qc, speed=0.2)
            except Exception as e:  # refused by the table check, or a stall: skip the pose
                arm.hold()
                log(f"  {phase} {k + 1}: skipped ({str(e)[:90]})")
                continue
            try:
                settle_watch(phase, k, qc)  # let the paddle stop ringing, and watch every joint do it
            except Oscillating as e:
                # On factory gains a joint can limit-cycle at a pose (the elbow bent back past
                # ~-75 deg, 2026-11-14): skip that pose, stop only if it keeps happening.
                # Under tuned gains any swing still ends the run.
                swings.append(str(e))
                if tuned or len(swings) >= 3:
                    raise
                log(f"  {phase} {k + 1}: skipped - {e}")
                continue
            # The encoders stop within 2 s, but the paddle can still swing in
            # the play after them: look again while the corners still move.
            for _ in range(3):
                q_read = arm.q()
                c, spread, img = watch.grab(n=FRAMES, timeout=4.0)
                q_read = (q_read + arm.q()) / 2
                if c is None or spread <= STILL_PX:
                    break
                time.sleep(1.0)
            live.status(phase=phase, pose=f"{k + 1}/{len(plan)}", views=len(views))
            if c is None:
                log(f"  {phase} {k + 1}: marker not read")
                continue
            if spread > 1.5:
                log(f"  {phase} {k + 1}: corners moving ({spread:.2f} px), dropped")
                continue
            views.append(View(q_read + F(), TAG, c))
            images.append(img)
            log(f"  {phase} {k + 1}: view {len(views)}, corner jitter {spread:.2f} px")
        watch.fit_uv = None

    try:
        log(f"supply {arm.check_supply():.1f} V")
        arm.configure(acceleration=30, torque_limit=350)  # 35%: the arm is on 12 V now
        arm.torque(True)
        if np.abs(arm.q() - arm.fold_path[0]).max() < 0.2:  # folded: unfold first
            log("unfolding")
            watch.text = ["unfolding"]
            arm.unfold()
        # 1. search: is the marker already in view? If not, guess camera
        # places on an arc in front of the arm and, for each, go to a pose
        # (sim-planned, table- and occlusion-checked) that turns the back face
        # straight at it, until the real camera reads the marker.
        c, _, _ = watch.grab()
        q_found = arm.q() + F()
        if c is None:
            from sim.cameras import look_at
            for az in (0, 180, -30, 30, 150, -150, -60, 60, 120, -120, -90, 90):
                pos = np.array([0.9 * np.cos(np.radians(az)), 0.9 * np.sin(np.radians(az)), 0.3])
                Rg = look_at(pos, np.array([0.2, 0.0, 0.15]))
                tg = -Rg @ pos
                try:
                    (qs, _), = plan_poses(world, K0, Rg, tg, 1, rng, tag_ids={TAG}, lo=lo, hi=hi, margin_px=150,
                                          max_view_deg=20, check_view=lambda q, tid: world.unblocked(q, tid, pos),
                                          near=arm.q())
                except RuntimeError:
                    continue
                # As planned, then with the last joint half a turn round: if the
                # paddle is mounted flipped, that is what shows the back face.
                for turn in (0.0, np.pi):
                    flip = turn
                    watch.text = [f"searching: back face turned to a camera guessed at {az:+d} deg"
                                  + (", wrist rolled 180" if turn else "")]
                    log(f"search: facing a camera guessed at {az:+d} deg{', roll +180' if turn else ''} -> "
                        f"{np.round(command(qs), 2)}")
                    try:
                        arm.move_to(command(qs), speed=speed)
                    except Exception as e:
                        arm.hold()
                        log(f"  skipped ({str(e)[:90]})")
                        continue
                    time.sleep(0.6)
                    c, _, _ = watch.grab()
                    if c is not None:
                        break
                if c is not None:
                    q_found = arm.q() + F()
                    # What the camera saw decides it: the fit cannot (a half
                    # turn of the paddle is a roll offset plus a mount shift).
                    log(f"  marker read; paddle taken as {'flipped half a turn from' if flip else 'as in'} the CAD")
                    break
        if c is None:
            raise RuntimeError("the marker was never read: is the arm in the camera's view?")
        R, t = rough_camera(q_found, c, world, K0)
        log(f"rough camera at {np.round(-R.T @ t * 1000).astype(int)} mm (lens guessed f {F_GUESS:.0f} px)")

        # 2. collect in small batches, each planned against the latest fit so
        # every pose shows the marker: the first batch close to where it was
        # found, each later one over a wider range; after each, refit lens +
        # camera + arm. A pose is kept only if the current model puts every
        # corner well inside the frame, the face square-ish to the camera,
        # and nothing of the arm on the line of sight (ray-cast in the sim).
        Kf = K0
        batch, b = 8, 0
        while b * batch < n1 + n2:
            half = min(0.3 + 0.25 * b, 2.0)
            # Centred on the nearest pose inside the working range: the marker can be read
            # first while still folded, outside it, which would leave an empty window.
            qc0 = np.clip(q_found, lo, hi)
            blo, bhi = np.maximum(lo, qc0 - half), np.minimum(hi, qc0 + half)
            # Roll has no stops in the model: its range is checked per pose on
            # the arm's side of the flip (`reachable`).
            blo[4], bhi[4] = q_found[4] - half, q_found[4] + half
            cam_pos = -R.T @ t
            fitted = x

            def check_view(q, tid, fitted=fitted, cam_pos=cam_pos):
                if not reachable(q) or not world.unblocked(q, tid, cam_pos):
                    return False
                if clearance.lowest_mm(command(q))[0] < TABLE_MM:  # paddle kept well off the table
                    return False
                if fitted is None:
                    return True
                Kc, dc = lens_of(fitted, K0)
                Rc, tc, off, mt, mR = unpack(fitted[:N_PARAMS])
                uv = project(Kc, Rc, tc, world.kin.points(q, world.tags[TAG].corners(), off, mt, mR), dc)[0]
                return bool(np.all((uv > 70) & (uv < [1280 - 70, 720 - 70])))

            try:
                plan = plan_poses(world, Kf, R, t, batch, rng, tag_ids={TAG}, lo=blo, hi=bhi, margin_px=70,
                                  max_view_deg=50, check_view=check_view)
            except RuntimeError as e:
                log(f"batch {b + 1}: {e}; widening")
                b += 1
                continue
            visit(plan, f"batch {b + 1}")
            b += 1
            # saved every batch, so a stopped run can still be solved (--refit)
            (out / "views.json").write_text(json.dumps([{"q": v.q.tolist(), "corners": v.corners.tolist()}
                                                        for v in views]))
            if len(views) >= 8:
                watch.text = [f"refitting on {len(views)} views"]
                xs, st = fit(views, world.kin, world.tags, K0, log=lambda s: None, lens=True)
                if st["rms_px"] < 3.0:
                    x = xs
                    Kf, _ = lens_of(x, K0)
                    R, t = unpack(x[:N_PARAMS])[:2]
                log(f"after batch {b}: {len(views)} views, {arm.check_supply(10.3):.1f} V, f {xs[N_PARAMS]:.1f} px, "
                    f"fit {st['rms_px']:.2f} px rms"
                    + ("" if x is xs else " (not used: too loose)"))
    finally:
        watch.text = ["folding"]
        try:
            arm.hold()
            arm.fold()
        finally:
            arm.torque(False)
            for name in tuned:
                set_gains(name, factory)
            np.savez(out / "joints.npz", t=np.array(rec["t"]), ticks=np.array(rec["ticks"]),
                     label=np.array(rec["label"]), cmd_t=np.array(rec["cmd_t"]), cmd=np.array(rec["cmd"]))
            if tuned:
                log("tuned gains reverted to factory; joint log in joints.npz")
    (out / "roll_flip.json").write_text(json.dumps({"roll_flip_rad": flip}))
    (out / "views.json").write_text(json.dumps([{"q": v.q.tolist(), "corners": v.corners.tolist()} for v in views]))
    for k, img in enumerate(images):
        cv2.imwrite(str(out / f"raw{k:02d}.jpg"), img)
    res = solve(views, images, held_frac, seed, out, log, live, watch)
    watch.close()
    return 0 if res else 1


class ArmCam:
    """The full model of the final solve: hw.handeye's (camera 6, joint
    offsets 4, paddle mount 5, lens f/cx/cy/k1/k2) plus

      grav   the lift, elbow and wrist-flex sag under their gravity load,
             deg per N m, from the nominal model's gravity torque at each pose;
      lash   play in those joints that the encoders do not see: a step of
             +/- b deg whose side is the sign of the gravity torque (smoothed
             over 0.05 N m). Fitted ~3 deg on each on 2026-10-22 - far more
             than the 0.2-0.6 deg deadband hw.actuator_verify reads at the
             encoders, so it sits after them (horns, brackets, gear mesh);
      lens3  k3 and the two tangential terms (OpenCV's 5-term model).

    Kept only for what lowers the cross-validated error on real data, not
    only the fit. 72 views, 6-fold CV median: base 9.3 px, +grav 3.8,
    +grav+lash 1.8; lens3, per-joint scale, link lengths, axis tilts,
    encoder harmonics and paddle wobble each changed it by < 0.3 px."""

    def __init__(self, world, terms=("grav", "lash")):
        import mujoco
        from .handeye import N_PARAMS
        self.world, self.terms, self.base = world, terms, N_PARAMS + 5
        self.n = self.base + 3 * ("grav" in terms) + 3 * ("lash" in terms) + 3 * ("lens3" in terms)
        self._m, self._d = world.nominal.model, mujoco.MjData(world.nominal.model)
        self._g: dict[bytes, np.ndarray] = {}

    def gravity(self, q) -> np.ndarray:
        import mujoco
        key = np.asarray(q).tobytes()
        if key not in self._g:
            self._d.qpos[self.world.nominal.qpos_adr] = q
            self._d.qvel[:] = 0
            mujoco.mj_forward(self._m, self._d)
            self._g[key] = self._d.qfrc_bias[self.world.nominal.qpos_adr].copy()
        return self._g[key]

    def parts(self, x):
        from .handeye import N_PARAMS, unpack
        R, t, off, mt, mR = unpack(x[:N_PARAMS])
        f, cx, cy, k1, k2 = x[N_PARAMS:self.base]
        k = self.base
        grav, lash = np.zeros(3), np.zeros(3)
        if "grav" in self.terms:
            grav = np.radians(x[k:k + 3])
            k += 3
        if "lash" in self.terms:
            lash = np.radians(x[k:k + 3])
            k += 3
        k3 = p1 = p2 = 0.0
        if "lens3" in self.terms:
            k3, p1, p2 = x[k:k + 3]
        K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
        return R, t, off, mt, mR, (grav, lash), K, np.array([k1, k2, p1, p2, k3])

    def points(self, x, q) -> np.ndarray:
        R, t, off, mt, mR, (grav, lash), K, dist = self.parts(x)
        qe = np.asarray(q, float) + off
        g = self.gravity(q)[1:4]
        qe[1:4] += grav * g + lash * np.tanh(g / 0.05)
        Rb, pb = self.world.kin.paddle(qe)
        return (self.world.tags[TAG].corners() @ mR.T + mt) @ Rb.T + pb

    def project(self, x, P) -> np.ndarray:
        R, t, off, mt, mR, _, K, dist = self.parts(x)
        rv = cv2.Rodrigues(R)[0]
        return cv2.projectPoints(np.asarray(P, float), rv, t, K, dist)[0].reshape(-1, 2)

    def residuals(self, x, views, prior: float = 0.0) -> np.ndarray:
        r = np.concatenate([(self.project(x, self.points(x, v.q)) - v.corners).ravel() for v in views])
        # A weak pull of the extra terms toward zero (0.02 px per deg): only
        # what the data asks for.
        return np.r_[r, prior * x[self.base:]] if prior else r

    def fit(self, views, x0):
        from scipy.optimize import least_squares
        x = np.r_[x0, np.zeros(self.n - len(x0))]
        s = least_squares(self.residuals, x, args=(views, 0.02), loss="soft_l1", f_scale=2.0, x_scale="jac")
        s = least_squares(self.residuals, s.x, args=(views, 0.02), method="lm", x_scale="jac")
        J, dof = s.jac, max(1, len(s.fun) - len(s.x))
        sigma = np.sqrt(np.diag(np.linalg.pinv(J.T @ J)) * 2 * s.cost / dof)
        return s.x, sigma

    def camera_3d(self, x, views):
        """Camera-alone corners (PnP of the one marker, solved lens) against
        the model's, in the world; and the rays (see hw.handeye.camera_3d)."""
        R, t, off, mt, mR, _, K, dist = self.parts(x)
        loc = self.world.tags[TAG].corners()
        c0 = loc.mean(0)
        e1 = (loc[1] - loc[0]) / np.linalg.norm(loc[1] - loc[0])
        e2 = loc[3] - loc[0]
        e2 -= e2 @ e1 * e1
        e2 /= np.linalg.norm(e2)
        obj = np.c_[(loc - c0) @ e1, (loc - c0) @ e2, np.zeros(4)]
        cam, arm, rays = [], [], []
        for v in views:
            ok, rv, tv = cv2.solvePnP(obj, v.corners.astype(np.float64), K, dist, flags=cv2.SOLVEPNP_IPPE)
            pc = obj @ cv2.Rodrigues(rv)[0].T + tv.ravel()
            cam.append((pc - t) @ R)
            arm.append(self.points(x, v.q))
            ray = R.T @ pc.mean(0)
            rays.append(ray / np.linalg.norm(ray))
        return np.array(cam), np.array(arm), np.array(rays)


def view_err(r) -> np.ndarray:
    r = np.asarray(r).reshape(-1, 4, 2)
    return np.sqrt((r ** 2).sum(-1).mean(-1))


def solve(views, images, held_frac, seed, out: Path, log, live=None, watch=None, terms=("grav", "lash")) -> dict | None:
    from .handeye import LENS_NAMES, N_PARAMS, NominalWorld, fit, gate, split_3d
    world = NominalWorld()
    K0 = np.array([[F_GUESS, 0, 640.0], [0, F_GUESS, 360.0], [0, 0, 1]])
    n = len(views)
    if n < 10:
        log(f"only {n} views: not enough to solve the lens")
        if live:
            live.failed(f"only {n} views")
        return None
    rng = np.random.default_rng(seed)
    held_idx = set(rng.choice(n, max(3, int(round(n * held_frac))), replace=False).tolist())
    for k, v in enumerate(views):
        v.held = k in held_idx
    fv = [v for v in views if not v.held]
    hv = [v for v in views if v.held]
    log(f"solving: {len(fv)} views to fit, {len(hv)} held out; model terms: base + {', '.join(terms) or 'none'}")
    if watch:
        watch.text = [f"solving: {len(fv)} views to fit, {len(hv)} held out"]
    x0, st0 = fit(fv, world.kin, world.tags, K0, log=log, lens=True)
    log(f"  base model: {st0['rms_px']:.3f} px")
    model = ArmCam(world, terms)
    kept = [v for v, k in zip(fv, st0["kept"]) if k]
    x, sigma = model.fit(kept, x0)
    # Gate again under the full model, and refit on what is left.
    per = view_err(model.residuals(x, kept))
    ok = per <= gate(per)
    if not ok.all():
        log(f"  dropped {int((~ok).sum())} more views under the full model "
            f"({', '.join(f'{e:.1f}' for e in per[~ok])} px)")
        kept = [v for v, k in zip(kept, ok) if k]
        x, sigma = model.fit(kept, x)
    per = view_err(model.residuals(x, kept))
    rms = float(np.sqrt(np.mean(per ** 2)))
    held_per = view_err(model.residuals(x, hv)) if hv else np.zeros(0)
    held_bad = held_per > gate(per)
    hv_ok = [v for v, b in zip(hv, held_bad) if not b]
    held_rms = float(np.sqrt(np.mean(held_per[~held_bad] ** 2))) if hv_ok else None
    R, t, off, mt, mR, (grav, lash), K, dist = model.parts(x)
    f = x[N_PARAMS]
    sig = dict(zip(LENS_NAMES, sigma[N_PARAMS:N_PARAMS + 5]))
    c3h = split_3d(*model.camera_3d(x, hv_ok)) if hv_ok else None
    c3f = split_3d(*model.camera_3d(x, kept))
    cam_pos = -R.T @ t
    # The model's own lateral error at the marker: a pixel there is Z/f mm.
    depth = np.array([(model.points(x, v.q).mean(0) - cam_pos) @ R[2] for v in hv_ok]) if hv_ok else np.zeros(0)
    names = ["shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
    res = {
        "views": n, "views_fit": len(kept), "views_held": len(hv), "views_dropped": len(fv) - len(kept),
        "terms": list(terms),
        "lens": {"K": K.tolist(), "dist_k1_k2_p1_p2_k3": dist.tolist(),
                 "sigma": dict(zip(LENS_NAMES, map(float, sig.values()))),
                 "hfov_deg": float(np.degrees(2 * np.arctan(640 / f))),
                 "vfov_deg": float(np.degrees(2 * np.arctan(360 / f)))},
        "camera": {"R": R.tolist(), "t": t.tolist(), "position_m": cam_pos.tolist()},
        "joint_offset_deg": dict(zip(names, map(float, np.degrees(off[[1, 2, 3, 4]])))),
        "gravity_sag_deg_per_Nm": dict(zip(names[:3], map(float, np.degrees(grav)))),
        "hidden_backlash_deg": dict(zip(names[:3], map(float, np.degrees(lash)))),
        "mount_shift_mm": (mt * 1000).tolist(),
        "mount_tilt_deg": float(np.degrees(np.arccos(np.clip((np.trace(mR) - 1) / 2, -1, 1)))),
        "reproj_base_px": st0["rms_px"],
        "reproj_rms_px": rms, "reproj_per_image_px": per.tolist(),
        "held_reproj_rms_px": held_rms, "held_reproj_per_image_px": held_per.tolist(),
        "held_rejected": int(held_bad.sum()),
        "held_lateral_mm": float(held_rms * np.mean(depth) / f * 1000) if hv_ok else None,
        "marker_distance_m": float(np.mean(depth)) if hv_ok else None,
        "camera_vs_arm_3d_held": c3h, "camera_vs_arm_3d_fit": c3f,
        "x": x.tolist(),  # the whole parameter vector, for ArmCam(terms) - what hw.ball_hover loads
    }
    (out / "results.json").write_text(json.dumps(res, indent=2) + "\n")

    log("")
    log(f"lens     f {f:.1f} px (1-sigma {sig['f']:.1f}) = {res['lens']['hfov_deg']:.1f} x "
        f"{res['lens']['vfov_deg']:.1f} deg field; centre ({K[0, 2]:.1f}, {K[1, 2]:.1f}) "
        f"(1-sigma {sig['cx']:.1f}, {sig['cy']:.1f}); dist {np.round(dist, 4)}")
    log(f"camera   at {np.round(cam_pos * 1000).astype(int)} mm in the arm's frame")
    log("offsets  " + ", ".join(f"{k} {v:+.2f}" for k, v in res["joint_offset_deg"].items()) + " deg")
    log("sag      " + ", ".join(f"{k} {v:+.2f}" for k, v in res["gravity_sag_deg_per_Nm"].items()) + " deg per N m")
    log("backlash " + ", ".join(f"{k} {v:+.2f}" for k, v in res["hidden_backlash_deg"].items()) + " deg (side set by gravity)")
    log(f"mount    shift {np.round(mt * 1000, 2)} mm, tilt {res['mount_tilt_deg']:.2f} deg")
    log(f"reprojection  fit {rms:.3f} px rms over {len(kept)} views (base model {st0['rms_px']:.3f}); held-out "
        f"{held_rms if hv_ok else float('nan'):.3f} px rms ({res['held_rejected']} of {len(hv)} rejected)")
    if hv_ok:
        log(f"  = {res['held_lateral_mm']:.2f} mm sideways at the marker ({res['marker_distance_m']:.2f} m away)")
    if c3h:
        log(f"3D (camera alone vs arm), held out: {c3h['rmse_mm']:.2f} mm rms (depth {c3h['depth_rmse_mm']:.2f}, "
            f"sideways {c3h['sideways_rmse_mm']:.2f}, max {c3h['max_mm']:.2f})")
    log(f"3D (camera alone vs arm), fit views: {c3f['rmse_mm']:.2f} mm rms (depth {c3f['depth_rmse_mm']:.2f}, "
        f"sideways {c3f['sideways_rmse_mm']:.2f})")
    log("per image (px): " + " ".join(f"{e:.2f}" for e in per))

    # Overlays: detected (green) against the fit (magenta), fit and held-out.
    tiles = []
    for v, img in zip(views, images if images else [None] * n):
        if img is None:
            continue
        uv = model.project(x, model.points(x, v.q))
        e = float(np.sqrt(((uv - v.corners) ** 2).sum(-1).mean()))
        tile = draw(img, v.corners, [f"{'HELD OUT' if v.held else 'fit'}  {e:.2f} px"], uv)
        c = v.corners.mean(0).astype(int)
        x0_, y0_ = np.clip(c[0] - 160, 0, 1280 - 320), np.clip(c[1] - 120, 0, 720 - 240)
        crop = tile[y0_:y0_ + 240, x0_:x0_ + 320].copy()
        cv2.putText(crop, f"{'held' if v.held else 'fit'} {e:.2f}px", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(crop)
    if tiles:
        cols = 6
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        mosaic = np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])
        cv2.imwrite(str(out / "views.jpg"), mosaic)
        if live:
            small = cv2.resize(mosaic, (1280, int(mosaic.shape[0] * 1280 / mosaic.shape[1])))
            live.frame(small, force=True)
    if live:
        for k, e in enumerate(per):
            live.point("fit view reprojection (px)", k, float(e))
        for k, e in enumerate(held_per):
            live.point("held-out view reprojection (px)", k, float(e))
        live.done(f_px=round(float(f), 1), hfov_deg=round(res["lens"]["hfov_deg"], 1),
                  reproj_fit_px=round(rms, 3), reproj_held_px=round(held_rms, 3) if hv_ok else None,
                  rmse_3d_held_mm=round(c3h["rmse_mm"], 2) if c3h else None,
                  depth_3d_held_mm=round(c3h["depth_rmse_mm"], 2) if c3h else None,
                  sideways_3d_held_mm=round(c3h["sideways_rmse_mm"], 2) if c3h else None,
                  views=n)
    log(f"wrote {out}")
    return res


class Oscillating(RuntimeError):
    pass


def refit(run: Path, held_frac: float, seed: int) -> int:
    from lab.live import Live
    from .handeye import View
    d = json.loads((run / "views.json").read_text())
    views = [View(np.array(v["q"]), TAG, np.array(v["corners"])) for v in d]
    images = [cv2.imread(str(run / f"raw{k:02d}.jpg")) for k in range(len(views))]
    live = Live("stag_cal_refit", f"STag camera calibration · refit {run.name}", "", kind="calibration")
    return 0 if solve(views, images, held_frac, seed, run, print, live) else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--preview", action="store_true", help="stream detections only; the arm is not touched")
    p.add_argument("--seconds", type=float, default=0, help="preview length (0 = until stopped)")
    p.add_argument("--round1", type=int, default=40, help="poses in the first half (batches of 8)")
    p.add_argument("--round2", type=int, default=40, help="poses in the second half")
    p.add_argument("--held", type=float, default=0.25, help="fraction of views held out of the fit")
    p.add_argument("--speed", type=float, default=0.5, help="rad/s on the slowest joint")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--refit", type=Path, help="solve again from a run's saved views")
    p.add_argument("--camera", default=CAMERA, help="the camera's macOS device name")
    p.add_argument("--fps", type=int, default=FPS, help="camera frame rate (30, 60, 80, 120, ...; 1280x720)")
    p.add_argument("--paddle-roll", type=float, default=PADDLE_ROLL, help="paddle roll on the wrist vs the CAD, deg")
    p.add_argument("--f-guess", type=float, default=F_GUESS, help="first guess at the focal length, px at 1280x720")
    p.add_argument("--gains", default=None, help="run under a pid_tune best.json (reverted to factory after)")
    p.add_argument("--osc-ticks", type=int, default=OSC_TICKS, help="stop if a settled joint swings past this")
    a = p.parse_args(argv)
    globals().update(CAMERA=a.camera, FPS=a.fps, F_GUESS=a.f_guess, PADDLE_ROLL=a.paddle_roll,
                     GAINS_FILE=a.gains, OSC_TICKS=a.osc_ticks)
    if a.preview:
        return preview(a.seconds)
    if a.refit:
        return refit(a.refit, a.held, a.seed)
    return run(a.round1, a.round2, a.held, a.seed, a.speed, OUT / time.strftime("%Y%m%d_%H%M%S"))


if __name__ == "__main__":
    raise SystemExit(main())
