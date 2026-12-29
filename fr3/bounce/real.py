"""The bounce policy on the real FR3: both cameras find the ball, the policy's own controller plans, the arm hits.

    .venv/bin/python -m fr3.bounce.real --shadow --seconds 60                          # sees and decides; sends nothing
    .venv/bin/python -m fr3.bounce.real --shadow --home --confirm "at the e-stop"      # first glide to the bounce home
    .venv/bin/python -m fr3.bounce.real --go --confirm "at the e-stop" --seconds 30    # LIVE: the arm moves

    .venv/bin/python -m fr3.bounce.real --policy fr3-bounce8 --shadow --seconds 30               # Bounce 8, sends nothing
    .venv/bin/python -m fr3.bounce.real --policy fr3-bounce8 --go --max-hits 0 --confirm ...      # LIVE: one toss, no hit

Bounce 8 on (the policy brings its own clamper, fr3/bounce/leadclamp.py): every target is clamped before it is sent or
logged (120 deg/s, 1500 deg/s^2, base still, 10 in floor + 5 mm, soft walls), the way home at the end included, and
--go is refused without a passing keep-out gate for the deploy.py it has now. --max-hits n: ease to level after n hits
(0: toss only) and end. The 100 Hz loop runs on a fixed clock: until 2026-12-15 it slept after its work (11.4 ms a tick).

Run from tmux (camera permission) with fr3.cams.stream stopped (one process per camera).

What it does, in order (the policy's own phases, fr3/bounce/core.py):
  SETTLE  glide to the bounce home [0, -140, -80, 40, 90, 90] deg (racket turned, j6 +90)
  CENTER  lean the paddle (at most 6 deg) so a ball resting on it rolls to the middle; once it has stayed within 2 cm
          and barely moved for 0.4 s, the network picks the toss
  LAUNCH  a small toss (4 cm), braking harder than gravity so the ball flies on
  RALLY   meet every descent; the network nudges each hit once per bounce. A ball lying still again -> CENTER.

Seeing (one thread per camera, every frame): the ball network looks first near where the filter expects the ball,
else in the column above the paddle (the blade's outline from the face to 70 cm up), never in the rest of the room;
its centre is then refined from the ball's own pixels (fr3.cams.ball_agree.refine: in dim light the network's centre
slides to the edge). Undistorted centre and size go to the controller, dated when the picture was taken (Dater:
the camera's own clock, 2026-12-19; before, arrival minus ARRIVAL), in arrival order, as the sim feeds it.

Moving (--go only):
  - before: a straight joint path to the bounce home, checked in sim, at 10 deg/s (fr3.balance.real.move_home)
  - streaming: the client's limiter at VEL deg/s and ACC deg/s^2, each joint inside home +- ROOM (from the sim:
    the widest a try used, plus a margin); a target outside is refused by the client, not clipped by us
  - stops on: the time, the ball gone LOST_S after it was seen, no ball within WAIT_S, a controller fault or e-stop,
    three ticks in a row over the 10 ms budget, Ctrl-C. Then it eases back to the bounce home and leaves servo mode.

Records everything (fr3/RULES.md, "Every policy ships with its debugger") in out/fr3/bounce/real/<time>-<mode>/:
frames, ticks, hits, decisions (fr3.bounce.debuglog.Recorder, unchanged), pictures/ (the raw pictures each network
decision was made from, and one in PIC_EVERY of the rest; dropped and counted when the writer falls behind), and
summary.json. Every run gets a line in fr3/policies/<id>/runs.jsonl.
    .venv/bin/python -m fr3.bounce.debuglog out/fr3/bounce/real/<run>      the report

--endless (2026-12-20, the dashboard's Longest bounce page): no time limit; ends when the ball is lost, on a fault, or by
hand. Keeps nothing that grows, counts every hit (longest.Tally) and records no camera pictures: the replay is drawn from the
log, with what the policy expected of every hit in contacts.jsonl (arcs.py).
"""

from __future__ import annotations

import argparse
import gc
import json
import queue
import resource
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from fr3.dash import paths

from .hitspot import HitBoard
from .longest import Tally

POLICY = "fr3-bounce-stereo-1"
HOST = "192.168.57.2"
PORTS = {"xmlrpc": 20003, "cnde": 20005, "udp": 20007, "tcp": 8080}
TICK = 0.010
ARRIVAL = 0.024  # s from exposure to arrival (fr3-camera-checks)
VEL, ACC = 180.0, 4000.0  # deg/s, deg/s^2 (the sim's middle; the FR3's own joint limit is 180 deg/s)
ROOM_DEG = (12.0, 25.0, 30.0, 30.0, 25.0, 25.0)  # each joint at most this far from the bounce home (see --room); a card's
# deploy.room_deg overrides it (Bounce 5 at the balance home: 20/35, sim 2026-12-09 lost no hits to it, the old box a third)
LOST_S = 2.0  # s without the ball in either camera, after it was seen: the run ends
WAIT_S = 120.0  # s to wait for the first ball
TRACK_DEG = 20.0  # commanded minus measured. The arm answers ~80 ms late: the sim (that delay modelled) trails by 7-10 deg
# in a toss and 13-17 deg in hard hits; 8 deg stopped the first live toss (2026-12-06 22:13). The ROOM box still holds.
TOSS_GRACE_S = 2.0  # s a toss under way may run past --seconds
LATE_S = 0.15  # s of over-budget ticks in a row that stop the run. 3 ticks stopped the first live toss mid-swing, the ball
# still on the paddle (83 ms, 2026-12-16 10:37); 20-90 ms freezes mid-toss give the arm no fault and no jump (stall test)
PIC_EVERY = 4
KEEP_N = 100_000  # timings kept for the end's summary (20 min of them): a run may last hours
HANDS_S = 5.0  # s the ball must have been on the paddle before Bounce 8 tosses it: time to take your hand away
OVER_S = 4.0  # s a finished test (phase "soft") holds level before the run ends
# Too dim to bounce (2026-12-20 22:34, 22:36: 3 and 7 hits, in a dark room at exposure 400): the ball resting on the paddle
# jittered 0.80-1.87 px frame to frame in a camera; every good run 0.13-0.72 px (the 31-hit night run of 12-18: 0.52 / 0.72).
# Measured over the last REST_S s before the toss; over JITTER_PX in either camera, the arm eases to level, no toss.
JITTER_PX, REST_S = 0.75, 1.0
LOW = 0.15  # the network's second, less sure pass (B at the bounce home, 5 ms: 28% found at 0.3)
OUT = paths.ROOT / "out" / "fr3" / "bounce" / "real"
COLUMN, H, W = 0.70, 720, 1280
# Exposure, set on both cameras before they open (uvcctl units ~12.5 us; gain at its 190 maximum). Smear is exposure x
# speed: at 10 ms a ball at 3 m/s is a 30 mm streak. Evening sweep 2026-12-06, ball on the paddle, this finder from
# scratch every frame: found 100% at 10, 7.5, 5 and 3.75 ms on both cameras, 0% at 2.5 ms (too dark). 5 ms halves the
# smear and keeps the ball 45-54 levels above its surroundings (30 at 3.75 ms on B). In daylight go shorter.
EXPOSURE, GAIN = 400, 190
# Picked from the light before every run (2026-12-21; until then always 400, too dim with only the ceiling lights on): the
# shortest step at which both pictures' median grey reaches LIGHT, the same for both cameras so their sightings share a
# time. Daylight runs at 400: 70-145. Not over 700 (8.75 ms): the longest with good real rallies (31 and 34 hits, 12-18 night).
STEPS, LIGHT = (400, 500, 600, 700), 60.0
UVCCTL = paths.ROOT / "out" / "fr3" / "cams" / "bin" / "uvcctl"


def set_exposure(uid: str, setting: int = EXPOSURE, gain: int = GAIN):
    """Fixed exposure on one camera, by its unique id (the USB location is the id's front: 0x124100032e45234 ->
    0x01241000). The camera must not be open. Persists through reopening, probably not through a replug."""
    import subprocess
    loc = "0x%08x" % int(uid[:-8], 16)
    r = subprocess.run([str(UVCCTL), loc, "manual", str(int(setting)), str(int(gain))], capture_output=True, text=True, timeout=10)
    if r.returncode:
        raise SystemExit(f"could not set exposure on {uid} ({loc}): {r.stderr.strip() or r.stdout.strip()}")


# -- the cameras as calibrated --------------------------------------------------------------------------------------

class Lens:
    """One calibrated camera: distorted lens for pictures, the pinhole it becomes for the controller."""

    def __init__(self, label, rec):
        from scipy.spatial.transform import Rotation
        L, c = rec["lens"], rec["result"]["camera_in_base"]
        self.label, self.uid = label, rec["settings"].get("camera_id")
        self.lens = np.array([L["f_px"], L["cx"], L["cy"], L["k1"], L.get("k2", 0.0)])
        self.T_bc = np.eye(4)
        self.T_bc[:3, :3], self.T_bc[:3, 3] = Rotation.from_quat(c["quat_xyzw"]).as_matrix(), c["position_m"]
        self.T_cb = np.linalg.inv(self.T_bc)

    def pinhole(self):
        from . import core
        f, cx, cy = self.lens[:3]
        return core.Camera(f, cx, cy, self.T_bc[:3, :3], self.T_bc[:3, 3])

    def project(self, P):
        from fr3.cams.calibrate import project
        P = np.atleast_2d(P)
        return project(self.lens, (self.T_cb[:3, :3] @ P.T).T + self.T_cb[:3, 3])

    def to_controller(self, z):
        """(u, v, r) distorted -> (u, v, r) undistorted. The size is from the ball's area (refine), so it is scaled by
        the lens's local stretch across and down together (near B's edge they differ by 12%)."""
        from fr3.cams.calibrate import undistort
        u, v, r = z
        a, b, c = undistort(self.lens, np.array([[u, v], [u + r, v], [u, v + r]], float))
        return float(a[0]), float(a[1]), float(np.sqrt(np.linalg.norm(b - a) * np.linalg.norm(c - a)))


def newest_pair():
    """(session, {label: record}) of the newest passing two-camera calibration."""
    from fr3.cams.ball_agree import newest_stereo
    s, recs = newest_stereo()
    if not all((r.get("result") or {}).get("pass") for r in recs.values()):
        raise SystemExit(f"two-camera calibration {s} did not pass: run fr3.cams.stereo_calib")
    return s, recs


# -- seeing -------------------------------------------------------------------------------------------------------------

def column(lens: Lens, F):
    """(mask, box): where the ball can be in this camera's picture: the blade (and 5 cm) from the face to COLUMN up."""
    from .core import BALL_R, BLADE_R
    a = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    R = BLADE_R + 0.05
    pts = []
    for h in (0.0, 0.15, 0.3, 0.5, COLUMN):
        loc = np.c_[R * np.cos(a), R * np.sin(a), np.full(a.size, BALL_R + h), np.ones(a.size)]
        pts.append(lens.project((F @ loc.T).T[:, :3]))
    hull = cv2.convexHull(np.round(np.clip(np.concatenate(pts), -5000, 5000)).astype(np.int32))
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [hull], 1)
    x0, y0 = np.maximum(hull.reshape(-1, 2).min(0) - 2, 0)
    x1, y1 = np.minimum(hull.reshape(-1, 2).max(0) + 3, [W, H])
    return m.astype(bool), (int(x0), int(y0), int(x1), int(y1))


class Still:
    """Paints grey what has not moved since `pics` were taken, round the column. By night the wooden chair behind the paddle
    shines the ball's own orange: Camera A missed the ball in front of it, or put its centre up to 15 px toward the chair,
    and rallies ended after 3-7 hits (2026-12-20, 12-21). On those saved pictures A was within 5 px of the ball's path in
    15 of 42 without this and 35 of 42 with it; two good night runs and a day run came out as before. If the light
    changes, less is painted out, and the picture is again the one it was."""
    DIFF, ROOM = 14, 40  # levels in any colour that count as moved; px round the column

    def __init__(self, pics):
        self.bg = np.median(np.stack(pics), 0).astype(np.uint8)
        self.t = 0.0

    def __call__(self, img, box):
        x0, y0, x1, y1 = max(box[0] - self.ROOM, 0), max(box[1] - self.ROOM, 0), min(box[2] + self.ROOM, W), min(box[3] + self.ROOM, H)
        a = img[y0:y1, x0:x1]
        if not a.size:
            return img
        same = cv2.inRange(cv2.absdiff(a, self.bg[y0:y1, x0:x1]), (0, 0, 0), (self.DIFF,) * 3)
        moved = cv2.morphologyEx(cv2.bitwise_not(same), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        part = np.full_like(a, int(np.mean(cv2.mean(a)[:3])))
        cv2.copyTo(a, cv2.dilate(moved, np.ones((7, 7), np.uint8)), part)
        out = img.copy()
        out[y0:y1, x0:x1] = part
        self.moved, self.at = moved, (x0, y0, x1, y1)
        return out

    EVERY, STEP, CLEAR = 0.1, 2, 45  # s between refreshes; levels a refresh moves; px round the ball left alone

    def refresh(self, img, balls, now=None):
        """The background follows the room, 2 levels every 0.1 s, but not round the ball (`balls`: where it is or is expected).
        An arm reaching in while the first pictures were taken stayed in it as a smear beside the chair: Camera A lost the
        ball there, 20% of the flight (2026-12-21 18:49, 146 hits). And a long run's light changes."""
        now = time.monotonic() if now is None else now
        if now - self.t < self.EVERY:
            return
        self.t = now
        x0, y0, x1, y1 = self.at
        a, bg = img[y0:y1, x0:x1], self.bg[y0:y1, x0:x1]
        new = cv2.add(bg, np.minimum(cv2.subtract(a, bg), self.STEP))
        new = cv2.subtract(new, np.minimum(cv2.subtract(bg, a), self.STEP))
        free = np.full(a.shape[:2], 255, np.uint8)
        for b in balls:
            if b is not None and abs(b[0]) < 5000 and abs(b[1]) < 5000:
                cv2.circle(free, (int(b[0]) - x0, int(b[1]) - y0), self.CLEAR, 0, -1)
        cv2.copyTo(new, free, bg)

    YELLOW, SIZE, ROUND = 137, (8.0, 19.0), 0.6  # Lab b (ball 140-155, red paddle ~131, grey 128); px radius; share of its circle

    def ball(self, img, mask):
        """(u, v, r) of the roundest ball-sized yellow thing that moved, or None: for the last picture painted. By lamp light
        the ball is peach and the network missed it even alone on grey (2026-12-21 18:10: Camera A saw 26% of the flight)."""
        x0, y0, x1, y1 = self.at
        lab = cv2.cvtColor(cv2.GaussianBlur(img[y0:y1, x0:x1], (3, 3), 0), cv2.COLOR_BGR2LAB)
        m = ((lab[..., 2] >= self.YELLOW) & (self.moved > 0) & mask[y0:y1, x0:x1]).astype(np.uint8)
        m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        best = None
        for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            (u, v), r = cv2.minEnclosingCircle(c)
            fill = cv2.contourArea(c) / (np.pi * r * r + 1e-9)
            if self.SIZE[0] <= r <= self.SIZE[1] and fill >= self.ROUND and (best is None or fill > best[0]):
                best = fill, (float(u + x0), float(v + y0), float(r))
        return None if best is None else best[1]


def background(cams, n=10, secs=2.0) -> list:
    """A Still per camera from its next `n` pictures (the arm at home, before the ball)."""
    got, last, end = [[] for _ in cams], [None] * len(cams), time.monotonic() + secs
    while min(map(len, got)) < n and time.monotonic() < end:
        for k, c in enumerate(cams):
            t, img = c.latest()
            if img is not None and t != last[k] and len(got[k]) < n:
                got[k].append(img.copy())
                last[k] = t
        time.sleep(0.002)
    return [Still(g) if g else None for g in got]


class Eye:
    """One camera's finder: window near the expected place, else the column; centre refined. find(img, F, pred)."""

    def __init__(self, lens: Lens, finder=None):
        from fr3.cams.ball_agree import brighten
        from fr3.cams.flight import best_finder
        self.lens, self.brighten = lens, brighten
        self.f = finder or best_finder()
        self.last, self.miss, self.region_F, self.region = None, 99, None, None
        self.bright = None, None  # the last picture and itself brightened
        self.still = None  # Still: a dim run's background, painted out first

    def find(self, img, F, pred=None):
        if self.still is None:
            return self._find(img, F, pred)
        from fr3.cams.ball_agree import centre_by_colour
        self._look(F)
        was = self.last, self.miss
        painted = self.still(img, self.region[1])

        def shape():  # the network does not know it: the round yellow thing that moved, its centre by colour as for the others
            z = self.still.ball(img, self.region[0])
            return None if z is None else centre_by_colour(painted, z) or z
        best = self.REACH, None
        # sure network, shape, unsure network (a round bit of the arm's tag can pass for one), then the picture as it is
        for look in (lambda: self._find(painted, F, pred, unsure=False), shape, lambda: self._find(painted, F, pred), lambda: self._find(img, F, pred)):
            self.last, self.miss = was
            z = look()
            if z is None:
                continue
            off = 0.0 if was[0] is None or was[1] >= 4 else float(np.hypot(z[0] - was[0][0], z[1] - was[0][1])) / (was[1] + 1)
            if off < best[0]:
                best = off, z
            if off <= self.CLOSE or (pred is not None and off <= self.REACH and np.hypot(z[0] - pred[0], z[1] - pred[1]) <= self.CLOSE):
                best = off, z  # close to where it was, or to where the filter expects it in flight
                break
        z = best[1]  # none close to the last sighting: the closest (a fast ball: they all agree)
        self.last, self.miss = (was[0], was[1] + 1) if z is None else (z, 0)
        self.still.refresh(img, (z, pred, was[0] if z is None else None))
        return z

    CLOSE = 12.0  # px: as far as this, no second opinion (one stray ~32 px off stopped the 18:43 run)
    REACH = 60.0  # px from one picture to the next: over 4 m/s at the paddle (stray sightings 2026-12-21 18:42 were further)

    def _look(self, F):
        if self.region_F is None or np.abs(F - self.region_F).max() > 0.004:
            self.region, self.region_F = column(self.lens, F), F.copy()

    def _find(self, img, F, pred=None, unsure=True):
        from fr3.cams.ball_agree import centre_by_colour, refine
        self._look(F)
        mask, box = self.region
        if self.bright[0] is not img:  # the network keeps its answer for the same picture: looking again costs nothing
            self.bright = img, self.brighten(img)
        im = self.bright[1]
        z = None
        if pred is None and self.last is not None and self.miss < 4:
            pred = self.last[:2]
        if pred is not None and 0 <= pred[0] < W and 0 <= pred[1] < H:
            r = self.last[2] if self.last is not None else 12.0
            z = self.f.window(im, pred, r, speed=300.0, region=mask)
        if z is None:
            z = self.f.search(im, mask, box)
        low = False
        if z is None and unsure and hasattr(self.f, "_answer"):  # a less sure answer, same network pass, only above the paddle
            z, low = self.f._answer(self.f.heat(im), self.f._cells(mask), LOW), True
        if z is not None:
            zr = centre_by_colour(img, z[:3])
            if zr is None:
                zr = refine(img, tuple(z[:3]))
                if zr is not None and zr[2] > 1.6 * max(float(z[2]), 11.0):  # far too big: a hand or the chair came with it
                    zr = None
                if zr is not None and self.still is not None:  # the guess was off the ball, this is on it but ~5 px from its
                    zr = centre_by_colour(img, zr) or zr  # centre: colour again from here (it shook a resting ball 1.45 px, 2026-12-21)
            if zr is None and low:
                z = None  # an unsure answer counts only if the ball's own pixels confirm it
            else:
                z = zr if zr is not None else tuple(float(v) for v in z[:3])
            self.last, self.miss = z, 0
        else:
            self.miss += 1
        return z


class Dater:
    """When a picture was taken. The Mac now and then hands both cameras' pictures over up to 110 ms late; dated by
    arrival, the ball was then up to 87 ms away from where it was, the filter lost it, and a 210-hit rally ended
    (2026-12-19). So: the camera's own time (pts, same clock), plus the usual wait from it to arrival, minus ARRIVAL: a
    picture that arrives on time is dated as before. A camera without usable pts is dated by arrival.
    The usual wait is measured again every AGAIN pictures (5 s) and followed by at most STEP: over hours the two clocks
    could drift apart (2026-12-20). A late burst is a few pictures: the median does not see it."""
    FEW, SANE, AGAIN, STEP = 30, 0.5, 400, 0.0005

    def __init__(self, cam):
        self.cam, self.wait, self.waits, self.late = cam, None, [], 0.0

    def __call__(self, ta):
        pts = getattr(self.cam, "last_pts", None)
        if pts is None:
            return ta - ARRIVAL
        d = ta - pts
        if self.wait is None:
            self.waits.append(d)
            if len(self.waits) < self.FEW:
                return ta - ARRIVAL
            self.wait, self.waits = float(np.median(self.waits)), []
        if not abs(d - self.wait) < self.SANE:  # not this clock, or nonsense
            return ta - ARRIVAL
        self.late = max(self.late, d - self.wait)
        self.waits.append(d)
        if len(self.waits) >= self.AGAIN:
            self.wait += float(np.clip(np.median(self.waits) - self.wait, -self.STEP, self.STEP))
            self.waits = []
        return pts + self.wait - ARRIVAL


class Seeing:
    """A thread per camera: each new picture -> found ball -> a queue of (t_taken, cam, z, t_arrived, ms)."""

    def __init__(self, cams, eyes, face_now, pred_now, t0, pics=None):
        self.cams, self.eyes, self.face_now, self.pred_now, self.t0, self.pics = cams, eyes, face_now, pred_now, t0, pics
        self.q = queue.Queue()
        self.stop_ev = threading.Event()
        self.n = [0] * len(cams)
        self.found = [0] * len(cams)
        self.ms = [deque(maxlen=KEEP_N) for _ in cams]
        self.latest = [None] * len(cams)  # (t_taken, img) for the pictures saved at a decision
        self.threads = [threading.Thread(target=self._run, args=(k,), daemon=True) for k in range(len(cams))]

    def start(self):
        for th in self.threads:
            th.start()
        return self

    def _run(self, k):
        last, taken = None, Dater(self.cams[k])
        while not self.stop_ev.is_set():
            ta, img = self.cams[k].latest()
            if ta is None or ta == last:
                time.sleep(0.001)
                continue
            last = ta
            t = taken(ta) - self.t0
            c0 = time.perf_counter()
            z = self.eyes[k].find(img, self.face_now(), self.pred_now(k, t))
            ms = (time.perf_counter() - c0) * 1e3
            self.n[k] += 1
            self.found[k] += z is not None
            self.ms[k].append(ms)
            self.latest[k] = (t, img)
            self.q.put((t, k, z, ta - self.t0, ms))
            if self.pics is not None and self.n[k] % PIC_EVERY == 0:
                self.pics.put(f"c{k}-{self.n[k]:06d}", img)

    def drain(self):
        out = []
        while True:
            try:
                out.append(self.q.get_nowait())
            except queue.Empty:
                return out

    def stop(self):
        self.stop_ev.set()
        for th in self.threads:
            th.join(timeout=1)


class NoPictures:
    """Nothing is packed or written while the arm plays (user, 2026-12-21: no pictures, not even the page's one a second).
    `--pictures` turns them on for one run, to see why it fails."""
    saved = dropped = 0

    def put(self, name, img):
        pass

    def close(self):
        pass


class Pictures:
    """Raw pictures, packed on a background thread and kept in memory (~8 MB/s); close() writes them. Written as they came
    (50 files a second into the project), the Mac's file watchers took 2.5 cores and the loop stalled 47 ms in the middle
    of the first live toss (2026-12-16 10:37). When packing falls behind, pictures are dropped and counted."""
    MAX_BYTES = 1_500_000_000

    def __init__(self, folder: Path, size=60):
        self.kept, self.bytes = [], 0
        self.dir = Path(folder)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.q, self.dropped, self.saved = queue.Queue(size), 0, 0
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def put(self, name, img):
        try:
            self.q.put_nowait((name, img))
        except queue.Full:
            self.dropped += 1

    def _run(self):
        while True:
            it = self.q.get()
            if it is None:
                return
            if self.bytes > self.MAX_BYTES:
                self.dropped += 1
                continue
            jpg = cv2.imencode(".jpg", it[1], [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
            self.kept.append((it[0], jpg))
            self.bytes += len(jpg)

    def close(self):
        self.q.put(None)
        self.th.join(timeout=10)
        for name, jpg in self.kept:
            (self.dir / f"{name}.jpg").write_bytes(jpg)
            self.saved += 1
        self.kept = []


def first_in_line(period=0.010, work=0.005) -> int:
    """Every thread of this process ahead of all ordinary programs: macOS's real-time class (what audio uses; no
    password needed), and Python handing over between its threads within 0.5 ms instead of 5. All of them, since the loop
    also waits for whichever thread holds Python's lock. Three live tosses stalled in the first pump while the cameras'
    own process stalled too (2026-12-16). Returns how many threads took it."""
    sys.setswitchinterval(0.0005)
    if sys.platform != "darwin":
        return 0
    import ctypes
    try:
        lib = ctypes.CDLL(None)
        tb = (ctypes.c_uint32 * 2)()
        lib.mach_timebase_info(tb)
        ticks = lambda sec: int(sec * 1e9 * tb[1] / tb[0])
        task = ctypes.c_uint32.in_dll(lib, "mach_task_self_")
        threads, n = ctypes.POINTER(ctypes.c_uint32)(), ctypes.c_uint32()
        if lib.task_threads(task, ctypes.byref(threads), ctypes.byref(n)):
            return 0
        pol = (ctypes.c_uint32 * 4)(ticks(period), ticks(work), ticks(period), 1)
        return sum(lib.thread_policy_set(threads[i], 2, pol, 4) == 0 for i in range(n.value))  # 2: time constraint
    except Exception:  # noqa: BLE001 - only a help
        return 0


def cut_off(raw) -> bool:
    """A frame that arrived broken: NV12 rows near the bottom all zero (the rest of the picture never came over USB)."""
    h = raw.shape[0] * 2 // 3
    return bool(raw[h - 120:h:40].max() < 20 and raw[-20, ::16].max() < 60)


def pick_exposure(cams, set_, wait_s=0.4) -> dict:
    """Climb STEPS until the darker camera's median grey reaches LIGHT -> {"exposure", "grey": per camera}. The cameras
    are open and at STEPS[0]; set_(k, step) sets camera k."""
    for e in STEPS:
        if e != STEPS[0]:
            for k in range(len(cams)):
                set_(k, e)
        time.sleep(wait_s)  # a new exposure shows within about 5 frames
        grey = [float(np.median(c.latest()[1][::4, ::4].mean(axis=2))) for c in cams]
        if min(grey) >= LIGHT:
            break
    return {"exposure": e, "grey": [round(g) for g in grey]}


def cut_share(cams, secs=3.0) -> list[float]:
    """Share of each camera's frames that arrive cut off (Camera B through two hubs, 2026-12-15: 70%)."""
    seen, last = [[] for _ in cams], [None] * len(cams)
    end = time.monotonic() + secs
    while time.monotonic() < end:
        for k, c in enumerate(cams):
            with c._lock:
                raw, t = getattr(c, "_raw", None), getattr(c, "_raw_t", None)
            if raw is not None and t != last[k]:
                last[k] = t
                seen[k].append(cut_off(raw))
        time.sleep(0.003)
    return [float(np.mean(s)) if s else 1.0 for s in seen]


class Clock:
    """A fixed beat: tick k is due at start + k x period whatever the work took. A tick missed whole is dropped."""

    def __init__(self, period=TICK, now=time.perf_counter, sleep=time.sleep):
        self.p, self.now, self.sleep, self.next, self.missed = period, now, sleep, None, 0

    def wait(self):
        t = self.now()
        if self.next is None:
            self.next = t
        self.next += self.p
        if t > self.next:
            n = int((t - self.next) / self.p) + 1
            self.missed += n
            self.next += n * self.p
        while (left := self.next - self.now()) > 0:
            self.sleep(left - 0.0004 if left > 0.0005 else 0)


def clamp_into(bot, mod, geo, room_deg):
    """Bounce 8 on: put the policy's own clamper behind its tick(), as the sim does, so what is logged is what is sent.
    Call before the recorder attaches. Returns the clamper, or None for a policy without one."""
    if not hasattr(mod.Bouncer, "make_clamp"):
        return None
    from .sim import room_box
    geo.lock = 0
    c = bot.clamp = mod.Bouncer.make_clamp(geo)
    c.reset(geo.home)
    lo, hi = (np.radians(x) for x in room_box(room_deg))
    raw = bot.tick
    bot.tick = lambda t, q: c(np.clip(raw(t, q), geo.home - lo, geo.home + hi))
    return c


def gate_why(pid, card) -> str:
    """Why this policy may not drive the arm (RULES.md, Keep-out 4), or ''."""
    from .safety import deploy_sha
    ko = (card.get("deploy") or {}).get("keepout") or {}
    if not ko.get("passed") or ko.get("guard_ends") != 0:
        return f"no passing keep-out gate: python -m fr3.bounce.safety {pid}"
    return "" if ko.get("deploy_sha256") == deploy_sha(pid) else "deploy.py changed since its keep-out gate"


# -- one run ------------------------------------------------------------------------------------------------------------

class Apart:
    """Cameras, finder and pictures in a process of their own; stands in for Seeing. In one process they and the arm's
    loop took turns at Python's lock: steps that need 1-2 ms took 4-27 ms in a swing, and two live tosses stalled
    (2026-12-16). What the finder needs goes over in shared memory (paddle pose, ball in flight); sightings come back
    through a pipe, dated on the same clock."""

    def __init__(self, lenses, recs, run_dir, mode, keep=False, pick=False):
        import multiprocessing as mp
        X = mp.get_context("spawn")
        self.lenses, self.eyes = lenses, [type("E", (), {"lens": L})() for L in lenses]
        self.n, self.found, self.ms, self.latest, self.saved, self.dropped = [0, 0], [0, 0], self._no_ms(), [None, None], 0, 0
        self.tally = None  # longest.Tally: its count is the one shown
        self.shared, self.t0 = X.RawArray("d", 32), 0.0  # 0:16 paddle pose, 16 flying, 17 its time, 18:24 ball p v, 24 swinging, 25 hits, 26 stop
        self.conn, theirs = X.Pipe()
        self.proc = X.Process(target=_see_apart, args=(theirs, self.shared, [(L.label, L.uid) for L in lenses], recs, str(run_dir), mode, keep, pick), daemon=True)
        self.proc.start()
        theirs.close()

    @staticmethod
    def _no_ms():
        return [deque(maxlen=KEEP_N), deque(maxlen=KEEP_N)]

    def ready(self, timeout=60.0):
        """Share of cut-off frames per camera, once both cameras run and the finder is warm."""
        if not self.conn.poll(timeout):
            self.proc.terminate()
            raise SystemExit("the cameras' process did not start")
        what, got = self.conn.recv()
        if what != "ready":
            raise SystemExit(got)
        cut, self.lit = got
        return cut

    def start(self, t0):
        self.t0 = t0
        end = time.monotonic() + 2  # what was seen before the run began (a few seconds wait in the pipe) is dropped
        while time.monotonic() < end and not any(g[3] > time.monotonic() - t0 - 0.03 for g in self.drain()):
            time.sleep(0.002)
        self.n, self.found, self.ms = [0, 0], [0, 0], self._no_ms()
        return self

    def tell(self, F, bot, t):
        """Once a tick: where the paddle is, and where the ball flies."""
        S, e = self.shared, bot.est
        S[0:16] = np.asarray(F, float).ravel().tolist()
        fly = e.mode == "fly" and t - e.last_seen < 0.5
        if fly:
            S[17], S[18:24] = t + self.t0, e.now(t)[:6].tolist()
        S[16], S[24], S[25] = float(fly), float(bot.phase in ("launch", "bob", "rally")), float(bot.n_bounce)
        if self.tally is not None:
            S[25] = float(self.tally.hits)

    def drain(self):
        out = []
        while self.conn.poll():
            what, got = self.conn.recv()
            if what == "seen":
                t, k, z, ta, ms = got
                self.n[k] += 1
                self.found[k] += z is not None
                self.ms[k].append(ms)
                out.append((t - self.t0, k, z, ta - self.t0, ms))
        return out

    def alive(self):
        return self.proc.is_alive()

    def stop(self):
        self.shared[26] = 1.0
        end = time.monotonic() + 60
        while time.monotonic() < end and (self.proc.is_alive() or self.conn.poll()):
            if self.conn.poll(0.2):
                try:
                    what, got = self.conn.recv()
                except EOFError:
                    break
                if what == "done":
                    self.saved, self.dropped = got
                    break
        self.proc.join(5)
        if self.proc.is_alive():
            self.proc.terminate()


def _see_apart(conn, S, cams_, recs, run_dir, mode, keep=False, pick=False):
    from fr3.cams.avcam import AvCam
    lenses = [Lens(lab, recs[lab]) for lab, _ in cams_]
    cams = [AvCam("id:" + uid, W, H, 80.0, label=lab).start() for lab, uid in cams_]
    face = lambda: np.array(S[0:16]).reshape(4, 4)

    def pred(k, t):  # t on the machine's clock
        if not S[16]:
            return None
        dt, x = t - S[17], np.array(S[18:24])
        try:
            return lenses[k].project(x[:3] + x[3:] * dt - np.array([0, 0, 4.905]) * dt * dt)[0]
        except Exception:  # noqa: BLE001 - a guess only
            return None
    try:
        end = time.monotonic() + 15
        while min(len(c.recv) for c in cams) < 20:
            if time.monotonic() > end:
                conn.send(("failed", "a camera sent no pictures: stop fr3.cams.stream; run in tmux"))
                return
            time.sleep(0.05)
        lit = pick_exposure(cams, lambda k, e: set_exposure(cams_[k][1], e)) if pick else None
        cut = cut_share(cams)
        eyes = [Eye(L) for L in lenses]
        if lit and lit["exposure"] > STEPS[0]:  # not by day: there the ball stands out, and 717 hits were seen without
            for e, st in zip(eyes, background(cams)):
                e.still = st
            lit["still"] = True
        while not S[15]:  # the paddle's pose, from the arm's loop
            time.sleep(0.01)
        for e, c in zip(eyes, cams):
            for _ in range(3):
                e.find(c.latest()[1], face())
            e.last, e.miss = None, 99
        pics = Pictures(Path(run_dir) / "pictures") if keep else NoPictures()
        see = Seeing(cams, eyes, face, pred, 0.0, pics).start()
        first_in_line(0.0125, 0.006)
        conn.send(("ready", (cut, lit)))
        shown = 0.0
        import os
        parent = os.getppid()
        while not S[26] and os.getppid() == parent:
            try:
                conn.send(("seen", see.q.get(timeout=0.05)))
            except queue.Empty:
                pass
            for c in cams:  # AvCam notes every picture's times and brightness: over hours, gigabytes
                if len(c.recv) > 2000 and (k := min(len(c.recv), len(c.pts_list), len(c.lum)) - 500) > 0:
                    del c.recv[:k], c.pts_list[:k], c.lum[:k]
            if not S[24] and time.monotonic() - shown > 0.25:
                shown = time.monotonic()
                threading.Thread(target=_show_cams, args=(list(see.latest), eyes, mode, int(S[25])), daemon=True).start()
        see.stop()
        pics.close()
        conn.send(("done", (pics.saved, pics.dropped)))
    finally:
        for c in cams:
            c.stop()


def _show_cams(latest, eyes, mode, hits):
    """The dashboard's camera pictures, with the ball found."""
    live = paths.ROOT / "out" / "fr3" / "cams" / "live"
    live.mkdir(parents=True, exist_ok=True)
    for got, eye in zip(latest, eyes):
        if got is None:
            continue
        img = cv2.rotate(got[1], cv2.ROTATE_90_CLOCKWISE)
        z = eye.last if eye.miss == 0 else None
        if z is not None:
            cv2.circle(img, (int(H - 1 - z[1]), int(z[0])), int(z[2]) + 6, (60, 200, 60), 3)
        cv2.rectangle(img, (0, 0), (img.shape[1], 44), (50, 67, 27), -1)
        cv2.putText(img, f"BOUNCE {mode}  hits {hits}", (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (233, 242, 246), 2)
        part = live / f"{eye.lens.label}.part.jpg"
        cv2.imwrite(str(part), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        part.replace(live / f"{eye.lens.label}.jpg")


class Agree:
    """While the ball rests, a sighting counts only if both cameras put a ball at one place over the paddle (or, when one
    camera misses it for a moment, right where they last agreed). In daylight Camera A took the wooden chair behind the
    paddle for a ball (2026-12-16): alone, that moved the arm's idea of the ball and ended a run before there was one.
    Before the toss it must also lie ON the paddle (within LOW_M) and have done so for SETTLED s: a ball held 19 cm above
    it was taken for one resting off-centre, the arm leaned 3.5 deg to correct it, and the ball, let go, rolled off
    (first live try, 2026-12-16 10:33). A short blip is not a lift: the ball must look high for HIGH s before the wait
    starts again, and until then a camera that still points where the ball last was counts (2026-12-17: one odd picture,
    and a hand under the paddle that pulled Camera B's centre for 0.1 s, each blinded both cameras 0.25 s more; the
    rolling ball was lost).
    In flight every sighting goes through: the flight filter drops what does not fit the path."""
    FRESH, GAP, NEAR, KEEP = 0.040, 0.020, 0.030, 0.30  # s, m, m, s
    LOW_M, SETTLED, GONE, HIGH = 0.030, 0.25, 0.50, 0.30  # m, s, s, s

    def __init__(self, bot, face):
        self.bot, self.face, self.last, self.at, self.dropped = bot, face, {}, None, 0
        self.low_since, self.low_at = None, -1e9  # on the paddle since, and last seen there
        self.high_since = None  # over the paddle since

    def __call__(self, t, k, z):
        """z as the controller gets it (u, v, r), or None -> z, or None if it does not count."""
        from .core import BALL_R, BLADE_R
        if z is None or self.bot.est.mode != "rest":
            return z
        C = self.bot.est.cams[k]
        o, d = np.asarray(C.p, float), C.ray(z[0], z[1])
        self.last[k] = (t, o, d)
        for j, (tj, oj, dj) in self.last.items():
            if j == k or abs(t - tj) > self.FRESH:
                continue
            m = np.linalg.lstsq(np.c_[d, -dj], oj - o, rcond=None)[0]
            a, b = o + m[0] * d, oj + m[1] * dj
            x = (a + b) / 2
            T = self.face()
            loc = T[:3, :3].T @ (x - T[:3, 3])
            if np.linalg.norm(a - b) < self.GAP and np.hypot(*loc[:2]) < BLADE_R + 0.03 and -0.02 < loc[2] - BALL_R < COLUMN:
                if self.bot.phase in ("settle", "center"):
                    if loc[2] - BALL_R > self.LOW_M:  # in a hand, or bouncing: not on the paddle
                        self.high_since = t if self.high_since is None else self.high_since
                        if t - self.high_since >= self.HIGH:
                            self.low_since, self.at = None, None
                        break
                    self.high_since = None
                    if self.low_since is None or t - self.low_at > self.GONE:
                        self.low_since = t
                    self.low_at = t
                    if t - self.low_since < self.SETTLED:
                        self.dropped += 1
                        return None
                self.at = (t, x)
                return z
        if self.at is not None and t - self.at[0] < self.KEEP:
            v = self.at[1] - o
            if np.linalg.norm(v - (v @ d) * d) < self.NEAR:
                return z
        self.dropped += 1
        return None


class Runner:
    """The loop, with the camera, arm and clock injected so tests can drive it with drawn pictures and no arm.
    `joints()` -> q rad (measured); `send(q rad)` or None (shadow)."""

    def __init__(self, bot, brain, seeing: Seeing, joints, send=None, pics: Pictures | None = None, wait_s=WAIT_S, lost_s=LOST_S, agree=None, light_check=False):
        self.agree, self.light_check = agree, light_check  # real cameras only: drawn pictures jitter by design
        self.bot, self.brain, self.see, self.joints, self.send, self.pics = bot, brain, seeing, joints, send, pics
        self.wait_s, self.lost_s = wait_s, lost_s
        self.first_seen, self.last_seen, self.late, self.t = None, None, 0.0, 0.0
        self.target, self.decisions, self.phases = None, 0, []
        self.over_at = None
        self.slow = []  # [t, ms, ms of its own work, page-ins so far, times put aside so far]
        self.max_cmd_step = np.zeros(6)
        self.rest = ([], [])  # per camera: (t, u, v) of the resting ball before the toss
        self.rest_jitter = None  # px per camera, measured when the toss starts
        self.strays = deque(maxlen=300)  # after the toss, sightings Agree dropped: t, camera, u, v, r
        self.flew = [[0, 0], [0, 0]]  # per camera: pictures while the ball flies, and those with the ball

    def check_light(self, t):
        """The toss is starting: is the picture clean enough to bounce? Too dim (the ball jitters): ease to level instead."""
        self.rest_jitter = rest_jitter(self.rest, t)
        self.rest = ([], [])
        bad = [(lab, j) for lab, j in zip(("Camera A", "Camera B"), self.rest_jitter) if j is not None and j > JITTER_PX]
        if bad and hasattr(self.bot, "finish"):
            said = ", ".join(f"{lab} {j:.2f} px" for lab, j in bad)
            self.bot.finish(f"too dim to bounce: the resting ball jitters {said} (limit {JITTER_PX} px). "
                            "The cameras already use the longest exposure that is safe for a fast ball: add light at the paddle, then try again")

    def step(self, t) -> str:
        """One 10 ms tick at t (s from the start). Returns why to stop, or ''."""
        self.t = t
        c0, w0 = time.perf_counter(), time.thread_time()
        for tt, k, z, _, _ in self.see.drain():  # the frames that arrived since the last tick, in arrival order
            if k < 2 and self.bot.phase == "bob" and getattr(self.bot.est, "mode", "") == "fly":
                self.flew[k][0] += 1
                self.flew[k][1] += z is not None
            z = None if z is None else self.see.eyes[k].lens.to_controller(z)
            if z is not None and self.rest_jitter is None and self.light_check and k < 2:
                self.rest[k].append((tt, z[0], z[1]))
            raw, z = z, z if self.agree is None else self.agree(tt, k, z)
            if raw is not None and z is None and self.bot.phase == "bob":
                self.strays.append([round(tt, 3), k, *(round(float(v), 1) for v in raw[:3])])
            self.bot.frame(tt, k, z)
            if z is not None:
                self.last_seen = tt
                self.first_seen = tt if self.first_seen is None else self.first_seen
        q = self.joints()
        prev = self.target
        self.target = np.asarray(self.bot.tick(t, q), float)
        if prev is not None:
            self.max_cmd_step = np.maximum(self.max_cmd_step, np.abs(self.target - prev))
        if self.bot.wants_decision:
            if self.pics is not None:
                for k, got in enumerate(self.see.latest):
                    if got is not None:
                        self.pics.put(f"decision{self.decisions:04d}-c{k}", got[1])
            self.bot.decide(self.brain(self.bot.obs(t)))
            self.decisions += 1
        if not self.phases or self.phases[-1][1] != self.bot.phase:
            self.phases.append((round(t, 2), self.bot.phase))
            if self.bot.phase == "bob" and self.rest_jitter is None and self.light_check:
                self.check_light(t)
        if self.send is not None:
            self.send(self.target)
        took = time.perf_counter() - c0
        if took > 0.008:  # what a slow step was: its own work, waiting, or memory coming back from disk
            u = resource.getrusage(resource.RUSAGE_SELF)
            self.slow.append([round(t, 3), round(took * 1e3, 1), round((time.thread_time() - w0) * 1e3, 1), u.ru_majflt, u.ru_nivcsw])
        self.late = self.late + took if took > TICK else 0.0
        if self.late > LATE_S:
            return f"{self.late * 1e3:.0f} ms of ticks in a row over the {TICK * 1e3:.0f} ms budget"
        if self.bot.phase == "soft":  # Bounce 8: the test is over, the hits are done or the ball is lost; level and still
            self.over_at = t if self.over_at is None else self.over_at
            return self.bot.over if t - self.over_at > OVER_S else ""
        if self.first_seen is None:
            return f"no ball within {self.wait_s:g} s" if t > self.wait_s else ""
        if t - self.last_seen > self.lost_s:
            return f"the ball is gone (not seen for {self.lost_s:g} s)"
        return ""


def rest_jitter(rest, t, secs=REST_S) -> list[float | None]:
    """Frame-to-frame jitter (px, per axis) of the resting ball in each camera over the last `secs` before t; None: too
    few sightings to tell. Differences between frames, so the paddle's slow centring moves do not count."""
    out = []
    for pts in rest:
        a = np.array([(u, v) for tt, u, v in pts if t - secs <= tt <= t], float)
        if len(a) < 10:
            out.append(None)
            continue
        d = np.diff(a, axis=0)
        out.append(float(np.sqrt((d ** 2).sum(1).mean() / 2)))
    return out


def load_policy(pid=POLICY):
    from .evaluate import load_core
    from .sim import geometry
    card = paths.read_json(paths.POLICIES / pid / "card.json")
    mod, net = load_core(pid)
    return card, mod, net, geometry(tuple(card["deploy"]["home_deg"]))


HITS_JPG = paths.ROOT / "out" / "fr3" / "bounce" / "live" / "paddle-hits.jpg"  # the dashboard's "Paddle hits" view


def show(seeing: Seeing, bot, mode, board=None, every=0.25, _t=[0.0]):
    """The dashboard's camera pictures, with the ball found and the phase; and where the ball met the paddle."""
    now = time.monotonic()
    if now - _t[0] < every:
        return
    _t[0] = now
    if board is not None:
        HITS_JPG.parent.mkdir(parents=True, exist_ok=True)
        part = HITS_JPG.with_suffix(".part.jpg")
        cv2.imwrite(str(part), board.picture(f"PADDLE HITS  {mode}  {bot.phase}"), [cv2.IMWRITE_JPEG_QUALITY, 85])
        part.replace(HITS_JPG)
    live = paths.ROOT / "out" / "fr3" / "cams" / "live"
    live.mkdir(parents=True, exist_ok=True)
    for k, got in enumerate(seeing.latest):
        if got is None:
            continue
        img = cv2.rotate(got[1], cv2.ROTATE_90_CLOCKWISE)
        z = seeing.eyes[k].last if seeing.eyes[k].miss == 0 else None
        if z is not None:
            u, v = H - 1 - z[1], z[0]
            cv2.circle(img, (int(u), int(v)), int(z[2]) + 6, (60, 200, 60), 3)
        cv2.rectangle(img, (0, 0), (img.shape[1], 44), (50, 67, 27), -1)
        cv2.putText(img, f"BOUNCE {mode}  {bot.phase}  hits {bot.n_bounce}", (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (233, 242, 246), 2)
        lab = seeing.eyes[k].lens.label
        cv2.imwrite(str(live / f"{lab}.part.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        (live / f"{lab}.part.jpg").replace(live / f"{lab}.jpg")


def main(argv=None) -> int:
    from fr3.comms.client import STATE_NAMES, Client, CommsError, Config, Limits, StateStream, rpc_proxy
    from fr3.cams.stereo_calib import present_uids
    from .debuglog import Recorder, report
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--shadow", action="store_true", help="see and decide; never stream to the arm")
    g.add_argument("--go", action="store_true", help="LIVE: the arm moves")
    ap.add_argument("--home", action="store_true", help="shadow: first glide to the bounce home (slow, checked)")
    ap.add_argument("--confirm", default="")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--pictures", action="store_true", help="save every 4th picture of a run with a time limit (off: it loads the Mac)")
    ap.add_argument("--endless", action="store_true", help="no time limit: until the ball is lost, a fault, or Ctrl-C")
    ap.add_argument("--policy", default=POLICY)
    ap.add_argument("--host", default=HOST)
    ap.add_argument("--vel", type=float, help=f"deg/s (the card's, else {VEL:g})")
    ap.add_argument("--acc", type=float, help=f"deg/s^2 (the card's, else {ACC:g})")
    ap.add_argument("--max-hits", type=int, help="Bounce 8: ease to level after this many hits (0: toss only)")
    ap.add_argument("--status", help="write the run's status here twice a second (the dashboard reads it)")
    ap.add_argument("--exposure", type=int, help="uvcctl units (~12.5 us); not given: picked from the light, 400 to 700; 0 leaves the cameras as they are")
    a = ap.parse_args(argv)
    if a.endless:
        a.seconds = float("inf")
    card, mod, net, geo = load_policy(a.policy)
    dep = card["deploy"]
    own_clamp = hasattr(mod.Bouncer, "make_clamp")
    a.vel = a.vel or float(dep.get("vel_deg_s") or VEL)
    a.acc = a.acc or float(dep.get("acc_deg_s2") or ACC)
    if own_clamp and (a.vel > dep["clamp"]["vmax_deg_s"] or a.acc > dep["clamp"]["amax_deg_s2"]):
        raise SystemExit("--vel/--acc may not be above the clamper's caps")
    if a.max_hits is not None and not own_clamp:
        raise SystemExit(f"--max-hits: {a.policy} does not know how to stop after a hit")
    if a.go and own_clamp and (w := gate_why(a.policy, card)):
        raise SystemExit(f"{a.policy} may not drive the arm: {w}")
    session, recs = newest_pair()
    uids = present_uids()
    lenses = [Lens(lab, recs[lab]) for lab in ("elp-a", "elp-b")]
    for L in lenses:
        L.uid = uids.get(L.label, L.uid)
    mode = "shadow" if a.shadow else "LIVE"
    home = np.asarray(geo.home, float)
    print(f"{a.policy}: {mode}; calibration {session}; cameras {[(L.label, L.uid) for L in lenses]}; home {np.degrees(home).round(1)}")

    # the arm: where it is, no fault; to the bounce home first when asked (always for --go)
    st = StateStream(a.host, PORTS["cnde"], STATE_NAMES, 8)
    end = time.monotonic() + 2
    while not st.latest:
        if time.monotonic() > end:
            raise SystemExit("no state from the controller")
        time.sleep(0.01)
    s = st.latest[1]
    if s["main_code"] or s["emergency_stop"] or not s["rbt_enable_state"]:
        raise SystemExit("the arm reports a fault, an e-stop, or is disabled")
    if a.go or a.home:
        from fr3.comms.client import CONFIRM
        if a.confirm != CONFIRM:
            raise SystemExit(f"moving the arm: pass --confirm {CONFIRM!r}")
        st.close()
        from fr3.balance.real import move_home
        move_home(a.host, a.confirm, home)
        st = StateStream(a.host, PORTS["cnde"], STATE_NAMES, 8)
        while not st.latest:
            time.sleep(0.01)
    q0 = np.radians(st.latest[1]["actual_joint_pos"])
    if a.go and np.abs(np.degrees(q0 - home)).max() > 1.0:
        raise SystemExit(f"not at the bounce home (at {np.degrees(q0).round(1)})")

    # the cameras, and every finder's slow first picture, before the arm streams (it brakes after 0.5 s without a target)
    pick = a.exposure is None
    if pick or a.exposure:
        for L in lenses:
            set_exposure(L.uid, STEPS[0] if pick else a.exposure)
    run_dir = OUT / (time.strftime("%Y%m%d-%H%M%S") + ("-shadow" if a.shadow else "-live"))
    F0 = geo.face_T(q0)
    seeing = Apart(lenses, recs, run_dir, mode, a.pictures and not a.endless, pick)
    seeing.shared[0:16] = F0.ravel().tolist()
    cut = seeing.ready()
    exposure = seeing.lit["exposure"] if seeing.lit else a.exposure
    if seeing.lit:
        print(f"exposure picked for this light: {exposure} ({exposure * 0.0125:.2f} ms); brightness {seeing.lit['grey']} (wanted {LIGHT:.0f})"
              + ("; what does not move is painted out" if seeing.lit.get("still") else ""), flush=True)
    print("frames cut off:", {L.label: f"{x:.0%}" for L, x in zip(lenses, cut)}, flush=True)
    if a.go and max(cut) > 0.01:
        seeing.stop()
        raise SystemExit("a camera sends broken frames: check its USB cable and port. The arm stays still.")

    bot = mod.Bouncer(geo, [L.pinhole() for L in lenses], net)
    bot.reset(q0, 0.0)
    clamp = clamp_into(bot, mod, geo, dep.get("room_deg") or ROOM_DEG)
    if clamp is not None:
        bot.max_hits, bot.min_wait = a.max_hits, HANDS_S
    rec = Recorder(run_dir).attach(bot)
    board = HitBoard(geo)
    print("debug record:", run_dir.relative_to(paths.ROOT), flush=True)

    c = rpc = None
    mode0 = st.latest[1]["robot_mode"]
    if a.go:
        hd = np.degrees(home)
        from .sim import room_box
        lo_d, hi_d = room_box(card["deploy"].get("room_deg") or ROOM_DEG)  # Bounce 5 on: its own box about its own home
        cfg = Config(transport="udp", legacy_start=True, track_deg=float(card["deploy"].get("track_deg") or TRACK_DEG), stale_state=0.25,
                     limits=Limits(lo=tuple(hd - lo_d), hi=tuple(hd + hi_d), vel=a.vel, acc=a.acc))
        rpc = rpc_proxy(a.host, PORTS["xmlrpc"], 2)
        if mode0 != 0:
            rpc.Mode(0)
            time.sleep(0.3)
        st.close()
        st = None
        c = Client(a.host, ports=PORTS, dry_run=False, confirm=a.confirm, cfg=cfg)
        try:
            c.connect().start()
        except Exception:
            if mode0 != 0:
                rpc.Mode(mode0)
            raise
        c.set_target(hd.tolist())

    state = (lambda: c.state.latest[1]) if c else (lambda: st.latest[1])
    joints = lambda: np.radians(np.array(state()["actual_joint_pos"], float))
    t0 = time.monotonic()
    face = [geo.face_T(q0)]

    seeing.start(t0)
    send = (lambda q: c.set_target(np.degrees(q).tolist())) if c else None
    agree = Agree(bot, lambda: face[0])
    run = Runner(bot, net, seeing, joints, send, None, agree=agree, light_check=True)
    why = ""
    said = [-1.0]
    beat, gaps, last_t, showing = Clock(), deque(maxlen=KEEP_N), None, threading.Event()
    tally = seeing.tally = Tally()

    def paint():  # writing the dashboard's pictures takes 10-20 ms: never on the 100 Hz loop
        while not showing.wait(0.25):
            if bot.phase in ("launch", "bob", "rally"):
                continue  # nothing else runs while the arm swings
            try:
                show(seeing, bot, mode, board)
            except Exception:  # noqa: BLE001 - a picture only
                pass
    painter = threading.Thread(target=paint, daemon=True)

    def status(t):
        """For the dashboard (--status): phase, seconds, hits, whether the ball is seen, seconds in the rally."""
        if not a.status or t - said[0] < 0.5:
            return
        said[0] = t
        rally = next((t0_ for t0_, p in reversed(run.phases) if p in ("rally", "bob")), None)
        st = {"phase": bot.phase, "t": round(t, 1), "hits": bot.n_bounce, "ball_on": bool(t - bot.est.last_seen < 0.3),
              "kept_s": round(t - rally, 1) if rally is not None and bot.phase in ("rally", "bob") else 0.0, "beats": None, "off_mm": None,
              "endless": a.endless, "record": run_dir.name, "at": time.time(), **tally.view(t)}
        out = Path(a.status)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".part").write_text(json.dumps(st))
        out.with_suffix(".part").replace(out)
    def tell():  # off the 100 Hz loop: a disk that stalls must not stall the arm
        while not showing.wait(0.25):
            try:
                status(run.t)
            except Exception:  # noqa: BLE001 - only the page's numbers
                pass
    teller = threading.Thread(target=tell, daemon=True)
    if a.go:  # out loud: the arm holds level and waits for the ball
        import subprocess
        subprocess.Popen(["say", "ball"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        painter.start()
        teller.start()
        print("threads in the real-time class:", first_in_line(), flush=True)
        gc.collect()
        gc.disable()  # no clean-up pauses while the arm streams; runs are short
        while True:
            beat.wait()
            t = time.monotonic() - t0
            if last_t is not None:
                gaps.append(t - last_t)
            last_t = t
            # time is up, but never in the middle of a toss: stopping in its wind-up throws the ball off on the way home
            # (2026-12-06 22:40: the toss began 0.27 s before the end and never reached its upstroke)
            if t >= a.seconds and bot.phase == "bob":  # Bounce 8: stop swinging, ease to level, then end
                bot.finish("time is up")
            if t >= a.seconds and (bot.phase not in ("launch", "soft") or t >= a.seconds + OVER_S + TOSS_GRACE_S):
                why = "time is up"
                break
            if c is not None and c.fault:
                why = f"controller: {c.fault}"
                break
            face[0] = geo.face_T(joints())
            seeing.tell(face[0], bot, t)
            if not seeing.alive():
                why = "the cameras' process ended"
                break
            why = run.step(t)
            if why:
                break
            board.update(bot)
            for b in tally.update(bot, t):  # the flight it expects, before it has seen it
                rec.put("contacts", {"t": round(b[0], 4), "p": [round(float(v), 4) for v in b[1]], "v_in": [round(float(v), 3) for v in b[2]],
                                     "v": [round(float(v), 3) for v in b[3]], "n": [round(float(v), 4) for v in bot.est.face_at(b[0])[:2, 2]]})
            if len(getattr(bot, "zl", ())) > 2000:  # the policy reads only its last 90
                del bot.zl[:1000]
    except CommsError as e:  # the client refused a target (keep-out guard) or stopped: the arm is braking already
        why = f"controller: {c.fault if c is not None and c.fault else e}"
    except KeyboardInterrupt:
        why = "Ctrl-C"
    finally:
        gc.enable()
        showing.set()
        if clamp is not None:
            clamp.lead = False
        hold = (lambda d: np.degrees(clamp(np.radians(d)))) if clamp is not None else np.asarray
        if c is not None and not c.fault:  # ease back to the bounce home over 1.5 s, then leave servo mode
            try:
                a0 = np.degrees(run.target if run.target is not None else joints())
                end, s0 = 1.5, time.monotonic()
                while (x := (time.monotonic() - s0) / end) < 1:
                    sm = 10 * x ** 3 - 15 * x ** 4 + 6 * x ** 5
                    c.set_target(hold(a0 + (np.degrees(home) - a0) * sm).tolist())
                    time.sleep(TICK)
                for _ in range(30):
                    c.set_target(hold(np.degrees(home)).tolist())
                    time.sleep(TICK)
            except Exception as e:  # noqa: BLE001
                print("could not ease home:", e)
        if c is not None:  # after a controller fault, motion calls hang until a power cycle: never let that lose the record
            try:
                c.stop()
            except Exception as e:  # noqa: BLE001
                print("could not stop servo cleanly:", e)
            if mode0 != 0 and not c.fault:
                try:
                    rpc.Mode(mode0)
                except Exception as e:  # noqa: BLE001
                    print("could not hand the arm back to its mode:", e)
        seeing.stop()
        if st is not None:
            st.close()
    found = [round(100 * f / max(n, 1), 1) for f, n in zip(seeing.found, seeing.n)]
    fps = [round(n / max(run.t, 1e-3), 1) for n in seeing.n]
    ms = [round(float(np.median(m)), 2) if m else None for m in seeing.ms]
    tally._end()
    best = tally.view(run.t)
    if a.endless:
        print(f"streak: {best['best_hits']} hits in {best['best_s']} s", flush=True)
    summ = rec.close({"why": why, "streaks": tally.streaks, "endless": a.endless, "policy": a.policy, "mode": mode, "kind": "real", "calibration": session,
                      "found_pct": found, "fps": fps, "exposure": exposure, "light": seeing.lit, "strays": list(run.strays), "flight_seen_pct": [round(100 * a / n, 1) if n else None for n, a in run.flew], "find_ms_median": ms, "decisions": run.decisions, "phases": run.phases,
                      "max_cmd_step_deg": np.degrees(run.max_cmd_step).round(2).tolist(),
                      "sightings_dropped": agree.dropped, "pictures_saved": seeing.saved, "pictures_dropped": seeing.dropped, "max_hits": a.max_hits,
                      "tick_ms": {k: round(1e3 * float(v), 2) for k, v in zip(("median", "p99", "max"), np.percentile(gaps, [50, 99, 100]))} if gaps else None,
                      "ticks_missed": beat.missed, "rest_jitter_px": run.rest_jitter, "slow_ticks": run.slow, "clamp": clamp.report() if clamp is not None else None, "paddle_hits": board.summary()})
    cv2.imwrite(str(run_dir / "paddle-hits.jpg"), board.picture(f"PADDLE HITS  {mode}  (end)"))
    line = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "target": "shadow" if a.shadow else "real", "seconds": round(run.t, 1),
            "hits": bot.n_bounce, "why": why, "phases": [p for _, p in run.phases], "found_pct": found,
            "think_ms": summ["think_ms"], "record": str(run_dir.relative_to(paths.ROOT)), "calibration": session, "kind": "real"}
    if a.endless:
        line |= {"endless": True, "best_s": best["best_s"], "best_hits": best["best_hits"], "streaks": tally.streaks[-20:]}
    with open(paths.POLICIES / a.policy / "runs.jsonl", "a") as fh:
        fh.write(json.dumps(line) + "\n")
    if not a.endless:  # it reads the whole record back: gigabytes after hours
        print(report(run_dir))
    print(f"stopped: {why}. phases {run.phases}; ball found {found}% of frames at {fps} fps, finding {ms} ms; {agree.dropped} sightings not counted (the cameras disagreed, or the ball was not on the paddle)")
    print("in flight the ball was seen in", ", ".join(f"Camera {c} {100 * a / n:.0f}%" if n else f"Camera {c} -" for c, (n, a) in zip("AB", run.flew)), "of pictures (good runs 96-100)")
    if run.rest_jitter is not None:
        print("resting ball before the toss jittered", ", ".join("-" if j is None else f"{j:.2f} px" for j in run.rest_jitter),
              f"(limit {JITTER_PX} px; good runs 0.13-0.72)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
