"""The ball in the world, from the camera, for a policy on the real arm: the fast
finder and image tracker (hw.ball_fast, hw.ball_track2d) on raw camera frames,
placed in 3D through the calibrated lens.

A drop-in for hw.play_policy.BallEye (same `expect`, `plane`, `ball()`,
`seen`, `close()`), which ran hw.vision's slower detector on every whole frame
(~25 ms, ~4 px of jitter on a still ball). Here, on its own thread, per frame:

    find     a colour test in a small window around the tracker's prediction
             (hw.ball_fast.OrangeFinder, the colour profile measured for the
             camera's current setting); when there is no track, a window at
             `expect` (where the caller says the ball should be: on the paddle),
             else a full-frame search
    track    hw.ball_track2d.Track2D: a Kalman filter in pixels, weighing each
             candidate against its prediction, coasting rather than jumping
    place    the filtered pixel position, undistorted, in the world: on `plane`
             (the paddle face, when the caller gives it and the ball is near it:
             the line of sight meets the plane, which the calibrated arm knows to
             a few mm), else at the depth its smoothed radius gives
    velocity the tracker's pixel velocity carried through the same placement

The camera is opened raw (hw.vision.NamedCamera: ffmpeg's BGR frames, no JPEG),
alongside hw.cam_stream if that runs, in the same mode.
"""

from __future__ import annotations

import collections
import math
import threading
import time

import cv2
import numpy as np

from .ball_fast import OrangeFinder, candidate, load_colours
from .ball_track2d import Track2D, Track2DConfig

# m: a ball whose depth-from-size puts it this near the face plane is placed on it. Depth from size
# wanders ~1 cm on a still ball and more when its outline is broken (tape on it): at 3 cm one frame
# in nine fell outside and was placed ~9 cm off, which ended a hold. A ball lifted off the face is
# still placed by size once it is well clear.
PLANE_GATE = 0.08
VEL_STEP = 0.01  # s: pixel velocity carried through the placement over this step


class TrackedBallEye:
    def __init__(self, cam, live, overlay, camera, camera_settings: dict | None = None, log=print):
        """`cam`: the calibrated hw.ball_hover.LensCam; `camera`: an open hw.vision camera in the
        calibration's mode; `camera_settings`: the camera's exposure/gain/fps now (to check the
        colour profile was measured for them)."""
        self.cam, self.live, self.overlay, self.camera = cam, live, overlay, camera
        colours, measured_for = load_colours()
        if measured_for and camera_settings and any(camera_settings.get(k) != v for k, v in measured_for.items()):
            log(f"WARNING: the ball's colour profile was measured at {measured_for}, the camera is at "
                f"{ {k: camera_settings.get(k) for k in measured_for} }: detection may fail")
        self.finder = OrangeFinder(scale=1.0, colours=colours)
        self.track = Track2D(Track2DConfig(min_r=10.0, pos_sigma_min=2.0, pos_sigma_frac=0.0, accel_sigma=3000.0))
        self.seen = collections.deque(maxlen=30)  # 1 per frame: was the ball measured
        self.lock = threading.Lock()
        self.state = None  # (t, p_world, v_world, u, v, r) of the newest tracked frame
        self.expect = None  # (u, v, r): where the ball should be, for (re)acquiring it
        self.plane = None  # (point, normal): the plane the ball's centre is in when it sits on the face
        self.timing = collections.deque(maxlen=200)  # ms per frame: find + track + place
        self._stop = False
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    # -- placing pixels in the world -------------------------------------------------------

    def on_plane(self, u, v, point, normal) -> np.ndarray:
        """Where the camera ray through pixel (u, v) meets a plane."""
        n = cv2.undistortPoints(np.array([[[u, v]]], float), self.cam.K, self.cam.dist).reshape(2)
        d = self.cam.R.T @ np.r_[n, 1.0]
        c = self.cam.position
        return c + d * ((point - c) @ normal) / (d @ normal)

    def place(self, u, v, r, plane) -> np.ndarray:
        p = self.cam.ball_in_world(u, v, r * self.finder.c.radius_scale)
        if plane is not None and abs((p - plane[0]) @ plane[1]) < PLANE_GATE:
            # On the face: keep the line of sight, drop depth-from-size (the weak axis).
            p = self.on_plane(u, v, *plane)
        return p

    # -- the thread ------------------------------------------------------------------------

    def _run(self):
        n = 0
        while not self._stop:
            try:
                img, t, n = self.camera.read(after=n)
            except TimeoutError:
                continue
            t0 = time.perf_counter()
            expect, plane, tr = self.expect, self.plane, self.track
            pos = tr.position
            if pos is not None:
                (vu, vv), ahead = tr.velocity, max(t - tr.t, 0.0)
                z = self.finder.window(img, (pos[0] + vu * ahead, pos[1] + vv * ahead), pos[2], math.hypot(vu, vv))
            elif expect is not None:
                z = self.finder.window(img, expect[:2], expect[2]) or self.finder.search(img)
            else:
                z = self.finder.search(img)
            choices = tr.step(t, [candidate(z)] if z else [])
            measured = any(c.chosen for c in choices)
            e = None
            if tr.state in ("tracking", "coasting") and tr.position is not None:
                u, v, r = tr.position
                vu, vv = tr.velocity
                p = self.place(u, v, r, plane)
                p2 = self.place(u + vu * VEL_STEP, v + vv * VEL_STEP, r, plane)
                with self.lock:
                    self.state = (t, p, (p2 - p) / VEL_STEP, u, v, r)
                e = (t, p, u, v, r)
            self.timing.append((time.perf_counter() - t0) * 1000)
            self.seen.append(measured)
            if self.live.due():
                self.live.frame(self.overlay(img, e))

    # -- what callers read -----------------------------------------------------------------

    def ball(self, max_age: float = 0.2):
        """(position, velocity, age of the newest frame) in the world, or None if the ball
        hasn't been tracked within max_age seconds."""
        with self.lock:
            s = self.state
        if s is None or time.monotonic() - s[0] > max_age:
            return None
        return s[1], s[2], time.monotonic() - s[0]

    def close(self):
        self._stop = True
        self._t.join(timeout=2)
        self.camera.close()
