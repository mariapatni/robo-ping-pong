"""Where frames come from: a fake camera for dry runs and tests, and real ones through ffmpeg, BY NAME.

Every frame is recorded with
- recv: host time when the whole frame reached Python (time.monotonic, which on macOS is mach_absolute_time);
- pts: the camera's presentation time as AVFoundation stamped it (ffmpeg -copyts + showinfo), in seconds.
  On macOS capture this is normally the same host clock, so recv - pts is the time inside ffmpeg and the pipe;
  analyze.pts_clock() checks that instead of assuming it;
- lum: a 9 x 16 grid of mean brightness (green channel), cheap enough for every frame; the flash test and the
  brightness test use it.

The fake camera can be told its rate, jitter, drops, stalls, latency (photon -> recv), exposure and how its
clock drifts, so tests can prove the analysis finds what was put in. It runs in virtual time: ten fake minutes
take a second.
"""

from __future__ import annotations

import re
import subprocess
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from . import devices

GRID = (9, 16)  # rows, columns of the brightness grid


@dataclass
class Recording:
    name: str
    recv: np.ndarray                       # s, host clock
    pts: np.ndarray                        # s, camera clock (nan where unknown)
    lum: np.ndarray                        # (n, 9, 16) float32, 0..255
    mode: dict = field(default_factory=dict)
    events: list = field(default_factory=list)   # errors, ffmpeg exits, restarts
    truth: dict = field(default_factory=dict)    # fake only: what was put in
    last_image: np.ndarray | None = None

    @property
    def n(self) -> int:
        return len(self.recv)

    def save(self, path) -> None:
        np.savez_compressed(path, recv=self.recv, pts=self.pts, lum=self.lum)


def lum_grid(img: np.ndarray) -> np.ndarray:
    import cv2
    g = img[:, :, 1] if img.ndim == 3 else img
    return cv2.resize(g, GRID[::-1], interpolation=cv2.INTER_AREA).astype(np.float32)


# -- the screen that flashes (real: an OpenCV window; fake: a schedule) --------------------------------------


def flash_plan(seconds: float, gap=(0.30, 0.60), seed=0) -> np.ndarray:
    """Times (s from start) to toggle the screen, at random gaps so they do not lock to the frame rate."""
    r, t, out = np.random.default_rng(seed), 1.0, []
    while t < seconds - 0.5:
        out.append(t)
        t += r.uniform(*gap)
    return np.array(out)


class FakeScreen:
    """Knows when it was told to toggle (cmd) and when the light really changed (cmd + display lag)."""

    def __init__(self, display_lag=0.012):
        self.lag, self.cmd = display_lag, np.array([])

    def run(self, t0: float, plan: np.ndarray, sources=()) -> np.ndarray:
        self.cmd = t0 + plan
        return self.cmd

    def lit(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Fraction of [a, b] the screen was white. Starts black; each toggle flips it."""
        edges = self.cmd + self.lag
        if not len(edges):
            return np.zeros_like(a)
        pts = np.concatenate([[-np.inf], edges, [np.inf]])
        state = np.arange(len(pts) - 1) % 2  # 0 black before the first edge
        out = np.zeros_like(a, dtype=float)
        for i in range(len(pts) - 1):
            lo, hi = np.maximum(a, pts[i]), np.minimum(b, pts[i + 1])
            out += state[i] * np.clip(hi - lo, 0, None)
        return out / np.maximum(b - a, 1e-9)


class CvScreen:
    """A full-screen window that toggles black / white on the plan, logging when each toggle was shown.
    The real light changes a little later (display refresh and response), so latency read off it is an
    upper bound. Runs on the main thread (macOS needs that for windows)."""

    def run(self, t0: float, plan: np.ndarray, sources=()) -> np.ndarray:
        import cv2
        win = "fr3 camera flash - point both cameras here"
        cv2.namedWindow(win, cv2.WND_PROP_FULLSCREEN)
        cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        black, white = np.zeros((720, 1280), np.uint8), np.full((720, 1280), 255, np.uint8)
        cv2.imshow(win, black)
        cv2.waitKey(1)
        cmd, white_now = [], False
        for t in plan:
            while (left := t0 + t - time.monotonic()) > 0:
                cv2.waitKey(max(1, int(min(left, 0.02) * 1000)))
            white_now = not white_now
            cv2.imshow(win, white if white_now else black)
            cv2.waitKey(1)
            cmd.append(time.monotonic())
        cv2.destroyWindow(win)
        cv2.waitKey(1)
        return np.array(cmd)


# -- fake camera ---------------------------------------------------------------------------------------------


@dataclass
class FakeCam:
    name: str = "Fake A"
    fps: float = 85.0
    width: int = 1280
    height: int = 720
    clock: float = 1.0           # its crystal runs this much fast (1.0002 = 200 ppm)
    phase: float = 0.0           # s, when its first exposure starts after t0
    jitter: float = 0.0003       # s, one sigma on each frame's arrival
    drop: float = 0.0            # chance a frame never arrives
    stalls: tuple = ()           # ((t from start, seconds), ...) no frames in these
    latency: float = 0.020       # s, middle of exposure -> recv
    exposure: float = 0.002      # s
    pts_lag: float = 0.004       # s, middle of exposure -> AVFoundation's stamp
    lum_dark: float = 20.0
    lum_bright: float = 200.0
    lum_noise: float = 1.0
    drift: float = 0.0           # brightness change per minute, as a fraction (auto exposure hunting, daylight)
    seed: int = 0

    def record(self, t0: float, seconds: float, screen: FakeScreen | None = None) -> Recording:
        r = np.random.default_rng(self.seed)
        T = 1.0 / (self.fps * self.clock)
        start = t0 + self.phase + np.arange(int(seconds / T)) * T          # exposure starts
        mid = start + self.exposure / 2
        keep = r.random(len(start)) >= self.drop
        for s, d in self.stalls:
            keep &= ~((start >= t0 + s) & (start < t0 + s + d))
        start, mid = start[keep], mid[keep]
        recv = mid + self.latency + np.abs(r.normal(0, self.jitter, len(mid)))
        recv = np.maximum.accumulate(recv)
        pts = mid + self.pts_lag
        lit = screen.lit(start, start + self.exposure) if screen is not None else np.zeros(len(start))
        level = self.lum_dark + (self.lum_bright - self.lum_dark) * lit
        lum = level[:, None, None] + r.normal(0, self.lum_noise, (len(start), *GRID))
        lum[:, :2, :] = 90.0 + r.normal(0, self.lum_noise, (len(start), 2, GRID[1]))  # a part of the room, not the screen
        lum *= (1 + self.drift * (start - t0) / 60.0)[:, None, None]  # auto exposure or daylight moves everything
        truth = {k: getattr(self, k) for k in ("fps", "clock", "phase", "jitter", "drop", "latency", "exposure", "pts_lag", "drift")}
        truth["stalls"], truth["dropped"] = list(self.stalls), int((~keep).sum())
        return Recording(self.name, recv, pts, lum.astype(np.float32),
                         {"w": self.width, "h": self.height, "fps": self.fps, "pixel_format": "nv12", "backend": "fake"},
                         [], truth, self.image(0.0, 0.0))

    def image(self, x: float, y: float) -> np.ndarray:
        """A frame with an orange ball, for timing the ball finder."""
        import cv2
        img = np.full((self.height, self.width, 3), 60, np.uint8)
        c = (int(self.width * (0.5 + x)), int(self.height * (0.5 + y)))
        cv2.circle(img, c, 18, (0, 120, 255), -1)
        return img


# -- real camera through ffmpeg, by name -----------------------------------------------------------------------


SHOWINFO = re.compile(r"n:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:\s*(-?[\d.]+)")


class FfmpegCam:
    """One named camera through `ffmpeg -f avfoundation`. A thread reads raw BGR frames off the pipe as fast as
    they come (a slow reader would let frames queue up and grow the latency), another reads ffmpeg's showinfo
    lines for each frame's presentation time."""

    def __init__(self, name: str, width=1280, height=720, rate="60.000240", pixel_format="nv12",
                 drop_late=True, keep_image=True):
        self.name = devices.check_name(name)
        self.w, self.h, self.rate, self.pix = int(width), int(height), str(rate), pixel_format
        self.drop_late, self.keep_image = drop_late, keep_image
        self.proc, self._threads, self._stop = None, [], threading.Event()
        self.recv, self.lum, self.pts, self.events = [], [], {}, []
        self.last_image, self._lock, self.skip = None, threading.Lock(), 0

    def cmd(self) -> list[str]:
        return ["ffmpeg", "-hide_banner", "-nostats", "-loglevel", "info",
                "-f", "avfoundation", "-pixel_format", self.pix, "-framerate", self.rate,
                "-video_size", f"{self.w}x{self.h}", "-drop_late_frames", "1" if self.drop_late else "0",
                "-probesize", "32", "-fflags", "nobuffer", "-i", f"{self.name}:none",
                "-copyts", "-fps_mode", "passthrough", "-vf", "showinfo",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]

    def start(self) -> "FfmpegCam":
        self.proc = subprocess.Popen(self.cmd(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        self._threads = [threading.Thread(target=self._frames, daemon=True), threading.Thread(target=self._log, daemon=True)]
        for t in self._threads:
            t.start()
        return self

    def _frames(self):
        n = self.w * self.h * 3
        buf = bytearray(n)
        view = memoryview(buf)
        while not self._stop.is_set():
            got = 0
            while got < n:
                k = self.proc.stdout.readinto(view[got:])
                if not k:
                    self.events.append({"t": time.monotonic(), "what": "ffmpeg stream ended", "code": self.proc.poll()})
                    return
                got += k
            t = time.monotonic()
            img = np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 3)
            self.recv.append(t)
            self.lum.append(lum_grid(img))
            if self.keep_image:
                with self._lock:
                    self.last_image = img.copy()

    def _log(self):
        for raw in iter(self.proc.stderr.readline, b""):
            line = raw.decode("utf-8", "replace")
            m = SHOWINFO.search(line)
            if m:
                self.pts[int(m.group(1))] = float(m.group(3))
            elif any(w in line.lower() for w in ("error", "not supported", "could not", "failed", "supported modes")):
                self.events.append({"t": time.monotonic(), "what": line.strip()})

    def latest(self):
        with self._lock:
            return (self.recv[-1] if self.recv else None), self.last_image

    def stop(self) -> Recording:
        self._stop.set()
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:  # AVFoundation sometimes ignores SIGTERM
                self.proc.kill()
                self.proc.wait()
        for t in self._threads:
            t.join(timeout=2)
        k, n = self.skip, len(self.recv) - self.skip
        pts = np.array([self.pts.get(i, np.nan) for i in range(k, k + n)])
        mode = {"w": self.w, "h": self.h, "rate": self.rate, "fps": float(self.rate), "pixel_format": self.pix,
                "backend": "ffmpeg-avfoundation", "cmd": self.cmd()}
        return Recording(self.name, np.array(self.recv[k:]), pts, np.array(self.lum[k:], np.float32).reshape(n, *GRID),
                         mode, self.events, {}, self.last_image)


# -- record several at once --------------------------------------------------------------------------------------


def record(cams: list, seconds: float, screen=None, plan: np.ndarray | None = None, warmup: float = 1.0):
    """Record every camera for `seconds`, optionally while the screen flashes on `plan`.
    Returns (recordings, flash command times)."""
    if all(isinstance(c, FakeCam) for c in cams):
        t0 = 1000.0
        cmd = screen.run(t0, plan) if (screen is not None and plan is not None) else np.array([])
        return [c.record(t0, seconds, screen) for c in cams], cmd
    live = [c.start() for c in cams]
    # Opening a camera can take over a second, and its first frames are stale (one was 1.5 s old, 2026-12-04)
    # and then catch up. Wait until every camera has delivered for a while, THEN start the clock.
    time.sleep(warmup)
    end = time.monotonic() + 15.0
    while time.monotonic() < end and any(len(c.recv) < 40 for c in live):
        time.sleep(0.05)
    t_start = time.monotonic()
    for c in live:  # forget the warm-up
        c.skip = len(c.recv)
    cmd = np.array([])
    if screen is not None and plan is not None:
        cmd = screen.run(t_start, plan, live)
    while time.monotonic() < t_start + seconds:
        time.sleep(0.05)
    return [c.stop() for c in live], cmd
