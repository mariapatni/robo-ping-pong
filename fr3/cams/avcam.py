"""A camera opened by its AVFoundation UNIQUE ID, through the small Swift helper avcap.swift.

Both our ELP cameras are called "Global Shutter Camera", so neither a name (ffmpeg matches by prefix and takes
the first) nor an index (they reorder, and one is the iPhone) can tell them apart. The unique ID can, and on a
UVC camera it starts with the USB location, so it stays put as long as the cable stays in the same port.

A camera given as "id:0x21000032e45234" goes through here; anything else still goes through ffmpeg by name.
The helper lists external cameras only and refuses the iPhone / Continuity Camera itself.

Camera access: macOS asks per app. Run from a terminal that has camera permission (tmux in Terminal does);
from a shell without it the helper starts but never gets a frame.
"""

from __future__ import annotations

import json
import struct
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = Path(__file__).with_name("avcap.swift")
BIN = ROOT / "out" / "fr3" / "cams" / "bin" / "avcap"
PREFIX = "id:"
HEADER = struct.Struct("<4sIId")


def is_id(name: str) -> bool:
    return str(name).startswith(PREFIX)


def helper() -> Path:
    """The compiled helper, rebuilt when the Swift source is newer."""
    if not BIN.exists() or BIN.stat().st_mtime < SRC.stat().st_mtime:
        BIN.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["swiftc", "-O", str(SRC), "-o", str(BIN)], check=True, capture_output=True, timeout=300)
    return BIN


def _lines(args: list[str]) -> list[dict]:
    r = subprocess.run([str(helper()), *args], capture_output=True, text=True, timeout=20)
    return [json.loads(x) for x in r.stdout.splitlines() if x.startswith("{")]


def list_cameras() -> list[dict]:
    """[{"name", "id", "model"}] for external cameras. Lists only; opens nothing."""
    return _lines(["--list"])


def list_modes(cam: str) -> list[dict]:
    """Modes in the same shape as devices.parse_modes: w, h, fps_lo, fps_hi, rate."""
    out = []
    for m in _lines(["--modes", cam.removeprefix(PREFIX)]):
        out.append({**m, "rate": f"{m['fps_hi']:.6f}"})
    return out


class AvCam:
    """Same interface as source.FfmpegCam: start(), latest(), stop() -> Recording; recv / lum / pts per frame."""

    def __init__(self, cam: str, width=1280, height=720, rate="80", pixel_format="nv12", keep_image=True, label=None):
        from .source import GRID  # noqa: F401  (import check: source owns the brightness grid)
        if not is_id(cam):
            raise ValueError(f"{cam!r}: give a unique id as id:<id>")
        self.name, self.uid = label or cam, cam.removeprefix(PREFIX)
        self.w, self.h, self.rate, self.pix, self.keep_image = int(width), int(height), str(rate), pixel_format, keep_image
        self.proc, self._threads, self._stop = None, [], threading.Event()
        self.recv, self.lum, self.pts_list, self.events = [], [], [], []
        self.last_image, self._lock, self.skip, self.last_pts = None, threading.Lock(), 0, None

    def cmd(self) -> list[str]:
        return [str(helper()), self.uid, str(self.w), str(self.h), f"{float(self.rate):.6f}"]

    def start(self) -> "AvCam":
        self.proc = subprocess.Popen(self.cmd(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        self._threads = [threading.Thread(target=self._frames, daemon=True), threading.Thread(target=self._log, daemon=True)]
        for t in self._threads:
            t.start()
        return self

    def _read(self, n: int, buf=None):
        buf = buf if buf is not None else bytearray(n)
        view, got = memoryview(buf), 0
        while got < n:
            k = self.proc.stdout.readinto(view[got:n])
            if not k:
                return None
            got += k
        return buf

    def _frames(self):
        import cv2
        from .source import lum_grid
        size = self.w * self.h * 3 // 2
        body = bytearray(size)
        while not self._stop.is_set():
            head = self._read(HEADER.size)
            if head is None:
                self.events.append({"t": time.monotonic(), "what": "avcap stream ended", "code": self.proc.poll()})
                return
            magic, w, h, pts = HEADER.unpack(head)
            if magic != b"FRM1" or (w, h) != (self.w, self.h):
                self.events.append({"t": time.monotonic(), "what": f"bad frame header {magic!r} {w}x{h}"})
                return
            if self._read(size, body) is None:
                return
            t = time.monotonic()
            yuv = np.frombuffer(body, np.uint8).reshape(self.h * 3 // 2, self.w)
            self.recv.append(t)
            self.pts_list.append(pts)
            self.lum.append(lum_grid(yuv[: self.h]))  # brightness from the Y plane
            if self.keep_image:  # kept raw; turned into colour only when someone asks (80 conversions a second
                raw = yuv.copy()  # starved the arm client's state thread, 2026-12-05: "feedback is stale")
                with self._lock:
                    self._raw, self._raw_t, self._raw_pts = raw, t, pts

    def _log(self):
        for raw in iter(self.proc.stderr.readline, b""):
            line = raw.decode("utf-8", "replace").strip()
            if line and "WARNING" not in line:
                self.events.append({"t": time.monotonic(), "what": line})

    def latest(self):
        import cv2
        with self._lock:
            raw, t, pts = getattr(self, "_raw", None), getattr(self, "_raw_t", None), getattr(self, "_raw_pts", None)
        if raw is None:
            return None, None
        self.last_pts = pts  # the camera's own time for the picture returned here (same clock as t, the arrival)
        if getattr(self, "_img_t", None) != t:
            self.last_image, self._img_t = cv2.cvtColor(raw, cv2.COLOR_YUV2BGR_NV12), t
        return t, self.last_image

    def stop(self):
        from .source import GRID, Recording
        self._stop.set()
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        for t in self._threads:
            t.join(timeout=2)
        self.latest()  # the last picture, in colour
        k = self.skip
        n = min(len(self.recv), len(self.pts_list)) - k
        mode = {"w": self.w, "h": self.h, "rate": self.rate, "fps": float(self.rate), "pixel_format": "nv12",
                "backend": "avcap-unique-id", "id": self.uid, "cmd": self.cmd()}
        return Recording(self.name, np.array(self.recv[k:k + n]), np.array(self.pts_list[k:k + n]),
                         np.array(self.lum[k:k + n], np.float32).reshape(n, *GRID), mode, self.events, {}, self.last_image)
