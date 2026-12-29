"""Keep the newest camera frame on disk, for the dashboard's live view and for
any script that wants a look without opening the camera itself.

    .venv/bin/python -m hw.cam_stream                      # Global Shutter Camera, 1280x720
    .venv/bin/python -m hw.cam_stream --fps 60 --rotate 90

ffmpeg reads the camera by name (macOS reorders device indices, and index 0
is sometimes the iPhone) and pipes JPEGs; each one replaces out/hw/cam/frame.jpg
atomically, so a reader never sees half a frame. out/hw/cam/status.json holds
the delivered rate and the settings applied. The dashboard streams the file at
/camera/stream.mjpg.

Frame rate, exposure and gain follow out/hw/cam/settings.json (the dashboard's
Camera page writes it: {"fps": 120, "exposure": 400 or null for auto,
"gain": 190}). Exposure and gain go to the camera over UVC (hw.uvc_exposure)
as soon as the file changes; a new frame rate restarts ffmpeg in that mode.
--fps is the rate until the file names one.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from .vision import NamedCamera

OUT = Path(__file__).resolve().parents[1] / "out" / "hw" / "cam"
SETTINGS = OUT / "settings.json"
ROTATE = {0: [], 90: ["transpose=1"], 180: ["hflip,vflip"], 270: ["transpose=2"]}
# AVFoundation wants the mode's exact rate, not a round number.
RATES = NamedCamera.RATES


def read_settings() -> dict:
    try:
        return json.loads(SETTINGS.read_text())
    except (OSError, ValueError):
        return {}


class Controls:
    """Exposure and gain over UVC; errors are kept for the status, not raised."""

    def __init__(self):
        self.uvc, self.error, self.applied, self.ranges = None, None, {}, None

    def apply(self, s: dict) -> None:
        try:
            if self.uvc is None:
                from .uvc_exposure import UVCCamera
                self.uvc = UVCCamera()
                self.ranges = self.uvc.ranges()  # what this camera accepts, for the dashboard's sliders
            if s.get("exposure") is None:
                self.uvc.set_auto()
                exposure = None
            else:
                exposure = self.uvc.set_manual(int(s["exposure"]))
            gain = self.uvc.set_gain(int(s["gain"])) if s.get("gain") is not None else self.uvc.gain()
            self.applied = {"exposure": exposure, "gain": gain}
            self.error = None
        except Exception as e:  # noqa: BLE001 - the stream keeps running without control
            self.uvc, self.error = None, repr(e)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="Global Shutter Camera")
    p.add_argument("--size", default="1280x720")
    p.add_argument("--fps", type=int, default=30, choices=sorted(RATES))
    p.add_argument("--rotate", type=int, default=0, choices=sorted(ROTATE))
    p.add_argument("--quality", type=int, default=5, help="JPEG qscale, 2 (best) .. 31")
    a = p.parse_args(argv)

    OUT.mkdir(parents=True, exist_ok=True)
    frame, tmp, status = OUT / "frame.jpg", OUT / "frame.tmp.jpg", OUT / "status.json"
    vf = ROTATE[a.rotate]
    controls = Controls()

    def start(fps):
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "avfoundation", "-pixel_format", "nv12",
               "-framerate", RATES[fps], "-video_size", a.size, "-i", f"{a.device}:none",
               *(["-vf", ",".join(vf)] if vf else []), "-f", "image2pipe", "-c:v", "mjpeg", "-q:v", str(a.quality),
               "-"]
        return subprocess.Popen(cmd, stdout=subprocess.PIPE)

    settings = read_settings()
    fps = settings.get("fps") if settings.get("fps") in RATES else a.fps
    proc = start(fps)
    seen = SETTINGS.stat().st_mtime_ns if SETTINGS.exists() else 0
    apply_at = time.time() + 0.5  # once the stream runs: opening it can reset the camera's controls
    buf, n, n_last, last_status = b"", 0, 0, time.time()
    try:
        while True:
            chunk = proc.stdout.read(65536)
            if not chunk:
                break
            buf += chunk
            # ffmpeg's MJPEG frames run SOI (FFD8) .. EOI (FFD9).
            while (end := buf.find(b"\xff\xd9")) >= 0:
                start_i = buf.find(b"\xff\xd8")
                if 0 <= start_i < end:
                    tmp.write_bytes(buf[start_i:end + 2])
                    os.replace(tmp, frame)
                    n += 1
                buf = buf[end + 2:]
            now = time.time()
            mt = SETTINGS.stat().st_mtime_ns if SETTINGS.exists() else 0
            if mt != seen:
                seen, settings = mt, read_settings()
                want = settings.get("fps") if settings.get("fps") in RATES else fps
                if want != fps:
                    stop(proc)
                    fps, buf = want, b""
                    proc = start(fps)
                    apply_at = now + 0.5
                else:
                    apply_at = now
            if apply_at and now >= apply_at:
                controls.apply(settings)
                apply_at = 0
            if (dt := now - last_status) > 1.0:
                status.write_text(json.dumps({
                    "device": a.device, "size": a.size, "mode_fps": fps, "rotate": a.rotate, "frames": n,
                    "fps": round((n - n_last) / dt, 1), "updated": now, "pid": os.getpid(),
                    "exposure": controls.applied.get("exposure"), "gain": controls.applied.get("gain"),
                    "auto": controls.applied.get("exposure") is None if controls.applied else None,
                    "control_error": controls.error, "rates": sorted(RATES), "ranges": controls.ranges}))
                n_last, last_status = n, now
    finally:
        stop(proc)
    print("camera stream ended:", proc.returncode, flush=True)
    return 1


def stop(proc) -> None:
    """End an ffmpeg capture: AVFoundation's sometimes ignores SIGTERM, so kill after 2 s."""
    proc.terminate()
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    proc.stdout.close()


if __name__ == "__main__":
    raise SystemExit(main())
