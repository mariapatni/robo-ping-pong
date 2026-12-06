"""Exposure experiments on Camera A: what fixed, auto and alternating ("multi") exposure cost in frame rate and time.

    .venv/bin/python -m fr3.cams.exposure_lab            # tmux; fr3.cams.stream stopped. Never moves the arm.

  A  fixed exposures 0.5-12 ms and auto, 1280x720 at 80 fps: frames delivered, gaps, brightness, blown-out pixels
  B  how many frames an exposure change takes to show
  C  alternating short/long exposure every frame (the raw material of multi-exposure)
  D  the faster modes: 1280x720 at 120 and 200 fps, 1920x1080 at 120 fps
Writes out/fr3/cams/exposure/lab.json and one picture per setting (private: stays in out/). Leaves the camera on auto.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from .avcam import AvCam

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out" / "fr3" / "cams" / "exposure"
CAM, LOC = "0x21000032e45234", "0x00210000"
CTL = ROOT / "out" / "fr3" / "cams" / "bin" / "uvcctl"


class Ctl:
    def __init__(self):
        self.p = subprocess.Popen([str(CTL), LOC, "serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

    def send(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()
        return self.p.stdout.readline().strip()

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=5)


def y_plane(cam):
    with cam._lock:
        raw, t = getattr(cam, "_raw", None), getattr(cam, "_raw_t", None)
    return (None, None) if raw is None else (t, raw[: cam.h])


def watch(cam, seconds):
    """Frames for `seconds`: arrival times and the mean / blown / dark share of each frame's brightness."""
    rows, last, end = [], None, time.monotonic() + seconds
    while time.monotonic() < end:
        t, y = y_plane(cam)
        if t is None or t == last:
            time.sleep(0.0005)
            continue
        last = t
        s = y[::4, ::4]
        rows.append((t, float(s.mean()), float((s >= 250).mean()), float((s <= 16).mean())))
    return rows


def stats(rows):
    t = np.array([r[0] for r in rows])
    gaps = np.diff(t) * 1e3 if len(t) > 1 else np.array([0.0])
    return {"fps": round((len(t) - 1) / (t[-1] - t[0]), 1) if len(t) > 1 else 0, "gap_ms_median": round(float(np.median(gaps)), 2),
            "gap_ms_p99": round(float(np.percentile(gaps, 99)), 2), "brightness": round(float(np.mean([r[1] for r in rows])), 1),
            "blown_pct": round(100 * float(np.mean([r[2] for r in rows])), 2), "dark_pct": round(100 * float(np.mean([r[3] for r in rows])), 2)}


def snap(cam, name):
    _, img = cam.latest()
    if img is not None:
        cv2.imwrite(str(OUT / f"{name}.jpg"), cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), [cv2.IMWRITE_JPEG_QUALITY, 85])


def open_cam(w, h, rate):
    cam = AvCam("id:" + CAM, w, h, float(rate), label="elp-a").start()
    end = time.monotonic() + 15
    while len(cam.recv) < 10:
        if time.monotonic() > end:
            cam.stop()
            raise SystemExit(f"no pictures at {w}x{h} {rate}: stop fr3.cams.stream; run in tmux")
        time.sleep(0.05)
    return cam


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"made": time.strftime("%Y-%m-%d %H:%M"), "kind": "real", "camera": "Camera A " + CAM}
    ctl = Ctl()
    cam = open_cam(1280, 720, 80)
    try:
        # A: fixed exposures and auto
        res["A_fixed"] = {}
        ctl.send("auto")
        time.sleep(1.5)
        res["A_fixed"]["auto"] = stats(watch(cam, 3.0))
        snap(cam, "A-auto")
        for e in (5, 10, 20, 40, 80, 120):  # 100 us units: 0.5 to 12 ms
            ack = ctl.send(f"e {e}")
            time.sleep(0.6)
            res["A_fixed"][f"{e / 10:g} ms"] = {**stats(watch(cam, 3.0)), "set": ack}
            snap(cam, f"A-{e / 10:g}ms")
            print("A", e, res["A_fixed"][f"{e / 10:g} ms"], flush=True)
        # B: how many frames until a change shows
        res["B_switch"] = []
        for lo, hi in ((10, 80), (80, 10)) * 3:
            ctl.send(f"e {lo}")
            time.sleep(0.5)
            base = watch(cam, 0.2)
            t_cmd = time.monotonic()
            ctl.send(f"e {hi}")
            after = watch(cam, 0.3)
            b0, b1 = np.mean([r[1] for r in base]), None
            target = np.mean([r[1] for r in after[-5:]])
            mid = (b0 + target) / 2
            k = next((i for i, r in enumerate(after) if (r[1] - mid) * (target - b0) > 0), None)
            res["B_switch"].append({"from_ms": lo / 10, "to_ms": hi / 10, "frames_until_change": k,
                                    "ms_until_change": None if k is None else round(1e3 * (after[k][0] - t_cmd), 1)})
        print("B", res["B_switch"], flush=True)
        # C: alternate every frame
        seq, last, n, end = [], None, 0, time.monotonic() + 3.0
        while time.monotonic() < end:
            t, y = y_plane(cam)
            if t is None or t == last:
                time.sleep(0.0003)
                continue
            last = t
            n += 1
            seq.append((t, float(y[::4, ::4].mean()), n % 2))
            ctl.send(f"e {10 if n % 2 else 80}")
        b = np.array([s[1] for s in seq])
        jumps = np.abs(np.diff(b))
        res["C_alternate"] = {**stats([(s[0], s[1], 0, 0) for s in seq]), "brightness_first_20": [round(x) for x in b[:20]],
                              "frames_that_changed_pct": round(100 * float(np.mean(jumps > 0.25 * (b.max() - b.min()))), 1)}
        print("C", res["C_alternate"], flush=True)
        ctl.send("auto")
    finally:
        cam.stop()
    # D: the faster modes, on auto
    res["D_modes"] = {}
    for w, h, rate in ((1280, 720, 120), (1280, 720, 200), (1920, 1080, 120), (1920, 1080, 80)):
        try:
            cam = open_cam(w, h, rate)
            time.sleep(1.0)
            r = stats(watch(cam, 3.0))
            ctl.send("e 40")
            time.sleep(0.6)
            r4 = stats(watch(cam, 3.0))
            ctl.send("auto")
            res["D_modes"][f"{w}x{h} @{rate}"] = {"auto": r, "4 ms": r4}
            snap(cam, f"D-{w}x{h}-{rate}")
            cam.stop()
            print("D", w, h, rate, res["D_modes"][f"{w}x{h} @{rate}"], flush=True)
        except SystemExit as e:
            res["D_modes"][f"{w}x{h} @{rate}"] = {"error": str(e)}
    ctl.close()
    subprocess.run([str(CTL), LOC, "auto"], capture_output=True)
    (OUT / "lab.json").write_text(json.dumps(res, indent=1))
    print(OUT / "lab.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
