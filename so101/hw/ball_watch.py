"""Follow the ball in the live camera view, continuously, for the dashboard's
Camera page to draw over the image.

    .venv/bin/python -m hw.ball_watch                 # the orange ball
    .venv/bin/python -m hw.ball_watch --ball white

Reads each new out/hw/cam/frame.jpg that hw.cam_stream writes (it never opens
the camera itself), finds the ball with hw.ball_fast.OrangeFinder (a colour
test in a small window around the prediction, ~0.2 ms; a full-frame search
when lost; --slow uses hw.vision.BallDetector instead, ~25 ms), and follows
the ball with hw.ball_track2d.Track2D: a Kalman filter in pixels that weighs
every candidate by how ball-like it looks, how well its size fits, and how
likely its position is under the prediction - and coasts on the prediction
when nothing is believable, rather than jumping. Writes out/hw/cam/ball.json:
the filtered ball, its uncertainty, every candidate's confidence, and how often
the ball was seen over the last couple of seconds. Runs as fast as it can,
skipping frames it can't keep up with.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import time
from pathlib import Path

import math
import zlib

import cv2
import numpy as np

from .ball_fast import COLOUR_FILE, OrangeFinder, candidate, load_colours
from .ball_track2d import Track2D, Track2DConfig
from .vision import BallDetector, DetectorConfig

CAM = Path(__file__).resolve().parents[1] / "out" / "hw" / "cam"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ball", choices=("orange", "white"), default="orange")
    p.add_argument("--window-s", type=float, default=2.0, help="seconds the 'seen in' share covers")
    p.add_argument("--min-r", type=float, default=10.0,
                   help="smallest radius (px) taken for the ball: from ~1-1.5 m it is 14-24 px; orange arm parts "
                        "come out at 3-9")
    p.add_argument("--slow", action="store_true", help="hw.vision.BallDetector (full frame, ~25 ms) instead")
    a = p.parse_args(argv)
    if a.ball != "orange" and not a.slow:
        raise SystemExit("the fast finder is for the orange ball; use --slow for a white one")

    det = BallDetector(DetectorConfig(ball=a.ball)) if a.slow else None
    # The colour test for the camera's setting (out/hw/cam/ball_colour.json), reloaded when it changes.
    colour_mt = COLOUR_FILE.stat().st_mtime_ns if COLOUR_FILE.exists() else 0
    colours, colour_for = load_colours()
    finder = OrangeFinder(scale=0.5, colours=colours)
    cam_settings = CAM / "settings.json"
    print(f"colour test {colours} (measured for {colour_for})", flush=True)
    # The fast finder places a still ball to 0.2-0.7 px (dim light to a warm lamp), so the filter
    # trusts it more and can follow quicker motion than BallDetector's ~4 px jitter allowed; 2 px
    # leaves room before a good measurement is refused (at 1 px the track was lost more easily).
    track = Track2D(Track2DConfig(min_r=a.min_r) if a.slow else
                    Track2DConfig(min_r=a.min_r, pos_sigma_min=2.0, pos_sigma_frac=0.0, accel_sigma=3000.0))
    last_crc, repeats, writes = None, 0, 0
    lat: collections.deque = collections.deque(maxlen=240)  # frame written -> its detection, ms
    win = {'t': time.time(), 'writes': 0, 'repeats': 0, 'n': 0}
    rates = {}
    colour_ok = True
    frame, out, tmp = CAM / "frame.jpg", CAM / "ball.json", CAM / "ball.tmp.json"
    hist: collections.deque = collections.deque()  # (time, seen this frame)
    last_mt, n, t_rate, n_rate, rate = 0, 0, time.time(), 0, 0.0
    print(f"watching {frame} for the {a.ball} ball", flush=True)
    while True:
        try:
            mt = frame.stat().st_mtime_ns
        except FileNotFoundError:
            time.sleep(0.1)
            continue
        if mt == last_mt:
            time.sleep(0.0005)  # a new frame every ~8 ms at 120 fps: look often
            continue
        last_mt = mt
        writes += 1
        t0 = time.perf_counter()
        try:
            raw = frame.read_bytes()
        except FileNotFoundError:
            continue
        # The camera repeats frames when it can't keep its rate (dim light): nothing new to measure.
        crc = zlib.crc32(raw)
        if crc == last_crc:
            repeats += 1
            continue
        last_crc = crc
        t = mt / 1e9  # the frame's time: when it was written
        try:
            if a.slow:
                img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if img is None:  # caught mid-replace
                    continue
                det(img)
                choices = track.step(t, det.candidates)
                size = img.shape[1], img.shape[0]
            else:
                img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
                if img is None:
                    continue
                pos = track.position
                if pos is None:
                    z = finder.search(img)
                else:  # look where the filter expects it now
                    (vu, vv), ahead = track.velocity, max(t - track.t, 0.0)
                    z = finder.window(img, (pos[0] + vu * ahead, pos[1] + vv * ahead), pos[2], math.hypot(vu, vv))
                choices = track.step(t, [candidate(z)] if z else [])
                size = 2 * img.shape[1], 2 * img.shape[0]
        except Exception as e:  # noqa: BLE001
            print(f"a frame failed: {e!r}", flush=True)
            continue
        ms = (time.perf_counter() - t0) * 1000
        now = time.time()
        chosen = next((c for c in choices if c.chosen), None)
        hist.append((now, chosen is not None))
        while hist and now - hist[0][0] > a.window_s:
            hist.popleft()
        n += 1
        lat.append((now - t) * 1000)
        if now - t_rate >= 1.0:
            rate, n_rate, t_rate = (n - n_rate) / (now - t_rate), n, now
            # Per second: frames the stream wrote, how many were new images, how many were processed.
            span = now - win["t"]
            mt_c = COLOUR_FILE.stat().st_mtime_ns if COLOUR_FILE.exists() else 0
            if mt_c != colour_mt:
                colour_mt = mt_c
                colours, colour_for = load_colours()
                finder.c = colours
                print(f"colour test reloaded: {colours} (measured for {colour_for})", flush=True)
            try:
                cam = json.loads(cam_settings.read_text())
            except (OSError, ValueError):
                cam = {}
            colour_ok = colour_for is None or all(cam.get(k) == v for k, v in colour_for.items())
            rates = {"colour_for": colour_for, "colour_matches_camera": colour_ok,
                     "written_per_s": round((writes - win["writes"]) / span, 1),
                     "new_per_s": round((writes - win["writes"] - (repeats - win["repeats"])) / span, 1),
                     "processed_per_s": round((n - win["n"]) / span, 1)}
            win = {"t": now, "writes": writes, "repeats": repeats, "n": n}

        pos, ell = track.position, track.ellipse()
        try:
            write(tmp, out, {
                "ball": a.ball, "t": now, "frame_mtime": t, "size": list(size),
                "finder": "slow" if a.slow else finder.mode, "repeated_frames": repeats,
                "state": track.state,  # searching, starting, tracking or coasting
                "best": None if pos is None else {"u": round(pos[0], 1), "v": round(pos[1], 1),
                                                  "r": round(pos[2], 1)},
                "velocity": None if pos is None else [round(x, 1) for x in track.velocity],
                "ellipse": None if ell is None else [round(x, 2) for x in ell],  # 2-sigma half-axes px, angle deg
                "measured": None if chosen is None else {"u": round(float(chosen.u), 1),
                                                         "v": round(float(chosen.v), 1)},
                "candidates": [{"u": round(float(c.u), 1), "v": round(float(c.v), 1), "r": round(float(c.r), 1),
                                "look": round(float(c.look), 2), "confidence": round(c.confidence, 3),
                                "sigmas": None if c.sigmas is None else round(c.sigmas, 1), "chosen": c.chosen}
                               for c in choices[:8]],
                "none_confidence": round(track.none_confidence, 3),
                "found_share": round(sum(f for _, f in hist) / len(hist), 3), "window_s": a.window_s,
                "min_r": a.min_r, "detect_ms": round(ms, 2), "rate": round(rate, 1), "pid": os.getpid(), **rates,
                "latency_ms": [round(float(np.median(lat)), 2), round(float(np.percentile(lat, 95)), 2)]})
        except Exception as e:  # noqa: BLE001 - one bad frame must not stop the watch
            print(f"skipped a frame: {e!r}", flush=True)


def write(tmp: Path, out: Path, obj: dict) -> None:
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, out)


if __name__ == "__main__":
    raise SystemExit(main())
