"""Can the finder see the ball everywhere in the picture? Move the ball around; it fills in a 3x3 grid.

    .venv/bin/python -m fr3.cams.coverage                 # reads fr3.cams.stream's pictures: no camera of its own, no arm
    .venv/bin/python -m fr3.cams.coverage --live          # opens Camera A itself (tmux; stream stopped), shows on the dashboard

Uses the colour finder of fr3/cams/ball.py on the WHOLE picture (window around the last place, full search when lost).
Cells are as the picture is shown on the dashboard (turned upright). Writes out/fr3/cams/coverage/state.json after
every picture, and coverage.jpg: the picture with the grid, the ball ring, and each cell's count.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .ball import load_colours
from .flight import best_finder

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "out" / "fr3" / "cams" / "live"
OUT = ROOT / "out" / "fr3" / "cams" / "coverage"
ROWS = ["top", "middle", "bottom"]
COLS = ["left", "centre", "right"]


def cell_of(x, y, w, h):
    return min(2, int(3 * y / h)), min(2, int(3 * x / w))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", default="elp-a")
    ap.add_argument("--seconds", type=float, default=1800)
    ap.add_argument("--live", action="store_true", help="open the camera itself and write the dashboard's picture")
    a = ap.parse_args(argv)
    cam = None
    if a.live:
        from .avcam import AvCam
        from .flight import CAMS
        cam = AvCam("id:" + CAMS[a.cam[-1]], 1280, 720, 80.0, label=a.cam).start()
        t_wait = time.time() + 15
        while len(cam.recv) < 20:
            if time.time() > t_wait:
                cam.stop()
                raise SystemExit("no pictures: is fr3.cams.stream still running, and is this in tmux?")
            time.sleep(0.05)
    shown = 0.0
    OUT.mkdir(parents=True, exist_ok=True)
    f = best_finder(load_colours())
    src = SRC / f"{a.cam}.jpg"
    stamp, last, miss = None, None, 0
    grid = {"found": np.zeros((3, 3), int), "radius": [[[] for _ in range(3)] for _ in range(3)]}
    n = found = 0
    jumps = []
    end = time.time() + a.seconds
    while time.time() < end:
        if cam is not None:
            st, img = cam.latest()
            if st is None or st == stamp:
                time.sleep(0.003)
                continue
            stamp = st
            img = img.copy()
            up = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        else:
            try:
                st = src.stat().st_mtime_ns
            except FileNotFoundError:
                time.sleep(0.2)
                continue
            if st == stamp:
                time.sleep(0.03)
                continue
            stamp = st
            up = cv2.imread(str(src))
            if up is None:
                continue
            img = cv2.rotate(up, cv2.ROTATE_90_COUNTERCLOCKWISE)  # back to the camera's own 1280x720
        t0 = time.perf_counter()
        z = None
        if last is not None and miss < 3:
            z = f.window(img, last[:2], last[2], speed=400.0)
        mode = "window"
        if z is None:
            z, mode = f.search(img), "search"
        ms = 1e3 * (time.perf_counter() - t0)
        n += 1
        res = {"n": n, "t": time.time(), "found": z is not None, "mode": mode, "ms": round(ms, 2)}
        if z is not None:
            u, v, r = z
            # native (u, v) -> upright (x, y): turned 90 deg clockwise, x = H - 1 - v, y = u
            x, y = img.shape[0] - 1 - v, u
            ri, ci = cell_of(x, y, up.shape[1], up.shape[0])
            if last is not None and miss == 0 and np.hypot(u - last[0], v - last[1]) > 150:
                jumps.append({"n": n, "from": [round(last[0]), round(last[1])], "to": [round(u), round(v)]})
            grid["found"][ri, ci] += 1
            grid["radius"][ri][ci].append(float(r))
            last, miss = z, 0
            found += 1
            res.update(px=[round(float(u), 1), round(float(v), 1), round(float(r), 1)], upright=[round(float(x)), round(float(y))], cell=f"{ROWS[ri]} {COLS[ci]}")
        else:
            miss += 1
            if miss >= 3:
                last = None
        cells = {f"{ROWS[i]} {COLS[j]}": {"found": int(grid["found"][i, j]),
                                          "radius_px": round(float(np.median(grid["radius"][i][j])), 1) if grid["radius"][i][j] else None}
                 for i in range(3) for j in range(3)}
        state = {**res, "pictures": n, "found_pct": round(100 * found / n, 1), "cells": cells, "jumps": jumps[-10:]}
        (OUT / "state.part.json").write_text(json.dumps(state))
        (OUT / "state.part.json").replace(OUT / "state.json")
        with open(OUT / "log.jsonl", "a") as fh:
            fh.write(json.dumps(res) + "\n")
        # the picture, upright, with the grid
        vis = up.copy()
        H, W = vis.shape[:2]
        for k in (1, 2):
            cv2.line(vis, (W * k // 3, 0), (W * k // 3, H), (60, 120, 60), 2)
            cv2.line(vis, (0, H * k // 3), (W, H * k // 3), (60, 120, 60), 2)
        for i in range(3):
            for j in range(3):
                c = grid["found"][i, j]
                cv2.putText(vis, str(c), (W * j // 3 + 10, H * i // 3 + 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                            (60, 200, 60) if c >= 5 else (60, 60, 230), 3, cv2.LINE_AA)
        if z is not None:
            cv2.circle(vis, (int(x), int(y)), int(r) + 6, (0, 255, 255), 3, cv2.LINE_AA)
        if time.time() - shown > 0.15:  # pictures to disk ~7 a second; the finder runs on every frame
            shown = time.time()
            cv2.imwrite(str(OUT / "raw.part.png"), up)  # the clean picture, for measuring colours
            (OUT / "raw.part.png").replace(OUT / "raw.png")
            cv2.imwrite(str(OUT / "coverage.part.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 75])
            (OUT / "coverage.part.jpg").replace(OUT / "coverage.jpg")
            if cam is not None:  # the dashboard's Camera A view shows the grid while this runs
                cv2.imwrite(str(SRC / f"{a.cam}.part.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 75])
                (SRC / f"{a.cam}.part.jpg").replace(SRC / f"{a.cam}.jpg")
    if cam is not None:
        cam.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
