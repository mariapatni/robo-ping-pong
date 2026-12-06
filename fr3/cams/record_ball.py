"""Record Camera A while someone moves the ball around: training pictures for a ball-finding network (fr3/eye).

    .venv/bin/python -m fr3.cams.record_ball --name daylight --seconds 300     # tmux, fr3.cams.stream stopped

Saves every k-th frame as a JPEG (full resolution, the camera's own orientation) with its time, to
out/fr3/eye/rig/<date>-<name>/, plus frames.jsonl. The pictures show a private home and people: they stay in out/
(never the repo, never a shared page). The dashboard's Camera A view keeps updating while it records.
"""

from __future__ import annotations

import argparse
import json
import queue
import threading
import time
from pathlib import Path

import cv2

from .avcam import AvCam

ROOT = Path(__file__).resolve().parents[2]
CAM_ID = "0x21000032e45234"
LIVE = ROOT / "out" / "fr3" / "cams" / "live" / "elp-a.jpg"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="what the light is like, e.g. daylight, lamps, dusk")
    ap.add_argument("--seconds", type=float, default=300)
    ap.add_argument("--every", type=int, default=8, help="keep one frame in this many (80 fps / 8 = 10 a second)")
    a = ap.parse_args(argv)
    out = ROOT / "out" / "fr3" / "eye" / "rig" / f"{time.strftime('%Y%m%d-%H%M%S')}-{a.name}"
    out.mkdir(parents=True, exist_ok=True)
    cam = AvCam("id:" + CAM_ID, 1280, 720, 80.0, label="elp-a").start()
    end = time.time() + 15
    while len(cam.recv) < 20:
        if time.time() > end:
            cam.stop()
            raise SystemExit("no pictures: stop fr3.cams.stream / fr3.cams.coverage, and run this in tmux")
        time.sleep(0.05)
    q: queue.Queue = queue.Queue(200)
    meta = open(out / "frames.jsonl", "w")
    dropped = [0]

    def writer():
        while True:
            item = q.get()
            if item is None:
                return
            i, t, img = item
            name = f"{i:06d}.jpg"
            cv2.imwrite(str(out / name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            meta.write(json.dumps({"i": i, "t": t, "file": name}) + "\n")

    th = threading.Thread(target=writer, daemon=True)
    th.start()
    last, n, kept, shown = None, 0, 0, 0.0
    t_end = time.time() + a.seconds
    try:
        while time.time() < t_end:
            t, img = cam.latest()
            if t is None or t == last:
                time.sleep(0.002)
                continue
            last = t
            n += 1
            if n % a.every == 0:
                try:
                    q.put_nowait((kept, t, img.copy()))
                    kept += 1
                except queue.Full:
                    dropped[0] += 1
            if time.time() - shown > 0.2:
                shown = time.time()
                up = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
                cv2.putText(up, f"RECORDING {a.name}: {kept} kept, {int(t_end - time.time())} s left", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 40, 220), 2, cv2.LINE_AA)
                cv2.imwrite(str(LIVE.with_suffix(".part.jpg")), up, [cv2.IMWRITE_JPEG_QUALITY, 75])
                LIVE.with_suffix(".part.jpg").replace(LIVE)
    finally:
        cam.stop()
        q.put(None)
        th.join(timeout=30)
        meta.close()
        (out / "summary.json").write_text(json.dumps({"name": a.name, "frames_seen": n, "kept": kept, "dropped": dropped[0],
                                                      "every": a.every, "camera": CAM_ID, "orientation": "camera's own (1280x720)"}, indent=1))
    print(out, kept, "kept,", dropped[0], "dropped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
