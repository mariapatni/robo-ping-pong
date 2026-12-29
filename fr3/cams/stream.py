"""Keep each FR3 camera's newest picture on disk for the dashboard (fr3/dash/cameras.json, kind "file").

    .venv/bin/python -m fr3.cams.stream                    # both ELPs, as in CAMS below
    .venv/bin/python -m fr3.cams.stream --fps 80 --every 0.05

Cameras are opened by unique ID (fr3.cams.avcam), because both ELPs share one name. Each picture replaces
out/fr3/cams/live/<label>.jpg atomically; out/fr3/cams/live/status.json has the delivered rates. Run it in
tmux (it needs the terminal's camera permission). While it runs, the camera checks cannot open these cameras:
stop it first.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import cv2

from .avcam import AvCam

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out" / "fr3" / "cams" / "live"
# label -> (unique id, quarter turns clockwise to make it upright as mounted)
CAMS = {"elp-a": ("0x21000032e45234", 1), "elp-b": ("0x24000032e45234", 1)}
TURN = {0: None, 1: cv2.ROTATE_90_CLOCKWISE, 2: cv2.ROTATE_180, 3: cv2.ROTATE_90_COUNTERCLOCKWISE}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fps", type=float, default=80.0)
    p.add_argument("--size", default="1280x720")
    p.add_argument("--only", nargs="+", choices=sorted(CAMS), help="stream just these (one USB link cannot carry both)")
    p.add_argument("--every", type=float, default=0.05, help="s between pictures written")
    p.add_argument("--uid", action="append", default=[], metavar="LABEL=ID",
                   help="open this camera by this unique id: it is in another USB port than usual (the dashboard does this)")
    a = p.parse_args(argv)
    ports = {lab: (uid, CAMS[lab][1]) for lab, _, uid in (x.partition("=") for x in a.uid) if lab in CAMS and uid}
    cams_ids = {**CAMS, **ports}
    w, h = (int(x) for x in a.size.split("x"))
    OUT.mkdir(parents=True, exist_ok=True)
    cams = {lab: (AvCam("id:" + uid, w, h, a.fps, label=lab).start(), turn) for lab, (uid, turn) in cams_ids.items()
            if not a.only or lab in a.only}
    last, t0 = {lab: None for lab in cams}, time.monotonic()
    try:
        while True:
            time.sleep(a.every)
            for lab, (cam, turn) in cams.items():
                t, img = cam.latest()
                if img is None or t == last[lab]:
                    continue
                last[lab] = t
                if TURN[turn] is not None:
                    img = cv2.rotate(img, TURN[turn])
                tmp = OUT / f"{lab}.tmp.jpg"
                cv2.imwrite(str(tmp), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
                os.replace(tmp, OUT / f"{lab}.jpg")
            if time.monotonic() - t0 > 1:
                st = {lab: {"id": cam.uid, "rate_over_s": round(cam.recv[-1] - cam.recv[0], 1) if cam.recv else 0,
                            "fps": round((len(cam.recv) - 1) / (cam.recv[-1] - cam.recv[0]), 1) if len(cam.recv) > 1 else 0.0,
                            "events": cam.events[-3:]} for lab, (cam, _) in cams.items()}
                (OUT / "status.json").write_text(json.dumps({"updated": time.time(), "cams": st}))
                for cam, _ in cams.values():  # keep the last ~10 s only; this runs for hours
                    if len(cam.recv) > 1000:
                        k = len(cam.recv) - 800
                        del cam.recv[:k], cam.lum[:k], cam.pts_list[:k]
                t0 = time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        for cam, _ in cams.values():
            cam.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
