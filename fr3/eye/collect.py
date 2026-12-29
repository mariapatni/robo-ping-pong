"""Gather candidate pictures for the ball labels into out/fr3/eye/pool/ (+ pool.json).

    out/fr3/eye/venv/bin/python -m fr3.eye.collect

Reads the SO-101 material in out/hw/ (never changes it) and the downloads in
out/fr3/eye/raw/. Each picture is saved at up to 1280 px wide; `ball` says what colour
the ball in that source is, as white and black ones are recoloured before training.
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
EYE = ROOT / "out" / "fr3" / "eye"
POOL = EYE / "pool"
pool: list[dict] = []


def add(key, img, source, ball, origin):
    if img is None:
        return
    if max(img.shape[:2]) > 1280:
        s = 1280 / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(POOL / f"{key}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 93])
    pool.append({"id": key, "source": source, "ball": ball, "origin": origin, "w": img.shape[1], "h": img.shape[0]})


def video(path, n, key, source, ball):
    c = cv2.VideoCapture(str(path))
    total = int(c.get(7))
    for i in np.linspace(0.01, 0.99, n):
        k = int(total * i)
        c.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, im = c.read()
        if ok:
            add(f"{key}-{k:06d}", im, source, ball, f"{Path(path).relative_to(ROOT)}#{k}")


def stills(paths, key, source, ball):
    for p in paths:
        p = Path(p)
        add(f"{key}-{p.parent.name[-6:]}-{p.stem}", cv2.imread(str(p)), source, ball, str(p.relative_to(ROOT)))


def main():
    POOL.mkdir(parents=True, exist_ok=True)
    hw = ROOT / "out" / "hw"
    # our rig, the orange ball in view (and the orange arm)
    for d in ("20261112_202050", "20261113_220048"):
        stills(sorted(glob.glob(str(hw / "stag_cal" / d / "raw*.jpg"))), "rig", "rig-orange", "orange")
    # our rig, orange arm, usually no ball: the hardest things to tell from the ball
    for d in ("20261112_190535", "20261112_212427", "20261113_194441", "20261114_222617"):
        stills(sorted(glob.glob(str(hw / "stag_cal" / d / "raw*.jpg")))[::4], "arm", "rig-noball", "orange")
    video(hw / "arm2_bringup_20261112" / "armtest.mp4", 10, "armtest", "rig-noball", "orange")
    video(hw / "session_173528_small.mp4", 24, "session", "rig-noball", "orange")
    # our rig, other ball colours
    video(hw / "clips" / "front_lit.mp4", 120, "lit", "rig-white", "white")
    video(hw / "clips" / "front_lit_moved_camera.mp4", 120, "moved", "rig-white", "white")
    for d, step in (("20261022_112053", 60), ("20261022_114039", 45)):
        stills(sorted(glob.glob(str(hw / "ball_hover" / d / "frames" / "*.jpg")))[::step], "hover", "rig-black", "black")
    # public LeRobot sets
    raw = EYE / "raw"
    video(raw / "hf_so100" / "main.mp4", 120, "so100m", "lerobot", "orange")
    video(raw / "hf_so100" / "gripper.mp4", 80, "so100g", "lerobot", "orange")
    for p in sorted(glob.glob(str(raw / "hf_dunk" / "*.mp4"))):
        video(p, 24, ("dunkm" if "main" in p else "dunkg") + p[-8:-4], "lerobot", "orange")
    for v, n in (("high", 3), ("low", 2), ("lw", 5)):
        video(raw / "hf_aloha" / f"{v}.mp4", n, f"aloha{v}", "lerobot", "orange")
    # web photos: ImageNet's "ping-pong ball"
    for split in ("train", "val"):
        t = pq.read_table(raw / "hf_imagenet" / f"{split}.parquet")
        for i, r in enumerate(t["image"].to_pylist()):
            add(f"web-{split[0]}{i:04d}", cv2.imdecode(np.frombuffer(r["bytes"], np.uint8), 1), "web", "orange",
                f"hf:mlnomad/imnet1k_ping-pong_ball/{split}/{i}")
    (EYE / "pool.json").write_text(json.dumps(pool, indent=0))
    for s in sorted({p["source"] for p in pool}):
        print(s, sum(p["source"] == s for p in pool))


if __name__ == "__main__":
    main()
