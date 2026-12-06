"""Labels for training the ball network, from three places, each with how sure we are.

    .venv/bin/python -m fr3.eye.rig_labels          -> out/fr3/eye/rig/labels.json, and doubt.jpg (the frames to check)

1. Today's rig recordings (out/fr3/eye/rig/<session>/): OWLv2's best box beside the colour finder (fr3/cams/flight.py
   BrightFinder). They agree -> "sure" (the OWLv2 box). OWLv2 sure alone (score >= 0.35) -> "owl". Neither sees a ball
   -> "none". Anything else -> "doubt", left out of training until someone looks.
2. The November pool (out/fr3/eye/draft.json, reviewed on 2026-11-24/25): orange balls only; rig-noball as "none".
3. The shadow balance run under the room lamps (2026-12-06 01:29): no ball in view -> "none" unless OWLv2 is sure.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EYE = ROOT / "out" / "fr3" / "eye"
RIG = EYE / "rig"
SESSIONS = {"20261206-093850-daylight": "daylight", "20261206-094224-blinds-closed": "blinds-closed",
            "20261206-012912-shadow-lamps": "lamps-no-ball"}
AGREE_PX = 8.0
OWL_SURE, OWL_NONE = 0.35, 0.10


def owl_ball(boxes):
    if not boxes:
        return None, 0.0
    s, x0, y0, x1, y1 = boxes[0]
    w, h = x1 - x0, y1 - y0
    if not (0.6 < w / max(h, 1) < 1.6) or max(w, h) > 120:  # not a ball-shaped box
        return None, s
    return ((x0 + x1) / 2, (y0 + y1) / 2, (w + h) / 4), s


def main():
    from fr3.cams.ball import load_colours
    from fr3.cams.flight import BrightFinder
    finder = BrightFinder(load_colours())
    rows, doubt = [], []
    for sess, light in SESSIONS.items():
        d = RIG / sess
        owl = json.loads((d / "owl.json").read_text()) if (d / "owl.json").exists() else {}
        for name, boxes in sorted(owl.items()):
            img = cv2.imread(str(d / name))
            if img is None:
                continue
            z = finder.search(img)
            o, s = owl_ball(boxes)
            if o is not None and z is not None and np.hypot(o[0] - z[0], o[1] - z[1]) < max(AGREE_PX, 0.6 * o[2]) and s >= 0.15:
                kind, ball = "sure", o
            elif o is not None and s >= OWL_SURE:
                kind, ball = "owl", o
            elif s < OWL_NONE and z is None:
                kind, ball = "none", None
            elif light == "lamps-no-ball" and (o is None or s < OWL_SURE):
                kind, ball = "none", None  # the ball was never in view in that run
            else:
                kind, ball = "doubt", o or z
            r = {"file": str((d / name).relative_to(ROOT)), "light": light, "session": sess, "kind": kind,
                 "ball": None if ball is None else [round(float(a), 1) for a in ball], "owl": round(float(s), 3),
                 "colour": None if z is None else [round(float(a), 1) for a in z]}
            rows.append(r)
            if kind == "doubt":
                doubt.append(r)
    pool = json.loads((EYE / "draft.json").read_text())
    for p in pool:
        f = EYE / "pool" / f"{p['id']}.jpg"
        if not f.exists():
            continue
        oranges = [l for l in p.get("labels", []) if l.get("k") == "orange"]
        if p["source"] == "rig-noball":
            rows.append({"file": str(f.relative_to(ROOT)), "light": "nov-rig-lamp", "session": "pool", "kind": "none", "ball": None})
        elif oranges and p["ball"] == "orange":
            l = oranges[0]
            rows.append({"file": str(f.relative_to(ROOT)), "light": "nov-" + p["source"], "session": "pool", "kind": "sure",
                         "ball": [l["x"], l["y"], l["r"]], "more": [[q["x"], q["y"], q["r"]] for q in oranges[1:]]})
    (RIG / "labels.json").write_text(json.dumps(rows, indent=0))
    from collections import Counter
    print(Counter((r["light"], r["kind"]) for r in rows))
    # the doubtful frames, for a person to look at
    tiles = []
    for r in doubt[:96]:
        img = cv2.imread(str(ROOT / r["file"]))
        for b, col in ((r["ball"], (0, 255, 255)), (r["colour"], (255, 0, 255))):
            if b:
                cv2.circle(img, (int(b[0]), int(b[1])), int(b[2]) + 10, col, 4)
        up = cv2.resize(cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), (144, 256))
        cv2.putText(up, f"{r['owl']:.2f}", (4, 14), 0, 0.45, (0, 0, 255), 1)
        tiles.append(up)
    if tiles:
        while len(tiles) % 12:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(RIG / "doubt.jpg"), np.vstack([np.hstack(tiles[i:i + 12]) for i in range(0, len(tiles), 12)]))
    print(len(doubt), "doubtful frames, first 96 in", RIG / "doubt.jpg")


if __name__ == "__main__":
    main()
