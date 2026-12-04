"""Turn proposals into draft circles, pick what a person should look at, and write
out/fr3/eye/draft.json (plus a contact sheet per source for a quick look).

    out/fr3/eye/venv/bin/python -m fr3.eye.draft

A label is {x, y, r, k}: centre and radius in the pool picture's pixels, k = the ball's colour.
"""

from __future__ import annotations

import json
import math
import random

import cv2
import numpy as np

from .collect import EYE, POOL


# frames with people who are not part of the project in them
SKIP = {"arm-190535-raw36", "arm-190535-raw34", "armtest-000018", "armtest-001389"}


def colour(im, x, y, r):
    """orange / white / black / other, from the middle of the circle; and how orange (share of pixels)."""
    H, W = im.shape[:2]
    m = np.zeros((H, W), np.uint8)
    cv2.circle(m, (int(x), int(y)), max(2, int(r * 0.75)), 255, -1)
    px = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[m > 0].astype(int)
    if len(px) == 0:
        return "other", 0.0
    h, s, v = px[:, 0], px[:, 1], px[:, 2]
    org = float(((h >= 3) & (h <= 24) & (s > 85) & (v > 45)).mean())
    if org > 0.5:
        return "orange", org
    if np.median(v) < 75:
        return "black", org
    if np.median(s) < 80 and np.median(v) > 95:
        return "white", org
    return "other", org


def fit(im, box):
    """A circle for a box: the ball's outline by colour, if that agrees with the box, else the box's own circle."""
    x0, y0, x1, y1 = box
    bx, by, br = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0 + y1 - y0) / 4
    pad = 0.45 * br
    X0, Y0 = max(0, int(x0 - pad)), max(0, int(y0 - pad))
    X1, Y1 = min(im.shape[1], int(x1 + pad) + 1), min(im.shape[0], int(y1 + pad) + 1)
    roi = im[Y0:Y1, X0:X1]
    if min(roi.shape[:2]) < 5:
        return bx, by, br, False
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    yy, xx = np.mgrid[Y0:Y1, X0:X1]
    d = np.hypot(xx - bx, yy - by) / br
    core = np.median(lab[d < 0.5], axis=0) if (d < 0.5).any() else None
    if core is None:
        return bx, by, br, False
    dist = np.sqrt((((lab - core) * (0.45, 1, 1)) ** 2).sum(-1))
    g = np.clip(dist * 3, 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(g[d < 1.45].reshape(-1, 1), 0, 255, cv2.THRESH_OTSU)
    m = ((g <= t) & (d < 1.35)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) if br > 6 else m
    cn, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cn:
        return bx, by, br, False
    k = max(cn, key=cv2.contourArea)
    (x, y), r = cv2.minEnclosingCircle(cv2.convexHull(k))
    A = cv2.contourArea(cv2.convexHull(k))
    x, y, req = x + X0, y + Y0, math.sqrt(A / math.pi)
    good = A / (math.pi * r * r + 1e-6) > 0.8 and 0.8 < req / br < 1.2 and math.hypot(x - bx, y - by) < 0.25 * br
    return (x, y, (r + req) / 2, True) if good else (bx, by, br, False)


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0
    i = w * h
    area = lambda q: (q[2] - q[0]) * (q[3] - q[1])
    return max(i / (area(a) + area(b) - i), 0.9 * i / min(area(a), area(b)))


def draft(p, props):
    im = cv2.imread(str(POOL / f"{p['id']}.jpg"))
    keep, out = [], []
    for s, _, *b in sorted(props, key=lambda q: -q[0]):
        w, h = b[2] - b[0], b[3] - b[1]
        if min(w, h) < 4 or not 0.55 < w / h < 1.8 or any(iou(b, o) > 0.4 for o in keep):
            continue
        keep.append(b)
        x, y, r, fitted = fit(im, b)
        k, org = colour(im, x, y, r)
        need = {"lerobot": 0.12, "web": 0.15}.get(p["source"], 0.14)
        if s < need or k != p["ball"]:
            continue
        out.append({"x": round(x, 1), "y": round(y, 1), "r": round(r, 1), "k": k, "s": round(s, 2), "f": fitted})
    if p["source"].startswith("rig"):  # one ball on the table here, never several
        out = out[:1]
    return im, out[:25]


def sheet(items, f, w=240, h=160, cols=8):
    cells = []
    for n, (p, im, ls) in enumerate(items):
        im = im.copy()
        for l in ls:
            cv2.circle(im, (int(l["x"]), int(l["y"])), int(l["r"]) + 2, (255, 0, 255), max(2, im.shape[1] // 300))
        s = min(w / im.shape[1], h / im.shape[0])
        im, c = cv2.resize(im, None, fx=s, fy=s), np.zeros((h, w, 3), np.uint8)
        c[:im.shape[0], :im.shape[1]] = im
        cv2.putText(c, p["id"][-14:], (2, 11), 0, 0.36, (0, 255, 255), 1)
        cells.append(c)
    while len(cells) % cols:
        cells.append(np.zeros((h, w, 3), np.uint8))
    cv2.imwrite(str(f), np.vstack([np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)]))


def main():
    rng = random.Random(0)
    pool = json.loads((EYE / "pool.json").read_text())
    props = json.loads((EYE / "proposals.json").read_text())
    got = {}
    for p in pool:
        if p["id"] in props and p["id"] not in SKIP:
            im, ls = draft(p, props[p["id"]])
            got.setdefault(p["source"], []).append((p, im, ls))
    # how many pictures per source, with and without a ball
    want = {"rig-orange": (30, 6), "lerobot": (180, 25), "web": (270, 24), "rig-white": (70, 20), "rig-black": (70, 8), "rig-noball": (0, 56)}
    chosen = []
    for src, items in got.items():
        yes, no = [i for i in items if i[2]], [i for i in items if not i[2]]
        ny, nn = want[src]
        if src == "rig-noball":
            # no ball was out in these sessions: what was found (mandarins, mostly) is a mistake
            oops = [(p, im, []) for p, im, ls in yes]
            yes, no, ny = [], oops[:6] + no, 0
        if src != "web":  # a ball that has not moved since the last kept picture teaches little twice
            last, uniq = None, []
            for it in yes:
                l = max(it[2], key=lambda l: l["s"])
                if src == "rig-orange" or last is None or math.hypot(l["x"] - last[0], l["y"] - last[1]) > 0.5 * l["r"]:
                    uniq.append(it)
                    last = (l["x"], l["y"])
            yes = uniq
        if src == "web":
            yes.sort(key=lambda i: -max(l["s"] for l in i[2]))
            yes = [i for i in yes if len(i[2]) <= 12]
            a = yes[:ny]
        else:
            a = yes if len(yes) <= ny else [yes[int(k)] for k in np.linspace(0, len(yes) - 1, ny)]
        b = no if len(no) <= nn else rng.sample(no, nn)
        print(f"{src:11s} with ball {len(yes):4d} -> {len(a):3d}   without {len(no):4d} -> {len(b):3d}")
        chosen += a + b
    for src in got:
        its = [c for c in chosen if c[0]["source"] == src]
        for k in range(0, len(its), 72):
            sheet(its[k:k + 72], EYE / f"sheet_{src}_{k // 72}.jpg")
    out = [{**p, "labels": ls} for p, _, ls in chosen]
    (EYE / "draft.json").write_text(json.dumps(out, indent=0))
    print(len(out), "pictures,", sum(len(o["labels"]) for o in out), "circles")


if __name__ == "__main__":
    main()
