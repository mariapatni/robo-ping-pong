"""Build the label review page's files from draft.json into out/fr3/eye/review/ (publish that folder).

    out/fr3/eye/venv/bin/python -m fr3.eye.pack

Pictures keep the order of draft.json: sheet t holds pictures 48 t .. 48 t + 47, and the page
stores a person's edits one document per sheet (labels/s<t>), so the order must not change once
the page is published. img/ is capped at 960 px wide; the rings stay in pool pixels.
"""

from __future__ import annotations

import base64
import json
import shutil

import cv2
import numpy as np

from .collect import EYE, POOL

OUT = EYE / "review"
N, COLS, ROWS, TW, TH, CW, CH = 48, 8, 6, 240, 160, 120, 160


def main():
    rows = json.loads((EYE / "draft.json").read_text())
    for d in ("img", "pack", "thumb", "close"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
        for f in list((OUT / d).glob("*.jpg")) + list((OUT / d).glob("*.json")):
            f.unlink()
    out, sheets = [], {}
    for n, r in enumerate(rows):
        im = cv2.imread(str(POOL / f"{r['id']}.jpg"))
        H, W = im.shape[:2]
        s = min(1.0, 960 / max(W, H))
        small = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im
        cv2.imwrite(str(OUT / "img" / f"{r['id']}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 84])
        t, i = divmod(n, N)
        th, cl = sheets.setdefault(t, (np.full((TH * ROWS, TW * COLS, 3), 14, np.uint8), np.full((CH * ROWS, CW * COLS, 3), 14, np.uint8)))
        q = min(TW / W, TH / H)
        a = cv2.resize(im, (max(1, round(W * q)), max(1, round(H * q))), interpolation=cv2.INTER_AREA)
        y, x = (i // COLS) * TH + (TH - a.shape[0]) // 2, (i % COLS) * TW + (TW - a.shape[1]) // 2
        th[y:y + a.shape[0], x:x + a.shape[1]] = a
        if r["labels"]:
            l = min(r["labels"], key=lambda l: l["s"])  # the least sure ring, up close
            half = l["r"] * 2.1
            M = np.float32([[CW / (2 * half), 0, CW / 2 - l["x"] * CW / (2 * half)], [0, CW / (2 * half), CH / 2 - l["y"] * CW / (2 * half)]])
            c = cv2.warpAffine(im, M, (CW, CH), flags=cv2.INTER_AREA if half > CW else cv2.INTER_LINEAR, borderValue=(14, 14, 14))
            cv2.circle(c, (CW // 2, CH // 2), round(l["r"] * CW / (2 * half)), (214, 43, 255), 1, cv2.LINE_AA)
            y, x = (i // COLS) * CH, (i % COLS) * CW
            cl[y:y + CH, x:x + CW] = c
        sure = min([l["s"] + (0.1 if l["f"] else 0) for l in r["labels"]], default=0.0 if r["source"] in ("rig-white", "web") else 0.3)  # missed blurry balls go first
        out.append({"id": r["id"], "s": r["source"], "b": r["ball"], "w": W, "h": H, "t": t, "i": i, "q": round(sure, 2),
                    "c": [[l["x"], l["y"], l["r"], l["k"]] for l in r["labels"]]})
    for t, (th, cl) in sheets.items():
        cv2.imwrite(str(OUT / "thumb" / f"{t}.jpg"), th, [cv2.IMWRITE_JPEG_QUALITY, 82])
        cv2.imwrite(str(OUT / "close" / f"{t}.jpg"), cl, [cv2.IMWRITE_JPEG_QUALITY, 84])
    for k in range(0, len(out), 16):  # the big pictures, 16 to a file
        pic = {o["id"]: base64.b64encode((OUT / "img" / f"{o['id']}.jpg").read_bytes()).decode() for o in out[k:k + 16]}
        (OUT / "pack" / f"{k // 16}.json").write_text("[\n" + ",\n".join(json.dumps([a, b]) for a, b in pic.items()) + "\n]\n")
    shutil.rmtree(OUT / "img")
    (OUT / "labels.json").write_text("[\n" + ",\n".join(json.dumps(o, separators=(",", ":")) for o in out) + "\n]\n")
    shutil.copy(__file__.replace("pack.py", "review/index.html"), OUT / "index.html")
    print(len(out), "pictures", len(sheets), "sheets", sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) // 10**6, "MB")


if __name__ == "__main__":
    main()
