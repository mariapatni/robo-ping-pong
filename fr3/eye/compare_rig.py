"""The trained network against the colour finders, on pictures none of them was tuned or trained on.

    out/fr3/eye/venv/bin/python -m fr3.eye.compare_rig      -> out/fr3/eye/rig/model/compare.json

Held-out: the last 15% of each of today's sessions (daylight, blinds closed), the Nov pool's held-out tenth, and all of
the shadow run under the room lamps (no ball in view: anything found there is a false ball). Each method gets the
same pictures. A hit is within max(10 px, 0.8 radius) of the label.
"""

from __future__ import annotations

import json
import math
import time

import cv2
import numpy as np
import torch

from . import train_rig as T
from .nets import Finder


def colour_finders():
    from fr3.cams.ball import Colours, Finder as ColourFinder
    from fr3.cams.flight import BrightFinder
    old = json.loads((T.ROOT / "out/fr3/cams/ball_colour_roomlight_20261206.json").read_text())
    new = json.loads((T.ROOT / "out/fr3/cams/ball_colour.json").read_text())
    mk = lambda d: Colours(tuple(d["b_window"]), float(d["b_search"]), float(d["l_min"]), tuple(d["a_range"]))
    return {"colour, room-light settings (last night)": ColourFinder(mk(old)), "colour, daylight settings + highlight (today)": BrightFinder(mk(new))}


def main():
    rows = json.loads((T.RIG / "labels.json").read_text())
    _, test = T.split(rows)
    net = Finder()
    net.load_state_dict(torch.load(T.OUT / "weights.pt", map_location="cpu"))
    net.eval()
    methods = {"network (trained today)": None, **colour_finders()}
    res = {m: {} for m in methods}
    times = {m: [] for m in methods}
    for r in test:
        full = cv2.imread(str(T.ROOT / r["file"]))
        if full.shape[1] != 1280:
            full = cv2.resize(full, (1280, 720))
        for m, f in methods.items():
            t0 = time.perf_counter()
            if f is None:
                x, _, _ = T.sample(r, None, aug=False)
                with torch.no_grad():
                    p, u, v, rr = T.decode(net(x[None])[0])
                found = p >= 0.3
            else:
                z = f.search(full)
                found, (u, v) = z is not None, (z[:2] if z is not None else (0, 0))
            times[m].append(time.perf_counter() - t0)
            g = res[m].setdefault(r["light"], {"n": 0, "pos": 0, "hit": 0, "false": 0})
            g["n"] += 1
            if r["ball"]:
                g["pos"] += 1
                g["hit"] += bool(found and math.hypot(u - r["ball"][0], v - r["ball"][1]) < max(10.0, 0.8 * r["ball"][2]))
            else:
                g["false"] += bool(found)
    out = {}
    for m in methods:
        out[m] = {"ms_median": round(1e3 * float(np.median(times[m])), 2), "by_light": {}}
        for light, g in res[m].items():
            neg = g["n"] - g["pos"]
            out[m]["by_light"][light] = {"pictures": g["n"], "found_pct": round(100 * g["hit"] / g["pos"], 1) if g["pos"] else None,
                                         "false_ball_pct": round(100 * g["false"] / neg, 1) if neg else None}
    (T.OUT / "compare.json").write_text(json.dumps(out, indent=1))
    for m, o in out.items():
        print(f"{m:48s} {o['ms_median']:6.2f} ms ", {k: (v["found_pct"], v["false_ball_pct"]) for k, v in o["by_light"].items()})


if __name__ == "__main__":
    main()
