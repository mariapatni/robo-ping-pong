"""The orange ball in about 0.2 ms a frame: a colour test in a small window
around where the tracker expects it, its centre from the mask's moments, and a
full-frame search only when the track is lost.

Found by experiment on recorded clips of the live stream (a still ball under
the room's light at auto exposure, gain 70, 120 fps), against hw.vision's
BallDetector + hw.ball_track2d:

                          BallDetector     this
    still-ball jitter     3.1-4.3 px       0.08-0.15 px (filtered)
    jumps over 8 px       130 a clip       0
    radius                14-16 px         22.0 px (the true one)
    time a frame          25-28 ms         0.2 ms (+1 ms JPEG decode)

BallDetector's jitter came from its sub-pixel refinement switching between a
Hough fit and a threshold fallback that disagree by ~5 px; its cost from
full-frame float work. Here, in Lab:

    window   b (yellowness) above an Otsu threshold taken inside the window,
             clamped to Colours.b_window (between the table and the ball), L
             above l_min, a within a_range (below the pink tape).
             The biggest blob, discounted by its distance from the
             prediction; one wider than MERGED x the ball has run into the
             table and is refused. Centre from its moments; radius from its
             width, as the shaded underside shortens its height.
    search   b >= Colours.b_search on every second pixel; each blob re-checked at
             working resolution for roundness (fill, circularity, aspect,
             size), as the arm's printed parts are the same orange.

Coordinates in and out are full-resolution pixels; `scale` is the image's
(0.5 for a frame decoded with cv2.IMREAD_REDUCED_COLOR_2).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

@dataclass(frozen=True)
class Colours:
    """The ball's colour test, in Lab, for one camera setting (colours shift with exposure and gain,
    so a fixed setting gets its own, measured once: out/hw/cam/ball_colour.json, `load_colours`).

    b_window: Otsu's b threshold inside the window is clamped here - above the table, below the
              ball. Without the floor, something blue in the window (the screwdriver) makes Otsu
              split blue from the rest, the bar falls, and the table joins the ball.
    b_search: the full-frame search's fixed bar, with no prediction to lean on.
    l_min:    drops the darkest shading.
    a_range:  a (redness), below the pink tape.
    radius_scale: true radius over the mask's (whose edge takes in some blur), measured by placing a
              ball resting on the table both ways; hw.ball_eye applies it before depth-from-size.

    The defaults are for auto exposure under the room's light and a warm lamp: ball b >= 161,
    table <= 152, ball a 120-134 under the lamp, 140+ in dim light."""

    b_window: tuple = (154, 166)
    b_search: float = 157
    l_min: float = 60
    a_range: tuple = (110, 168)
    radius_scale: float = 1.0


COLOUR_FILE = Path(__file__).resolve().parents[1] / "out" / "hw" / "cam" / "ball_colour.json"


def load_colours(path: Path = COLOUR_FILE):
    """(Colours, the camera setting they were measured at) from the profile file, or the defaults
    and None if there is none."""
    if not path.exists():
        return Colours(), None
    d = json.loads(path.read_text())
    c = Colours(tuple(d["b_window"]), d["b_search"], d["l_min"], tuple(d["a_range"]), d.get("radius_scale", 1.0))
    return c, d.get("camera")


MIN_R = 7.0  # px: smaller is never the ball
SEARCH_MIN_R, SEARCH_FILL, SEARCH_CIRC = 12.0, 0.62, 0.6  # min radius: the ball is 14-24 px from ~1-1.5 m; arm parts that pass as round are ~9
# A ball's mask is a disc (fill ~0.785; 0.64-0.76 measured, its shaded underside dropped) at most a
# little wider than tall: a box-like (fill > SEARCH_FILL_MAX) or elongated blob is one of the arm's
# printed parts, which pass the circularity test alone (a 2:1 bar scores 0.70).
SEARCH_FILL_MAX, SEARCH_ASPECT = 0.88, 1.6
WINDOW_K, WINDOW_MARGIN = 2.5, 8.0  # half-size = k * r + margin + speed / 100 (px)
MERGED = 1.6  # a blob this many times the ball's width has merged with the table
# The window reports only the ball it was sent for: a blob within NEAR radii of the prediction (plus
# what its speed allows) and at least SIZE_MIN of its radius. Anything else is reported as nothing,
# so the tracker coasts briefly instead of being handed a stray piece of the scene.
NEAR, SIZE_MIN = 2.0, 0.5


def to_full(x, s):
    """A coordinate in an image scaled by s (pixel centres at integers) in full-resolution pixels:
    a scaled pixel spans 1/s full ones, so its centre is half of that past its index."""
    return (x + 0.5) / s - 0.5


def to_scaled(x, s):
    return (x + 0.5) * s - 0.5


def _blobs(mask):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return n, labels, stats


class OrangeFinder:
    def __init__(self, scale: float = 0.5, colours: Colours | None = None):
        self.s = scale
        self.c = colours or Colours()
        self.mode = None  # "window" or "search": what the last call did

    def _mask(self, bgr, b_lo):
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        c = self.c
        return cv2.inRange(lab, (c.l_min, c.a_range[0], b_lo), (255, c.a_range[1], 255)), lab

    def window(self, img, pred, r, speed=0.0):
        """The ball near `pred` (u, v) whose radius was about `r`; (u, v, r) or None."""
        s = self.s
        self.mode = "window"
        H, W = img.shape[:2]
        half = (WINDOW_K * r + WINDOW_MARGIN + speed / 100.0) * s
        pu, pv = to_scaled(pred[0], s), to_scaled(pred[1], s)
        x0, y0 = max(0, int(pu - half)), max(0, int(pv - half))
        x1, y1 = min(W, int(pu + half) + 1), min(H, int(pv + half) + 1)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return None
        roi = img[y0:y1, x0:x1]
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        t, _ = cv2.threshold(np.ascontiguousarray(lab[..., 2]), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        c = self.c
        b_lo = float(np.clip(t, *c.b_window))
        mask = cv2.inRange(lab, (c.l_min, c.a_range[0], b_lo), (255, c.a_range[1], 255))
        n, labels, st = _blobs(mask)
        min_area = 0.5 * math.pi * (MIN_R * s) ** 2
        px, py = pu - x0, pv - y0
        best, best_score = None, 0.0
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a < min_area or w > MERGED * 2 * r * s:
                continue
            cx, cy = x + w / 2, y + h / 2
            d = math.hypot(cx - px, cy - py) / (r * s)
            if d > NEAR + speed / 100.0 / r or w < SIZE_MIN * 2 * r * s:
                continue
            score = a * math.exp(-0.5 * (d / 1.5) ** 2) * min(a / (w * h) / 0.6, 1.0)
            if score > best_score:
                best, best_score = i, score
        if best is None:
            return None
        x, y, w, h, _ = st[best]
        M = cv2.moments((labels[y:y + h, x:x + w] == best).astype(np.uint8), binaryImage=True)
        if M["m00"] <= 0:
            return None
        return to_full(x0 + x + M["m10"] / M["m00"], s), to_full(y0 + y + M["m01"] / M["m00"], s), 0.5 * w / s

    def search(self, img, mask_out=None):
        """The whole frame: the roundest, biggest ball-coloured blob; (u, v, r) or None.
        `mask_out` (bool, the image's size) hides pixels, e.g. where the arm is."""
        s = self.s
        self.mode = "search"
        step = 2
        sub = img[::step, ::step]
        m, _ = self._mask(sub, self.c.b_search)
        if mask_out is not None:
            m[mask_out[::step, ::step]] = 0
        n, _, st = _blobs(m)
        f = s / step
        best = None
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a < 0.5 * math.pi * (MIN_R * f) ** 2:
                continue
            # Re-check at working resolution: the arm's parts are the same orange, but not round.
            X0, Y0 = max(0, x * step - 4), max(0, y * step - 4)
            X1, Y1 = (x + w) * step + 4, (y + h) * step + 4
            mm, _ = self._mask(img[Y0:Y1, X0:X1], self.c.b_search)
            if mask_out is not None:
                mm[mask_out[Y0:Y1, X0:X1]] = 0
            cnts, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not cnts:
                continue
            k = max(cnts, key=cv2.contourArea)
            A, P = cv2.contourArea(k), cv2.arcLength(k, True)
            bx, by, bw, bh = cv2.boundingRect(k)
            fill, circ, r = A / max(bw * bh, 1), 4 * math.pi * A / max(P * P, 1), 0.5 * bw / s
            aspect = max(bw, bh) / max(min(bw, bh), 1)
            if (fill < SEARCH_FILL or fill > SEARCH_FILL_MAX or aspect > SEARCH_ASPECT or circ < SEARCH_CIRC
                    or r < SEARCH_MIN_R):
                continue
            M = cv2.moments(k)
            sc = A * circ
            if M["m00"] > 0 and (best is None or sc > best[0]):
                best = (sc, to_full(X0 + M["m10"] / M["m00"], s), to_full(Y0 + M["m01"] / M["m00"], s), r)
        if best is None:
            return None
        # Place it with the window test, which centres it better than the search's contour.
        return self.window(img, best[1:3], best[3]) or best[1:]


def candidate(z, score: float = 1.8):
    """A finder result as hw.ball_track2d.Track2D takes candidates."""
    return SimpleNamespace(u=z[0], v=z[1], r=z[2], score=score)
