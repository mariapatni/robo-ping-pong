"""Where on the paddle the ball met it: every contact the controller's filter believed in, drawn on the blade.

Seen from above with the robot behind you: up the picture is away from the robot (+x), right is -y. The handle
points back toward the flange. Each contact is the ball's centre at that instant, taken into the face's own frame
(Estimator.face_at, the joints as measured then), so a leaning or moving paddle is accounted for. The newest is
large and labelled; when the controller had planned that hit, its aim is a hollow ring joined to it. Tiny hops
(a ball rolling or lying on the face) are small grey dots.

    board = HitBoard(geo)               # once
    board.update(bot)                   # every tick (cheap: only new contacts)
    board.picture() -> BGR image        # whenever it is shown
    board.summary() -> dict             # for the run record
"""

from __future__ import annotations

import cv2
import numpy as np

BLADE_R = 0.0785  # m (core.BLADE_R)
HOP = 0.35  # m/s off the face below which a contact is a hop, not a hit (core: _lying)
SIZE, MM = 480, 2.0  # picture px, px per mm
KEEP = 400
INK, DIM, BG, BLADE = (233, 242, 246), (150, 160, 166), (50, 40, 34), (70, 64, 168)
NEW, OLD, AIM = (90, 230, 255), (60, 170, 220), (255, 255, 255)


class HitBoard:
    def __init__(self, geo):
        self.R0 = np.asarray(geo.R_home, float)  # face axes at home: the picture's axes come from these
        fl = np.linalg.inv(geo.face)[:3, 3]  # the flange in the face frame: the handle goes that way
        self.handle = fl[:2] / max(np.linalg.norm(fl[:2]), 1e-9)
        self.hits = []  # dicts: t, bounce, spot_mm (face x, y), out_mps, aim_mm or None
        self._seen_t = -1.0
        self._aimed = set()

    # -- collecting ----------------------------------------------------------------------------------------------------

    def update(self, bot):
        e = bot.est
        for t, p, v_in, v_out in e.bounces:
            if t <= self._seen_t + 1e-6:
                continue
            self._seen_t = t
            T = e.face_at(t)
            n = T[:3, 2]
            loc = T[:3, :3].T @ (np.asarray(p) - T[:3, 3])
            self.hits.append({"t": float(t), "bounce": int(bot.n_bounce), "spot_mm": (loc[:2] * 1e3).round(1).tolist(),
                              "out_mps": round(float(np.asarray(v_out) @ n), 2), "aim_mm": None})
        del self.hits[:-KEEP]
        # the controller's plan for each hit: where it expected the ball, relative to where it put the face
        for L in getattr(bot, "log", [])[-6:]:
            key = (L.get("bounce"), L.get("pred_t"))
            if key in self._aimed or "pred_p" not in L:
                continue
            match = [h for h in self.hits if abs(h["t"] - L["pred_t"]) < 0.06 and h["aim_mm"] is None]
            if not match:
                continue
            self._aimed.add(key)
            c, nn = np.asarray(L["paddle_c"]), np.asarray(L["paddle_n"])
            rel = np.asarray(L["pred_p"]) - c
            rel -= (rel @ nn) * nn
            loc = self.R0.T @ rel  # the lean is a few degrees: the home axes are close enough for the aim
            match[-1]["aim_mm"] = (loc[:2] * 1e3).round(1).tolist()

    def real_hits(self):
        return [h for h in self.hits if h["out_mps"] >= HOP]

    def summary(self) -> dict:
        r = self.real_hits()
        if not r:
            return {"contacts": len(self.hits), "hits": 0}
        s = np.array([h["spot_mm"] for h in r])
        d = np.linalg.norm(s, axis=1)
        aims = [(np.array(h["spot_mm"]) - h["aim_mm"]) for h in r if h["aim_mm"] is not None]
        return {"contacts": len(self.hits), "hits": len(r), "mean_mm": s.mean(0).round(1).tolist(),
                "spread_mm": s.std(0).round(1).tolist(), "from_centre_median_mm": round(float(np.median(d)), 1),
                "from_centre_worst_mm": round(float(d.max()), 1),
                "miss_aim_median_mm": round(float(np.median(np.linalg.norm(aims, axis=1))), 1) if aims else None,
                "spots_mm": s.round(1).tolist()}

    # -- drawing -------------------------------------------------------------------------------------------------------

    def _px(self, mm):
        """Face (x, y) mm -> picture px: world axes from the home face, up = +x world, right = -y world."""
        w = self.R0[:2, :2] @ (np.asarray(mm, float) / 1e3)  # face x, y -> world x, y (the face is level at home)
        return int(round(SIZE / 2 - w[1] * 1e3 * MM)), int(round(SIZE / 2 - 20 - w[0] * 1e3 * MM))

    def picture(self, title="") -> np.ndarray:
        img = np.full((SIZE, SIZE, 3), BG, np.uint8)
        c0 = self._px((0, 0))
        R = int(BLADE_R * 1e3 * MM)
        hx = self._px(self.handle * (BLADE_R + 0.04) * 1e3)
        cv2.line(img, c0, hx, (40, 70, 110), 34)  # the handle, toward the robot
        cv2.circle(img, c0, R, BLADE, -1, cv2.LINE_AA)
        cv2.circle(img, c0, R, (120, 110, 220), 2, cv2.LINE_AA)
        for ring in (20, 40, 60):
            cv2.circle(img, c0, int(ring * MM), (95, 88, 190), 1, cv2.LINE_AA)
        cv2.line(img, (c0[0] - 8, c0[1]), (c0[0] + 8, c0[1]), INK, 1)
        cv2.line(img, (c0[0], c0[1] - 8), (c0[0], c0[1] + 8), INK, 1)
        cv2.putText(img, "away from robot", (c0[0] - 62, c0[1] - R - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, DIM, 1, cv2.LINE_AA)
        hits = self.hits[-60:]
        for i, h in enumerate(hits[:-1]):
            p = self._px(h["spot_mm"])
            if h["out_mps"] < HOP:
                cv2.circle(img, p, 3, DIM, -1, cv2.LINE_AA)
            else:
                f = 0.35 + 0.65 * (i + 1) / len(hits)
                cv2.circle(img, p, 7, tuple(int(c * f + b * (1 - f)) for c, b in zip(OLD, BLADE)), -1, cv2.LINE_AA)
        r = self.real_hits()
        if hits:
            h = hits[-1]
            p = self._px(h["spot_mm"])
            if h["aim_mm"] is not None:
                a = self._px(h["aim_mm"])
                cv2.line(img, a, p, AIM, 1, cv2.LINE_AA)
                cv2.circle(img, a, 9, AIM, 2, cv2.LINE_AA)
            cv2.circle(img, p, 11, NEW if h["out_mps"] >= HOP else DIM, -1, cv2.LINE_AA)
            cv2.circle(img, p, 11, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.rectangle(img, (0, 0), (SIZE, 34), (27, 67, 50), -1)
        cv2.putText(img, title or "WHERE THE BALL MET THE PADDLE", (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, INK, 1, cv2.LINE_AA)
        lines = []
        if hits:
            h = hits[-1]
            off = np.hypot(*h["spot_mm"])
            lines.append(f"last: {off:.0f} mm from centre" + ("" if h["out_mps"] >= HOP else " (a hop)"))
        if r:
            s = self.summary()
            lines.append(f"{s['hits']} hits: median {s['from_centre_median_mm']:.0f} mm off, worst {s['from_centre_worst_mm']:.0f}")
            if s["miss_aim_median_mm"] is not None:
                lines.append(f"missed the aim by {s['miss_aim_median_mm']:.0f} mm (median)")
        if not lines:
            lines = ["no contact yet"]
        for i, txt in enumerate(lines):
            cv2.putText(img, txt, (10, SIZE - 14 - 20 * (len(lines) - 1 - i)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, INK, 1, cv2.LINE_AA)
        return img
