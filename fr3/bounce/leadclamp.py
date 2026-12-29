"""The clamper (clamp.py) for a paddle that follows a moving path: same limits, floor and self checks.

`Clamp` plans every step as if the target stood still, so it trails anything that moves. With `lead` on, this one also
follows the path's speed, and hands the client a point slightly ahead, because the client's own limiter trails the same
way. If that point would be under the floor, no lead is given. Lead changes what is ASKED of the clamper, never what it
allows: every step still goes through Clamp.__call__.

The floor is FLOOR_SPARE above the user's 10 in line: in sim (2026-12-15) the arm itself once went 1.3 mm past where its
commands stopped; with the spare it stayed 5 mm clear in 750 tries.
"""

from __future__ import annotations

import numpy as np

from .clamp import Clamp

CLIENT_BRAKE = 0.8  # the client's limiter plans its braking at this share of its acceleration (fr3.comms.client.Limiter)
FLOOR_SPARE = 0.005  # m


class LeadClamp(Clamp):
    def __init__(self, *a, **k):
        self.lead, self.pt = False, None
        super().__init__(*a, **k)
        self.line = self.floor.copy()  # the line nothing may cross; the clamper stops FLOOR_SPARE above it
        self.floor = self.floor + FLOOR_SPARE
        self.track_closest = False

    def reset(self, q):
        super().reset(q)
        self.lead, self.pt, self.track_closest = False, None, False

    def report(self) -> dict:
        r = super().report()
        r.pop("self_spare_mm_predicted", None)  # not tracked here (it costs a check every tick)
        return r

    def __call__(self, target, check_self: bool = True) -> np.ndarray:
        tgt = np.array(target, float)
        if not self.lead:
            self.pt = None
            return super().__call__(tgt, check_self)
        dt = self.dt
        vt = np.zeros(6) if self.pt is None else (tgt - self.pt) / dt  # the path's own speed
        self.pt = tgt.copy()
        d = tgt - (self.q + vt * dt)
        b = 0.5 * self.amax
        want = vt + np.copysign(np.minimum(np.sqrt((b * dt / 2) ** 2 + 2 * b * np.abs(d)) - b * dt / 2, np.abs(d) / dt), d)
        want = np.clip(want, -self.vmax, self.vmax)
        v = np.abs(want)
        # a target far enough along for Clamp to ask for speed `want` (it decides what of that is allowed)
        super().__call__(self.q + np.copysign(np.maximum(v * dt, v * v / (2 * self.amax) + v * dt / 2), want), check_self)
        v = np.abs(self.v)
        ahead = self.q + np.copysign(np.maximum(0.0, v * v / (2 * CLIENT_BRAKE * self.amax) - v * dt / 2), self.v)
        return self.q.copy() if (self._h(ahead) < self.floor).any() else ahead


def make(geo, card_clamp: dict | None = None, room_deg=None) -> LeadClamp:
    from .sim import room_box
    c = card_clamp or {}
    return LeadClamp(geo.home, vmax_deg=c.get("vmax_deg_s", 120.0), amax_deg=c.get("amax_deg_s2", 1500.0),
                     walls=None if room_deg is None else room_box(room_deg))


__all__ = ["LeadClamp", "make", "FLOOR_SPARE"]
