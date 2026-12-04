"""The ball followed in the image: a Kalman filter in pixels, and a confidence
for every candidate the detector finds, so one bad frame can't make it jump.

Each frame the filter predicts where the ball is (position and velocity in
pixels, constant velocity) and how sure it is (the covariance, which grows
while the ball goes unseen). Every candidate then gets a weight, the product of

    look      how ball-like the detector found it (its score)
    size      how well its radius matches the ball's recent radius
    place     how likely its position is under the prediction: a Gaussian on
              the predicted spread, mixed with a wider one for a bounce or a
              hit (the velocity jumping within the frame)

and "none of them" gets a fixed weight: what a reference-looking ball
`gate_sigma` standard deviations from the prediction would get (under the same
calm/hit mix). The weights
are normalized into confidences; the most confident one wins. If "none" wins,
the filter coasts on its prediction. A far-off speck can win only by looking
much more like the ball than anything near the prediction - and briefly isn't
enough, as a new track has to be seen `confirm` times running before it
counts. Unseen for `max_coast` seconds, the track is dropped and the whole
frame searched again by look and size alone.

The world-frame tracker for the robot (hw.vision.Tracker: 3D, gravity) needs
the camera's calibration; this one doesn't, which suits a live view.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Track2DConfig:
    accel_sigma: float = 1000.0  # px/s^2: steady motion (a hand push lags <7 px); bounces and hits are hit_sigma's
    hit_sigma: float = 1500.0  # px/s: how far a bounce or hit can change the velocity within a frame
    hit_prior: float = 0.3  # share of the place weight given to "it was just hit"
    pos_sigma_min: float = 2.0  # px: measurement noise floor
    pos_sigma_frac: float = 0.2  # of the radius: bigger (nearer, blurred) balls are placed less precisely
    size_frac: float = 0.35  # radius tolerance, as a share of the tracked radius
    gate_sigma: float = 3.5  # where "none of them" ties with a reference candidate
    look_ref: float = 1.5  # the detector score of a typical ball
    min_r: float = 7.0  # px: smaller blobs are never the ball (specks of the orange arm)
    confirm: int = 3  # frames in a row before a new track counts
    max_coast: float = 0.3  # s unseen before the track is dropped
    r_alpha: float = 0.3  # radius smoothing


@dataclass
class Choice:
    """One candidate's verdict this frame."""

    u: float
    v: float
    r: float
    look: float
    confidence: float  # 0-1, against the others and "none of them"
    sigmas: float | None  # distance from the prediction in standard deviations; None while searching
    chosen: bool = False


@dataclass
class Track2D:
    cfg: Track2DConfig = field(default_factory=Track2DConfig)

    def __post_init__(self):
        self.x: np.ndarray | None = None  # u, v, du, dv
        self.P = np.eye(4)
        self.r = None
        self.t = self.t_seen = -math.inf
        self.hits = 0
        self.none_confidence = 0.0

    # -- state ----------------------------------------------------------------

    @property
    def state(self) -> str:
        if self.x is None:
            return "searching"
        if self.hits < self.cfg.confirm:
            return "starting"
        return "tracking" if self.t_seen == self.t else "coasting"

    def _drop(self):
        self.x, self.r, self.hits = None, None, 0

    def _predict(self, t: float):
        dt = max(t - self.t, 0.0)
        self.t = t
        if self.x is None or dt == 0:
            return dt
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = self.cfg.accel_sigma ** 2
        Q = np.zeros((4, 4))
        for i in (0, 1):
            Q[i, i] = q * dt ** 4 / 4
            Q[i, i + 2] = Q[i + 2, i] = q * dt ** 3 / 2
            Q[i + 2, i + 2] = q * dt ** 2
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        return dt

    def _R(self, r: float) -> np.ndarray:
        s = max(self.cfg.pos_sigma_min, self.cfg.pos_sigma_frac * r)
        return np.eye(2) * s * s

    # -- one frame --------------------------------------------------------------

    def step(self, t: float, candidates) -> list[Choice]:
        """Fold in one frame's candidates (objects with u, v, r, score) taken at
        time t (seconds). Returns every candidate's verdict, the chosen one
        marked; the filtered ball is `position`."""
        c = self.cfg
        cands = [k for k in candidates if k.r >= c.min_r]
        if self.x is not None and t - self.t_seen > c.max_coast:
            self._drop()
        dt = self._predict(t)

        if self.x is None:  # searching: look and size alone
            if not cands:
                self.none_confidence = 1.0
                return []
            w = np.array([max(k.score, 1e-6) for k in cands])
            conf = w / (w.sum() + c.look_ref)
            self.none_confidence = float(c.look_ref / (w.sum() + c.look_ref))
            out = [Choice(k.u, k.v, k.r, k.score, float(p), None) for k, p in zip(cands, conf, strict=True)]
            best = int(np.argmax(w))
            if w[best] >= 0.5 * c.look_ref:
                k = cands[best]
                self.x = np.array([k.u, k.v, 0.0, 0.0])
                vs = 300.0  # px/s: unknown velocity at the start
                self.P = np.diag([*np.diag(self._R(k.r)), vs * vs, vs * vs])
                self.r, self.t_seen, self.hits = k.r, t, 1
                out[best].chosen = True
            return out

        # Tracking: weigh each candidate against the prediction.
        H = np.eye(2, 4)
        dv = c.hit_sigma ** 2 * np.diag([1.0, 1.0])
        hit = np.zeros((4, 4))
        hit[:2, :2], hit[:2, 2:], hit[2:, :2], hit[2:, 2:] = dt * dt * dv, dt * dv, dt * dv, dv
        R = self._R(self.r)
        S = H @ self.P @ H.T + R
        S_hit = H @ (self.P + hit) @ H.T + R

        def density(y, S_):
            return math.exp(-0.5 * float(y @ np.linalg.solve(S_, y))) / (2 * math.pi * math.sqrt(np.linalg.det(S_)))

        weights, models = [], []
        for k in cands:
            y = np.array([k.u, k.v]) - self.x[:2]
            look = max(k.score, 1e-6)
            size = math.exp(-0.5 * ((k.r - self.r) / (c.size_frac * self.r)) ** 2)
            calm, jolt = (1 - c.hit_prior) * density(y, S), c.hit_prior * density(y, S_hit)
            weights.append(look * size * (calm + jolt))
            # Updated as a hit only when it doesn't fit steady motion at all: else jitter would
            # often look slightly more like a hit, and the wide hit update would follow the noise.
            models.append(float(y @ np.linalg.solve(S, y)) > c.gate_sigma ** 2)
        # "None of them": a reference-looking ball gate_sigma out, under the same calm/hit mix.
        edge = math.exp(-0.5 * c.gate_sigma ** 2) / (2 * math.pi)
        none = c.look_ref * edge * ((1 - c.hit_prior) / math.sqrt(np.linalg.det(S))
                                    + c.hit_prior / math.sqrt(np.linalg.det(S_hit)))
        total = sum(weights) + none
        self.none_confidence = none / total
        out = []
        for k, w in zip(cands, weights, strict=True):
            y = np.array([k.u, k.v]) - self.x[:2]
            out.append(Choice(k.u, k.v, k.r, k.score, w / total, math.sqrt(float(y @ np.linalg.solve(S, y)))))
        if not cands or max(weights) <= none:
            return out  # nothing believable: coast on the prediction
        best = int(np.argmax(weights))
        k = cands[best]
        P = self.P + hit if models[best] else self.P
        S_used = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S_used)
        self.x = self.x + K @ (np.array([k.u, k.v]) - self.x[:2])
        self.P = (np.eye(4) - K @ H) @ P
        self.r += c.r_alpha * (k.r - self.r)
        self.t_seen = t
        self.hits += 1
        out[best].chosen = True
        return out

    # -- what it believes ---------------------------------------------------------

    @property
    def position(self):
        """(u, v, r) of the filtered ball, or None while searching."""
        return None if self.x is None else (float(self.x[0]), float(self.x[1]), float(self.r))

    @property
    def velocity(self):
        return None if self.x is None else (float(self.x[2]), float(self.x[3]))

    def ellipse(self, n_sigma: float = 2.0):
        """The position's uncertainty: (half-axis 1, half-axis 2, angle deg), n_sigma wide."""
        if self.x is None:
            return None
        w, V = np.linalg.eigh(self.P[:2, :2])
        w = np.sqrt(np.maximum(w, 0)) * n_sigma
        return float(w[1]), float(w[0]), float(math.degrees(math.atan2(V[1, 1], V[0, 1])))
