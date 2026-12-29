"""Balance: hold a ball still on the paddle - no bouncing at all.

A stepping stone the user asked for (2026-10-22), simpler than keep-up: the
ball starts resting on the face with a small nudge, and every second it
stays on scores, more the nearer the centre. It ends when the ball rolls
off the blade or falls. Same arm, paddle, observation and action as
`sim.keepup.KeepUpEnv` - and the same randomised world, servo delays, torque
and camera - so what it learns runs through the same real-arm code.
"""

from __future__ import annotations

import numpy as np

from .keepup import KeepUpConfig, KeepUpEnv
from .paddle import face_pose

BLADE_R = 0.075  # m: the printed 150 mm paddle


class BalanceEnv(KeepUpEnv):
    centre_sigma = 0.03  # m: how sharply being near the centre pays
    fall_penalty = 2.0
    start_offset = 0.02  # m: the ball starts up to this far off the centre
    start_speed = 0.03  # m/s, one-sigma: and rolling this fast

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        w, rng = self.world, self.np_random
        face, normal = face_pose(w.model, w.data)
        off = rng.uniform(-self.start_offset, self.start_offset, 2)
        pos = face + normal * (self.r + 0.0005) + np.r_[off, 0.0]
        w.set_ball(pos, (*rng.normal(0.0, self.start_speed, 2), 0.0))
        self.anchor = None
        self._seen_ball = (w.ball_pos(), w.ball_vel())
        return self._obs(), info

    def step(self, action):
        c, w = self.cfg, self.world
        a = np.clip(np.asarray(action, float), -1.0, 1.0)
        want = w.clip(self.target + a * c.max_joint_speed * self.dt)
        self.target = self.guard.clamp(want, w.qpos)
        if self._delay_steps.any():
            self._pending.append((self._substep, self.target.copy()))
        else:
            w.command(self.target)
        if c.rand and c.rand.push_rate_hz > 0 and self.np_random.random() < c.rand.push_rate_hz * self.dt:
            v = w.ball_vel()
            v[:2] += self.np_random.normal(0.0, c.rand.push_speed, 2)
            w.set_ball(w.ball_pos(), v)
        for _ in range(self.substeps):
            if self._pending:
                self._apply_delayed()
            self._substep += 1
            w.step(1)

        face, normal = face_pose(w.model, w.data)
        rel = w.ball_pos() - face
        up = float(rel @ normal) - self.r
        side = float(np.linalg.norm(rel - (rel @ normal) * normal))
        reward = self.dt * (1.0 + np.exp(-(side / self.centre_sigma) ** 2))
        reward -= c.action_rate * float(np.sum((a - self.prev_action) ** 2))
        reward -= c.joint_velocity * float(np.sum(w.qvel ** 2))
        self.prev_action = a
        self.t += 1
        term = False
        if side > BLADE_R or up < -0.02 or w.ball_pos()[2] < self.r + 0.02:
            self.cause, term = "fell", True
            reward -= self.fall_penalty
        trunc = not term and self.t >= self.max_steps
        if trunc:
            self.cause = "timeout"
        info = {"bounces": 0, "cause": self.cause, "seconds": self.t * self.dt, "off_centre": side}
        return self._obs(), float(reward), term, trunc, info


def balance_config(**overrides) -> KeepUpConfig:
    """The wild world without the string, 30 s tries."""
    return KeepUpConfig.wild(**{"string_length": None, "episode_s": 30.0, **overrides})


class BalanceStringEnv(BalanceEnv):
    """Balance as the real rig will run it, and as it should be scored.

    balance1/2 learned to hop the ball in little jerky bats: their reward
    counted any moment over the blade, touching or not, and the sim and the
    real arm both dropped it in ~1.3 s (2026-10-22). Here:

    - only contact pays: the ball's bottom within 5 mm of the face;
    - a hop over 3 cm, or the face tilted past 30 deg, ends the try;
    - jerky commands and fast joints cost 10x what keep-up charges;
    - the ball is on its string: the paddle has just lifted it 2-6 cm off
      the point it hangs at (string slack), which is up to 10 cm away
      sideways. Dropped, the string catches it."""

    start_offset = 0.015
    start_speed = 0.02
    smooth = 10.0  # x the keep-up penalties on action change and joint speed

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        rng, w = self.np_random, self.world
        p = w.ball_pos()
        lift = rng.uniform(0.02, 0.06)
        side = rng.uniform(-0.10, 0.10, 2)
        hang = p + np.r_[side, 0.0]
        hang[2] = p[2] - lift  # where it would hang: below and beside the ball on the face
        self.string = rng.uniform(0.3, 0.8)
        self.anchor = hang + [0.0, 0.0, self.string]
        # The ball sits inside the string's reach (slack), so the anchor's
        # distance to it must not exceed the length.
        d = np.linalg.norm(p - self.anchor)
        if d > self.string:
            self.anchor = p + (self.anchor - p) * (self.string * 0.999 / d)
        return self._obs(), info

    def step(self, action):
        c, w = self.cfg, self.world
        a = np.clip(np.asarray(action, float), -1.0, 1.0)
        want = w.clip(self.target + a * c.max_joint_speed * self.dt)
        self.target = self.guard.clamp(want, w.qpos)
        if self._delay_steps.any():
            self._pending.append((self._substep, self.target.copy()))
        else:
            w.command(self.target)
        if c.rand and c.rand.push_rate_hz > 0 and self.np_random.random() < c.rand.push_rate_hz * self.dt:
            v = w.ball_vel()
            v[:2] += self.np_random.normal(0.0, c.rand.push_speed, 2)
            w.set_ball(w.ball_pos(), v)
        for _ in range(self.substeps):
            if self._pending:
                self._apply_delayed()
            self._substep += 1
            w.step(1)
            self._tether()

        face, normal = face_pose(w.model, w.data)
        rel = w.ball_pos() - face
        up = float(rel @ normal) - self.r
        side = float(np.linalg.norm(rel - (rel @ normal) * normal))
        tilt = float(np.degrees(np.arccos(np.clip(normal[2], -1.0, 1.0))))
        touching = up < 0.005
        reward = self.dt * (1.0 + np.exp(-(side / self.centre_sigma) ** 2)) if touching else 0.0
        reward -= self.smooth * c.action_rate * float(np.sum((a - self.prev_action) ** 2))
        reward -= self.smooth * c.joint_velocity * float(np.sum(w.qvel ** 2))
        self.prev_action = a
        self.t += 1
        term = False
        if side > BLADE_R or up < -0.02 or w.ball_pos()[2] < self.r + 0.02:
            self.cause, term = "fell", True
        elif up > 0.03:
            self.cause, term = "hopped", True
        elif tilt > 30.0:
            self.cause, term = "tilted", True
        if term:
            reward -= self.fall_penalty
        trunc = not term and self.t >= self.max_steps
        if trunc:
            self.cause = "timeout"
        info = {"bounces": 0, "cause": self.cause, "seconds": self.t * self.dt, "off_centre": side}
        return self._obs(), float(reward), term, trunc, info


class BalanceHardEnv(BalanceEnv):
    """Balance with the ball knocked about: it starts up to 4 cm off the
    centre and rolling, and in play is kicked sideways ~1 time a second at
    ~12 cm/s - a policy that has to win the ball back, not just hold still."""
    start_offset = 0.04
    start_speed = 0.06


def balance_hard_config(**overrides) -> KeepUpConfig:
    from dataclasses import replace
    cfg = balance_config(**overrides)
    return replace(cfg, rand=replace(cfg.rand, push_rate_hz=1.0, push_speed=0.12))
