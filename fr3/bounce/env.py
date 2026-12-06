"""The bounce task for PPO: one step is one BOUNCE, not one tick.

The network is asked once per flight (and once before each toss). Between its answers the hand-written planner and the
Kalman filter run on their own at 100 Hz, replanning on every camera frame. So a 30 s rally is ~60 decisions, where
balancing at a 50 ms beat is 600.

The cost, per bounce k (the reward is its negative, plus a point for staying alive)
-------------------------------------------------------------------------------------
    r_k =  1 if h_k >= 8 cm else 0                the ball came back up off the paddle, high enough to be a real bounce
         + 1.0 * min(T_k / 0.5 s, 1.2)             airtime T_k = 2 sqrt(2 h_k / g): higher is more time to see and plan
         - 0.5 * max(0, h_k - 0.55 m) / 0.1 m      but not so high it leaves the camera or the arm's reach
         - 0.5 * min((d_k / 4 cm)^2, 4)            d_k: how far from the paddle's centre it landed
         - 0.3 * min((m_k / 4 cm)^2, 4)            m_k: how far this landing is from the last one ("bounce in place")
         - 0.2 * min((e_k / 2 cm)^2, 4)            e_k: predicted landing vs real landing ("land where we said")
         - 0.1 * L_k / 15 cm                       L_k: how far the paddle travelled for this hit
         - 0.02 * |a_k|^2                          small corrections preferred
    if the ball is dropped:              -5, and the try ends
    if it stops bouncing and lies down:  -3 (the controller re-centres and tosses again by itself)

    History: Bounce 1 trained with alive = 1 for any bounce, airtime 0.8 and lying -1. It learned to dribble: 1.4 cm hops,
    let the ball lie, re-centre, toss again (7 tosses per 30 s), because re-tossing (-1) was cheaper than risking a drop (-5).
    From Bounce 3 on, a hop under 8 cm earns nothing and lying costs -3.

    PPO maximises  sum_k gamma^k r_k  with gamma = 0.95 per bounce: about 20 bounces (~10 s) of foresight.
    (Balance: gamma = exp(-beat / 2.5 s), ~2.5 s of foresight, 50 decisions at a 50 ms beat.)
"""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np

from . import core
from .sim import Sim, World

GAMMA = 0.95
W = {"alive": 1.0, "air": 1.0, "high": 0.5, "centre": 0.5, "drift": 0.3, "predict": 0.2, "travel": 0.1, "effort": 0.02, "drop": 5.0, "lie": 3.0}
MIN_BOUNCE = 0.08  # m: a hop lower than this is dribbling, not bouncing


def bounce_cost(h, d, m, e, L, a) -> dict:
    """The parts of one bounce's reward, so the logger and the dashboard can show each one."""
    T = 2 * math.sqrt(2 * max(h, 0.0) / core.G)
    return {"alive": W["alive"] if h >= MIN_BOUNCE else 0.0, "air": W["air"] * min(T / 0.5, 1.2), "high": -W["high"] * max(0.0, h - 0.55) / 0.1,
            "centre": -W["centre"] * min((d / 0.04) ** 2, 4.0), "drift": -W["drift"] * min((m / 0.04) ** 2, 4.0),
            "predict": -W["predict"] * min((e / 0.02) ** 2, 4.0), "travel": -W["travel"] * L / 0.15,
            "effort": -W["effort"] * float(np.dot(a, a))}


class BounceEnv(gym.Env):
    def __init__(self, world: World | None = None, seed=None, bouncer=None):
        self.sim = Sim(world or World(), bouncer=bouncer)
        self.rng = np.random.default_rng(seed)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (core.N_OBS,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (core.N_ACT,), np.float32)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        for _ in range(20):  # a try that ends before the first toss (rolled off while centring) teaches nothing
            self.sim.reset(seed=int(self.rng.integers(1 << 31)))
            if self.sim.run_until_decision():
                break
        s = self.sim
        self.n_ev, self.last_land, self.parts, self.t_dec = len(s.ball.events), None, {}, s.t
        self.path_p, self.path = s.T[:3, 3].copy(), 0.0
        return s.bot.obs(s.t), {}

    def step(self, action):
        s, b = self.sim, self.sim.bot
        a = np.clip(np.asarray(action, float), -1, 1)
        b.decide(a)
        n_log = len(b.log)
        top, path, p_prev = -1.0, 0.0, s.T[:3, 3].copy()
        alive = False
        while not s.done:
            s.tick()
            top = max(top, float(s.ball.p[2]))
            c = s.T[:3, 3]
            path += float(np.linalg.norm(c - p_prev))
            p_prev = c.copy()
            if b.wants_decision:
                alive = True
                break
        ev = s.ball.events[self.n_ev:]
        self.n_ev = len(s.ball.events)
        hits = [e for e in ev if e[1] in ("bounce", "leave")]
        lie = any(e[1] == "lie" for e in ev) or b.phase == core.CENTER
        r, parts = 0.0, {}
        if hits:
            e = hits[-1]
            land = e[2][:2]
            d = float(np.linalg.norm(land - e[5][:2]))
            m = float(np.linalg.norm(land - self.last_land)) if self.last_land is not None else 0.0
            self.last_land = land
            new = b.log[n_log:]  # the hit closed during this step, with what was predicted for it
            pred = np.array(new[0]["pred_p"][:2]) if new else None
            err = float(np.linalg.norm(land - pred)) if pred is not None else 0.0
            h = top - (s.geo.c_home[2] + core.BALL_R)
            parts = bounce_cost(h, d, m, err, path, a)
            r = sum(parts.values())
        if s.done and s.cause != "time":
            r -= W["drop"]
        elif lie and alive:
            r -= W["lie"]
        trunc = s.done and s.cause == "time"
        term = s.done and not trunc
        obs = b.obs(s.t) if not s.done else np.zeros(core.N_OBS, np.float32)
        return obs, float(r), term, trunc, {"cause": s.cause, "hits": b.n_bounce, "t": s.t, "parts": parts}
