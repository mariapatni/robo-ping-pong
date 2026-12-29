"""The bounce task for PPO: one step is one BOUNCE, not one tick.

The network is asked once per flight (and once before each toss). Between its answers the hand-written planner and the
Kalman filter run on their own at 100 Hz, replanning on every camera frame. So a 30 s rally is ~60 decisions, where
balancing at a 50 ms beat is 600.

The reward, per bounce k (from Bounce 3, 2026-12-07)
-----------------------------------------------------
    points_k = [h_k >= 8 cm] * (1 + min(T_k / 0.5 s, 1.2)) * tall_k     a real bounce, more for airtime (T_k = 2 sqrt(2 h_k / g));
                                                                        tall_k fades it out above 55 cm (camera and reach)
    r_k      = points_k * (1 - 0.8 * flaws_k)                           flaws only SHRINK a bounce's points: never below zero
    flaws_k  = weighted mean, each part 0..1:
        0.40  home:    where THIS hit's flight will land, beyond half the way home from where the ball arrived, 4 cm = full
                       (a ball that came in 10 cm out is fully credited for landing within 5 cm: bring it back over two hits)
        0.20  upright: the ball's sideways speed off the paddle beyond what bringing it home needs
        0.15  slide:   the paddle sliding sideways in its own face at contact (the grip kicks the ball off), 0.1 m/s = full
        0.15  predict: predicted vs real landing, 2 cm = full
        0.05  drift:   this landing vs the last one, 4 cm = full
        0.05  effort:  |a|^2 / 5
    dropped:                    -5, and the try ends
    stops bouncing, lies down:  -3 (the controller re-centres and tosses again by itself)

    Why: Bounce 2's reward added penalties to a bounce (up to -5.2 against +2.2 of points). Once bounces went wrong each
    one scored below zero, so ending the try sooner scored better: training made it drop the ball sooner (fewer hits,
    better return). Here every real bounce is worth more than nothing, so keeping the ball up always beats a drop.

    PPO maximises  sum_k gamma^k r_k  with gamma = 0.95 per bounce: about 20 bounces (~10 s) of foresight.
"""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np

from . import core
from .sim import PHYS, Sim, World

GAMMA = 0.95
FLAW = {"home": 0.40, "upright": 0.20, "slide": 0.15, "predict": 0.15, "drift": 0.05, "effort": 0.05}

# Bounce 7 (user 2026-12-13): landing in the middle matters most, then straight up and height; joint motion is costed
# most at the base end, staying near home is rewarded, and asking for more than the clamper allows is a flaw. The
# motion and home parts are scaled by the world's smooth_w (0 in the first stage: learn to keep the ball first).
FLAW7 = {"home": 0.30, "upright": 0.20, "motion": 0.20, "stay": 0.15, "cut": 0.10, "predict": 0.02, "drift": 0.02, "slide": 0.01}
JOINT_W = np.array([0.0, 1.0, 0.6, 0.3, 0.15, 0.05])  # j1 is locked; j2 shakes the table most, j6 barely
MOTION_FULL = 0.01  # rad^2 (weighted) per bounce = a full flaw: the planner alone moves 0.003-0.006 (S1-S3, 2026-12-13)
STAY_FULL = 0.25  # weighted rms joint distance from home, as a fraction of the room box, that is a full flaw
CUT_FULL = 0.05  # rad: mean |asked - sent| over a bounce that is a full flaw
TALL7 = 0.60  # m: (run 1 only) Bounce 7's points faded out from here


BAND7_FLOOR = 0.20  # m: a hop lower than this earns nothing in Bounce 7 (run 5 on)


def band7(h) -> float:
    """Bounce 7's height score: 0 under 20 cm, 0.2 -> 1 from 20 to 40 cm, 1 for 40-60 cm (16-24 in, the user's band),
    down to 0 at 80 cm. (Runs 2-4: 0.3 from 8 cm; the network settled on 14-18 cm hops that kept the ball, run 5 on:
    nothing under 20 cm.)"""
    if h < BAND7_FLOOR:
        return 0.0
    if h < 0.40:
        return 0.2 + 0.8 * (h - BAND7_FLOOR) / (0.40 - BAND7_FLOOR)
    if h <= 0.60:
        return 1.0
    return max(0.0, 1.0 - (h - 0.60) / 0.20)
W = {"drop": 5.0, "lie": 3.0}
MIN_BOUNCE = 0.08  # m: a hop lower than this is dribbling, not bouncing


def bounce_reward(h, d_out, d_in, u, u_need, slide, e, m, a, b7=None) -> dict:
    """The parts of one bounce's reward (each flaw 0..1, and the points), so the logger and dashboard can show them.
    b7: Bounce 7's extra parts {motion, stay, cut (each 0..1), smooth_w}; None is the reward every earlier policy had."""
    T = 2 * math.sqrt(2 * max(h, 0.0) / core.G)
    tall = max(0.0, 1.0 - max(0.0, h - 0.55) / 0.2)
    points = (1.0 + min(T / 0.5, 1.2)) * tall if h >= MIN_BOUNCE else 0.0
    if b7 is not None:
        # paid by AIRTIME (run 2, 2026-12-13): run 1 paid per bounce, so per second low hops paid best (5.9 points/s at
        # 8 cm against 3.7 at 44 cm) and the policy learnt to dribble. Now 40-60 cm pays most per second (3.85/s; 8 cm
        # 1.2/s, 20 cm 2.2/s, 30 cm 3.0/s)
        points = 2.2 * band7(h) * T / 0.571
    f = {"home": min((max(d_out - 0.5 * d_in, 0.0) / 0.04) ** 2, 1.0),  # 4 cm beyond half the way home = full flaw
         "upright": min((max(u - u_need, 0.0) / 0.15) ** 2, 1.0),
         "slide": min((slide / 0.10) ** 2, 1.0),
         "predict": min((e / 0.02) ** 2, 1.0),
         "drift": min((m / 0.04) ** 2, 1.0),
         "effort": min(float(np.dot(a, a)) / 5.0, 1.0)}
    if b7 is not None:
        f.update({k: b7[k] for k in ("motion", "stay", "cut")})
        sw = b7["smooth_w"]
        flaws = sum(FLAW7[k] * f[k] * (sw if k in ("motion", "stay") else 1.0) for k in FLAW7)
        return {"points": points, "r": points * (1.0 - 0.8 * flaws), **{f"flaw_{k}": v for k, v in f.items()}}
    flaws = sum(FLAW[k] * f[k] for k in FLAW)
    return {"points": points, "r": points * (1.0 - 0.8 * flaws), **{f"flaw_{k}": v for k, v in f.items()}}


class BounceEnv(gym.Env):
    def __init__(self, world: World | None = None, seed=None, bouncer=None):
        self.sim = Sim(world or World(), bouncer=bouncer)
        self.rng = np.random.default_rng(seed)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (core.N_OBS,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (core.N_ACT,), np.float32)

    def set_world(self, world: World):
        """The next tries use this world (training builds up from easy to hard)."""
        self.sim.world = world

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
        top = -1.0
        alive, slide, n_ev = False, None, len(s.ball.events)
        b7 = s.world.clamp
        if b7:
            from .sim import room_box
            q_prev, mot, stay, cut, nt = s.arm.q.copy(), 0.0, 0.0, 0.0, 0
            box = np.radians(np.maximum(*room_box(s.world.room_deg))) if s.world.room_deg is not None else np.full(6, 0.5)
        while not s.done:
            s.tick()
            if b7:
                dq = s.arm.q - q_prev
                q_prev = s.arm.q.copy()
                mot += float(JOINT_W @ dq ** 2)
                stay += float(JOINT_W @ ((s.arm.q - s.geo.home) / box) ** 2) / JOINT_W.sum()
                cut += float(np.abs(s.asked - s.sent).max())
                nt += 1
            top = max(top, float(s.ball.p[2]))
            if slide is None and len(s.ball.events) > n_ev and any(e[1] == "bounce" for e in s.ball.events[n_ev:]):
                vp = (s.T[:3, 3] - s.Tp[:3, 3]) / PHYS  # the paddle at contact (last 2 ms step)
                n = s.T[:3, 2]
                slide = float(np.linalg.norm(vp - (vp @ n) * n))
            n_ev = len(s.ball.events)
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
            c0 = s.geo.c_home
            arrive = e[2][:2]
            d_in = float(np.linalg.norm(arrive - c0[:2]))  # where the ball came down for this hit
            # where THIS hit sends it: the true ball carried down to the hit height (spin left out; close enough)
            got = core.to_height(s.ball.p, s.ball.v, b.z_hit + core.BALL_R, s.w["drag"], g=s.w["g"][:2]) if alive else None
            d_out = float(np.linalg.norm(np.asarray(got[1][:2]) - c0[:2])) if got else d_in
            v_out = np.asarray(e[4])
            u = float(np.linalg.norm(v_out[:2]))
            Tf = max(2 * max(v_out[2], 0.5) / core.G, 0.2)
            u_need = d_in / Tf  # the sideways speed that would carry it all the way home in one flight
            m = float(np.linalg.norm(arrive - self.last_land)) if self.last_land is not None else 0.0
            self.last_land = arrive
            new = b.log[n_log:]
            pred = np.array(new[0]["pred_p"][:2]) if new else None
            err = float(np.linalg.norm(arrive - pred)) if pred is not None else 0.0
            h = top - (c0[2] + core.BALL_R)
            extra = None
            if b7:
                nt = max(nt, 1)
                extra = {"motion": min(mot / MOTION_FULL, 1.0), "stay": min(math.sqrt(stay / nt) / STAY_FULL, 1.0) ** 2,
                         "cut": min(cut / nt / CUT_FULL, 1.0), "smooth_w": s.world.smooth_w}
            parts = bounce_reward(h, d_out, d_in, u, u_need, slide or 0.0, err, m, a, extra)
            r = parts["r"]
        if s.done and s.cause != "time":
            r -= W["drop"] * (2.0 if s.cause == "guard" else 1.0)  # asking for a pose the client refuses: worse than a drop
        elif lie and alive:
            r -= W["lie"]
        trunc = s.done and s.cause == "time"
        term = s.done and not trunc
        obs = b.obs(s.t) if not s.done else np.zeros(core.N_OBS, np.float32)
        return obs, float(r), term, trunc, {"cause": s.cause, "hits": b.n_bounce, "t": s.t, "parts": parts}
