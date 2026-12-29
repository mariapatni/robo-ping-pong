"""Bounce on top of the balancer that works: Balance 3 (50 ms) centres the ball, the bounce planner tosses and rallies.

Why (2026-12-09): the bounce controller's own centring (a hand-tuned PID through the bounce reference) circles the
real ball at +-40 mm and never tosses, while fr3-balance3-50ms holds a real ball within 10 mm (median) for minutes.
So CENTER is handed to the balancer, run exactly as fr3.balance.real runs it on the real arm:

  - one answer every 50 ms, used from the NEXT beat on (fr3.balance.beats)
  - the ball as Camera A sees it, met with the paddle plane (no filter: the balancer keeps its own history)
  - only joints 4 and 6 move, through the same limiter as the real balancer's streamer: 20 deg/s, 200 deg/s^2
  - at the balance home [0, -110, -115, 45, 90, 90] deg: the planner also hits better there (sim, 45 tosses each:
    28.2 hits vs 15.3 at the bounce home)

When the ball is centred and still for CENTER_HOLD, the bounce reference picks up from the pose the balancer left and
the planner tosses (LAUNCH) and rallies as before. A ball that lies on the paddle again goes back to the balancer.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import core

# -- frozen from here --
BALANCER = "fr3-balance3-50ms"
BALANCE_HOME_DEG = (0.0, -110.0, -115.0, 45.0, 90.0, 90.0)
BEAT = 0.05
VEL, ACC = math.radians(20.0), math.radians(200.0)  # fr3.balance.real's streamer limits
MOVES = (3, 5)
SEEN_S = 0.20  # s: a picture is ~55 ms old when a beat runs; older than this and the balancer is told "no ball"


def load_balancer(pid=BALANCER):
    import importlib.util
    from fr3.dash import paths
    d = paths.POLICIES / pid
    spec = importlib.util.spec_from_file_location(f"balancer_{pid.replace('-', '_')}", d / "deploy.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.make()


class Limiter:
    """The client's per-joint speed and acceleration limiter, ticked every TICK (as fr3.comms streams)."""

    def __init__(self, q, vel=VEL, acc=ACC):
        self.q, self.v, self.vel, self.acc = np.array(q, float), np.zeros(6), vel, acc

    def step(self, goal, dt=core.TICK):
        d = np.asarray(goal, float) - self.q
        b = 0.8 * self.acc
        s = np.sqrt((b * dt / 2) ** 2 + 2 * b * np.abs(d)) - b * dt / 2
        want = np.copysign(np.minimum(np.minimum(s, self.vel), np.abs(d) / dt), d)
        self.v += np.clip(want - self.v, -self.acc * dt, self.acc * dt)
        self.q = self.q + self.v * dt
        return self.q.copy()


class Hybrid(core.Bouncer):
    """core.Bouncer whose CENTER phase is the real balancer. Same calls: frame(), tick(), obs(), decide()."""

    def __init__(self, geo, cams, brain=None, balancer=None, **kw):
        self.bal = balancer or load_balancer()
        super().__init__(geo, cams, brain, **kw)

    def reset(self, q=None, t=0.0):
        super().reset(q, t)
        self.bal_on = False
        self.q_cmd = None

    def _bal_start(self, t, q):
        """Hand the paddle to the balancer, from where it is now (no glide: it is at or near home)."""
        home = self.geo.home
        self.bal.reset({"t": t - 10.0, "q": home, "home": home})  # its glide home already done
        self.bal_on, self.next_beat, self.answer, self.goal = True, t, None, np.asarray(q, float).copy()
        self.lim = Limiter(self.q_cmd if self.q_cmd is not None else q)

    def _bal_tick(self, t, q):
        e = self.est
        if t >= self.next_beat - 1e-9:
            self.next_beat += BEAT
            if self.next_beat < t:
                self.next_beat = t + BEAT
            if self.answer is not None:  # the answer from the last beat takes effect now
                self.goal = self.answer
            seen = e.mode == "rest" and e.last_seen is not None and t - e.last_seen < SEEN_S
            ball = e.x[:3].copy() if seen else None  # Camera A's newest look, met with the paddle plane
            self.answer = np.asarray(self.bal.act({"t": t, "q": np.asarray(q, float), "ball": ball,
                                                   "home": self.geo.home}), float)
        goal = np.array(self.geo.home, float)
        goal[list(MOVES)] = self.goal[list(MOVES)]
        self.q_cmd = self.lim.step(goal)
        return self.q_cmd

    def tick(self, t, q) -> np.ndarray:
        if self.phase == core.CENTER:
            self.ref.err = self.est.face_err
            self.t = t
            self.joints(t, q)
            if not self.bal_on:
                self._bal_start(t, q)
            out = self._bal_tick(t, q)
            self._center(t)  # only its "centred and still" judgement; the lean it returns is not used
            if self.phase != core.CENTER:  # tossing: the bounce reference takes over from the pose asked last
                self.bal_on = False
                self.ref.reset(self.q_cmd)
            return out
        out = super().tick(t, q)
        self.q_cmd = np.asarray(out, float)
        return out


def tail() -> str:
    """This file as the end of a policy's frozen deploy.py (after core.py): there Bouncer IS the Hybrid."""
    src = Path(__file__).read_text()
    body = src.split("# -- frozen from here --", 1)[1].split("\ndef tail()", 1)[0]
    return ("\n\n# ===== fr3/bounce/hybrid.py: the balancer centres (Bounce 5 on) =====\n"
            "import types as _types\n"
            "core = _types.SimpleNamespace(**{k: v for k, v in globals().items() if not k.startswith('__')})\n"
            + body + "\nBouncer = Hybrid\n")
