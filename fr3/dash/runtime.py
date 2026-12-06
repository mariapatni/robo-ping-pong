"""Load a policy's deploy.py and check it in the sim before anyone may run it."""

from __future__ import annotations

import hashlib
import importlib.util
import re
import sys
import time
from pathlib import Path

import numpy as np

from fr3.balance.ball import Ball, dress
from fr3.balance.beats import Beats

from . import paths
from .robot import Arm, Limiter

ENTRY_RE = re.compile(r"([A-Za-z_]\w*):([A-Za-z_]\w*)")
CHECK_S = 4.0
BALL_CHECK_S, BALL_AT_S = 6.0, 2.5  # with a ball: this much longer, and when it is put on the paddle
TICK = 0.01  # s, how often the limiter moves between beats
MAX_SPEED_CAP = 180.0  # deg/s, the arm's own rated joint speed


def observation(t, q, qd, home, tool, camera=None, ball=None, arm_delay=None) -> dict:
    """What every policy is given. Angles in rad; places in the base frame, in m: `tool` is
    the flange at home, `camera` the calibrated camera (None when the policy does not need it),
    `ball` the ball where the cameras see it (None when they do not, or the policy has no ball),
    `arm_delay` how late the arm is, in s, as measured (None: not measured)."""
    return {"t": float(t), "q": np.array(q), "qd": np.array(qd), "home": np.array(home), "tool": np.array(tool),
            "camera": None if camera is None else np.array(camera), "ball": None if ball is None else np.array(ball),
            "arm_delay": None if arm_delay is None else float(arm_delay)}


class LateArm:
    """Holds commands back, as an arm that is slow to answer does. One entry per control step."""

    def __init__(self, seconds: float, dt: float, q0):
        self.line = [np.array(q0, float)] * max(0, round(seconds / dt))

    def step(self, cmd):
        self.line.append(np.array(cmd, float))
        return self.line.pop(0)


def load(card: dict, base: Path | None = None):
    """The policy object: .act(obs) -> six joint targets in rad; .reset(obs) if it has one."""
    dep = card.get("deploy") or {}
    g = ENTRY_RE.fullmatch(str(dep.get("entry", "")))
    if not g:
        raise ValueError("deploy.entry must look like deploy:make")
    d = paths.inside(base or paths.POLICIES, card["id"])
    f = None if d is None else paths.inside(d, g.group(1) + ".py")
    if f is None or not f.is_file():
        raise ValueError(f"{g.group(1)}.py is missing")
    if dep.get("weights"):
        w = paths.inside(d, str(dep["weights"]))
        if w is None or not w.is_file():
            raise ValueError(f"weights {dep['weights']} are missing")
    name = "fr3_policy_" + re.sub(r"\W", "_", card["id"])
    spec = importlib.util.spec_from_file_location(name, f)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    policy = getattr(mod, g.group(2))()
    if not callable(getattr(policy, "act", None)):
        raise ValueError("make() must return something with .act(obs)")
    return policy


def fingerprint(card: dict, scene: Path, base: Path | None = None) -> str:
    """Changes when the policy or the robot model changes, so an old pass cannot be reused."""
    h = hashlib.sha256()
    d = (base or paths.POLICIES) / card["id"]
    for p in sorted(d.glob("*")):
        if p.suffix in (".py", ".json") or p.name.startswith("weights"):
            h.update(p.name.encode() + p.read_bytes())
    for p in sorted(scene.parent.rglob("*.xml")):
        h.update(f"{p.name}{p.stat().st_mtime_ns}{p.stat().st_size}".encode())
    return h.hexdigest()


def sim_check(card: dict, arm: Arm, base: Path | None = None, seconds: float = CHECK_S, camera=(1.2, 0.0, 0.8)) -> dict:
    """Run the policy for a few seconds in its own copy of the sim, no pictures."""
    t0 = time.time()

    def result(ok, why, **n):
        return {"ok": ok, "why": why, "seconds": round(time.time() - t0, 2), **n}
    dep = card.get("deploy") or {}
    try:
        cap, rate = float(dep.get("max_joint_speed_deg_s", 0)), float(dep.get("rate_hz", 0))
    except (TypeError, ValueError):
        return result(False, "deploy.rate_hz and max_joint_speed_deg_s must be numbers")
    if not 0 < cap <= MAX_SPEED_CAP:
        return result(False, f"max_joint_speed_deg_s must be between 0 and {MAX_SPEED_CAP:g}")
    if not 1 <= rate <= 500:
        return result(False, "rate_hz must be between 1 and 500")
    try:
        policy = load(card, base)
        arm.mount_for(dep)
        d = arm.fresh()
        lim = Limiter(arm, cap, arm.q(d))
        cam = camera if dep.get("needs_calibration") else None
        ball, beats, answer, placed = None, None, None, False
        if dep.get("needs_ball"):  # time to glide home, then the ball goes on
            dress(arm.m)
            ball, seconds, arm.ignore_ball = Ball(arm.m), seconds + BALL_CHECK_S, True
        if dep.get("beat_ms"):
            beats = Beats(float(dep["beat_ms"]) / 1000)
        W = arm.base_T(d)
        see = lambda: W[:3, :3].T @ (ball.at(d) - W[:3, 3]) if placed else None
        if hasattr(policy, "reset"):
            policy.reset(observation(0, arm.q(d), arm.qd(d), arm.home, arm.home_tool, cam))
        dt, fastest, t = 1 / rate, 0.0, 0.0
        if beats:
            dt = min(dt, TICK)
        late = float(dep.get("sim_delay_ms") or 0) / 1000
        slow = LateArm(late, dt, arm.q(d))
        while t < seconds:
            if ball is not None and not placed and t >= BALL_AT_S:
                ball.put(d, (0.015, -0.01))
                placed = True
            obs = lambda: observation(t, arm.q(d), arm.qd(d), arm.home, arm.home_tool, cam, see(), late or None)
            if beats:  # the answer waits for the next beat, as on the arm
                if beats.due(t) and beats.tick(t, answer, True):
                    answer = policy.act(obs())
                want = lim.q if beats.goal is None else beats.goal
            else:
                want = policy.act(obs())
            cmd = lim.step(want, dt)
            if lim.fault:
                return result(False, lim.fault)
            arm.advance(d, dt, slow.step(cmd))
            if not np.isfinite(d.qpos).all():
                return result(False, "the simulation blew up")
            hit = arm.touching(d)
            if hit:
                return result(False, f"the arm touched something at {t:.1f} s")
            if arm.too_low(d):
                return result(False, f"the arm came too close to the table at {t:.1f} s")
            if placed and not ball.is_on(d, 0.005):
                return result(False, f"it dropped the ball at {t:.1f} s")
            fastest = max(fastest, float(np.degrees(np.abs(arm.qd(d))).max()))
            t += dt
    except Exception as e:
        return result(False, f"{type(e).__name__}: {e}")
    finally:
        arm.ignore_ball = False
    return result(True, "ran without touching anything", fastest_deg_s=round(fastest, 1))
