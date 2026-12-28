"""The keep-out guard (fr3/comms/guard.py): nothing the client streams may put the arm into itself or the table.

RULES.md, "Keep-out": these tests must pass before any policy or tool moves the real arm.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from fr3.comms import guard as G
from fr3.comms.client import Client, CommsError, Config, Limiter, Limits

FR3 = Path(__file__).resolve().parents[1]
BALANCE_HOME = (0.0, -110.0, -115.0, 45.0, 90.0, 90.0)
CRASH_POSE = (20.0, -75.0, -149.1, 69.4, 60.0, 65.0)  # where the arm stopped after hitting itself, 2026-12-09


@pytest.fixture(scope="module")
def guard():
    return G.shared()


@pytest.fixture(scope="module")
def touching():
    """An independent check at zero margin: does anything actually touch?"""
    return G.Guard(margin=0.0, near=0.0, floor_m=0.0)


def stream(c: Client, targets, dt):
    """Run the client's tick logic offline: (points sent, stopped the controller)."""
    out = []
    for tgt in targets:
        q = c._guarded_step(None if c.fault else tgt, dt)
        if q is None:
            return out, True
        out.append(list(q))
    return out, False


def client_at(q0, vel=180.0, acc=4000.0, lo=None, hi=None):
    lim = Limits(vel=vel, acc=acc) if lo is None else Limits(lo=tuple(lo), hi=tuple(hi), vel=vel, acc=acc)
    c = Client(dry_run=True, cfg=Config(limits=lim))
    c.lim, c._brake_to, c.fault = Limiter(list(q0), lim), list(q0), ""
    c.guard.begin(q0)
    return c


def test_homes_pass_and_match_the_runners(guard):
    from fr3.bounce.sim import BOUNCE_HOME_DEG
    from fr3.bounce.hybrid import BALANCE_HOME_DEG

    assert tuple(BOUNCE_HOME_DEG) in G.HOMES_DEG and tuple(BALANCE_HOME_DEG) in G.HOMES_DEG
    guard.begin(BALANCE_HOME)
    for h in G.HOMES_DEG:
        assert guard.why(h) == "", h


def test_crash_pose_and_wild_targets_are_refused(guard):
    guard.begin(BALANCE_HOME)
    assert guard.why(CRASH_POSE)
    assert "finite" in guard.why([np.nan, 0, 0, 0, 0, 0])
    assert guard.why([1e5, -3e4, 2e4, 0, 9e3, -4e5])
    rng = np.random.default_rng(0)  # some pose that brings the racket or arm down to the table
    low = next(q for q in (rng.uniform(guard.lo, guard.hi) for _ in range(20000)) if "table top" in guard.why(q))
    assert guard.lowest() < G.FLOOR_M and guard.why(low)


def test_set_target_refuses_an_unsafe_target():
    c = Client(dry_run=True)
    c.start(BALANCE_HOME)
    try:
        c.set_target(BALANCE_HOME)
        with pytest.raises(CommsError, match="guard"):
            c.set_target(CRASH_POSE)
        with pytest.raises(CommsError):
            c.set_target(BALANCE_HOME)  # a refused target ends the run
    finally:
        c.stop()


def test_tonights_crash_commands_are_stopped_clear(touching):
    """2026-12-09 19:53: the runner's targets that drove the arm into itself, streamed at the runner's limits."""
    d = json.loads((FR3 / "tests" / "data" / "crash-20261209.json").read_text())
    home = np.array(BALANCE_HOME)
    c = client_at(home, lo=home - [20, 22, 35, 35, 30, 25], hi=home + [20, 35, 35, 35, 30, 25])
    guard = c.guard
    assert any(guard.why(q) for q in d["cmd_deg"]), "set_target alone would have refused the run"
    dt, k, targets = c.cfg.period, 0, []
    for i in range(int((d["t"][-1] + 1.0) / dt)):
        while k + 1 < len(d["t"]) and d["t"][k + 1] <= i * dt:
            k += 1
        targets.append(d["cmd_deg"][k])
    sent, stopped = stream(c, targets, dt)
    assert c.fault.startswith("guard")
    assert not stopped, "braking stayed on the checked path"
    assert max(abs(v) for v in c.lim.v) < 1e-6, "came to rest"
    assert not [q for q in sent if touching.why(q)]


@pytest.mark.parametrize("vel,acc", [(180.0, 4000.0), (20.0, 200.0), (180.0, 1000.0)])
def test_random_targets_never_touch(vel, acc, touching):
    """Random targets anywhere in the joint limits, jumping every few ticks, at full speed: nothing sent touches,
    and braking never has to fall back to the controller's stop."""
    rng = np.random.default_rng(int(vel + acc))
    for trial in range(6):
        c = client_at(BALANCE_HOME, vel=vel, acc=acc)
        lo, hi = np.array(c.cfg.limits.lo), np.array(c.cfg.limits.hi)
        targets = []
        while len(targets) < 400:
            kind = rng.integers(3)
            tgt = (rng.uniform(lo, hi) if kind == 0 else
                   np.array(BALANCE_HOME) + rng.normal(0, 25, 6) if kind == 1 else
                   np.array(CRASH_POSE) + rng.normal(0, 3, 6))
            targets += [tgt] * int(rng.integers(1, 40))
        sent, stopped = stream(c, targets, c.cfg.period)
        assert not stopped
        bad = [q for q in sent if touching.why(q)]
        assert not bad, (trial, bad[0], touching.why(bad[0]))


def test_a_run_left_inside_may_only_get_out():
    box = dict(lo=np.minimum(CRASH_POSE, BALANCE_HOME) - 5, hi=np.maximum(CRASH_POSE, BALANCE_HOME) + 5)  # balance/real.move_home
    c = client_at(CRASH_POSE, vel=10.0, acc=100.0, **box)
    sent, stopped = stream(c, [BALANCE_HOME] * 3000, c.cfg.period)
    assert not stopped and not c.fault, c.fault
    assert np.abs(np.array(sent[-1]) - BALANCE_HOME).max() < 0.1
    c = client_at(CRASH_POSE, vel=10.0, acc=100.0, **box)
    further = np.array(CRASH_POSE) + 0.1 * (np.array(CRASH_POSE) - BALANCE_HOME)  # on along the way it crashed: deeper
    stream(c, [further] * 300, c.cfg.period)
    assert c.fault.startswith("guard")


def test_nothing_moves_the_real_arm_without_the_client():
    """Every command that moves the arm goes through comms/client.py (and so the guard). Tools that only ever talk
    to a mock on this computer, and the mock itself, are the exceptions."""
    motion = re.compile(r"\.(MoveJ|MoveL|MoveC|MoveCart|ServoJ|ServoCart|ServoJT|StartJOG|SplinePTP|NewSplinePoint)\(|"
                        r"CMD_SERVOJ\b|wire\.servoj\(")
    allowed = {"comms/client.py", "comms/wire.py", "comms/fake_controller.py",
               "comms/latency_test.py",  # loopback against the mock (refuses other hosts: next test)
               "compute/latency.py",  # loopback XML-RPC echo server
               "bench/backend.py",  # RealBackend is a docstring; every method raises
               "comms/jog_tap.py"}  # checks each tap with the guard first
    found = set()
    for p in FR3.rglob("*.py"):
        rel = p.relative_to(FR3).as_posix()
        if rel.startswith(("tests/", "policies/")):
            continue
        if motion.search(p.read_text(errors="ignore")):
            found.add(rel)
    assert found <= allowed, sorted(found - allowed)
    assert "guard" in (FR3 / "comms" / "jog_tap.py").read_text()


def test_mock_only_tools_never_reach_the_arm():
    src = (FR3 / "comms" / "latency_test.py").read_text()
    assert "192.168" not in src
    from fr3.bench.backend import RealBackend
    with pytest.raises(NotImplementedError):
        RealBackend().send_joint([0] * 6)
