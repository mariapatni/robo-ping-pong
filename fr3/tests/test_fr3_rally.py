"""The rally player (fr3/rally): its arm maths, its ball maths, and that it stays inside the safety chain."""
import numpy as np
import pytest

from fr3.rally import core as C
from fr3.rally import sim as R


@pytest.fixture(scope="module")
def rig():
    return R.setup()


def test_arm_maths_matches_the_bounce_geometry_and_inverts(rig):
    from fr3.bounce.sim import geometry
    g, b = rig[0], geometry(C.HOME_DEG)
    q = g.home + np.random.default_rng(0).normal(0, 0.15, (8, 6))
    p, n = g.fk(q)
    for i in range(8):
        T = b.face_T(q[i])
        assert np.allclose(p[i], T[:3, 3]) and np.allclose(n[i], T[:3, 2])
    p = np.array([[0.50, -0.20, 0.42], [0.60, 0.05, 0.45]])
    n = np.array([[0.0, -0.35, 0.0], [0.1, -0.3, 0.0]])
    n[:, 2] = np.sqrt(1 - (n ** 2).sum(1))
    p1, n1 = g.fk(g.ik(p, n, np.tile(g.home, (2, 1)), iters=40))
    assert np.abs(p1 - p).max() < 1e-3 and np.abs(n1 - n).max() < 3e-3


def test_a_throw_lands_where_it_was_aimed():
    p, to = np.array([[0.45, -0.95, 0.35]]), np.array([[0.55, -0.10, 0.45]])
    _, land, _ = C.down_to(p, C.throw(p, to, np.array([0.4])), to[:, 2])
    assert np.abs(land - to).max() < 0.005


def test_a_solved_hit_sends_the_ball_as_asked():
    vin, want = np.array([[0.1, 1.2, -2.6]]), np.array([[-0.1, -1.3, 2.5]])
    n, s = C.solve_hit(vin, want, np.array([0.75]), np.array([0.4]))
    out, _ = C.impact(vin, np.zeros((1, 3)), n, s[:, None] * n, np.array([0.75]), np.array([0.4]))
    assert np.abs(out - want).max() < 0.02


def test_the_player_keeps_speed_acceleration_and_joint_5_limits(rig):
    s = R.Sim(*rig, 16, 3, practice=True)
    q, v = s.bot.q.copy(), np.zeros((16, 6))
    for _ in range(500):
        s.tick()
        v1 = (s.bot.q - q) / C.TICK
        assert np.degrees(np.abs(v1).max()) <= 120.0 and np.degrees(np.abs(v1 - v).max() / C.TICK) <= 1500.5
        # 10 ms steps overshoot the 85 deg line by under 0.1 deg; the guard refuses only from about 80 deg
        assert s.bot.q[:, 4].min() > C.J5_MIN - np.radians(0.25)
        q, v = s.bot.q.copy(), v1


def test_the_safety_chain_never_refuses_it():
    from fr3.rally.exam import one
    for seed in range(4):
        r = one((C.START, seed, {}, 12.0))
        assert r["guard"] == "" and r["low"] > 0 and r["v"] <= 120.01 and r["y"] > C.LINE_Y + C.BLADE_R


def test_rally1_keeps_its_30_degree_lean_and_rally2_may_lean_further(rig):
    """Rally 1's 22 settings carry no lean knob: it keeps the old cap (sine 0.5). The cap never passes sine 0.75."""
    old = C.Player(rig[0], rig[1], 2, C.START[:22])
    assert old.lean == 0.5
    assert C.Player(rig[0], rig[1], 2, np.r_[C.START[:22], 0.7]).lean == 0.7
    assert C.Player(rig[0], rig[1], 2, np.r_[C.START[:22], 0.95]).lean == 0.75
