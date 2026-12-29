"""The clamper (fr3/bounce/clamp.py) and the base-locked hit planner (core.Geometry.lock)."""

import math

import numpy as np
import pytest

from fr3.bounce import clamp as C, core
from fr3.bounce.sim import geometry

BAL_HOME = np.radians([0.0, -110.0, -115.0, 45.0, 90.0, 90.0])


@pytest.fixture
def locked_geo():
    g = geometry([0.0, -110.0, -115.0, 45.0, 90.0, 90.0])
    g.lock = 0
    yield g


def test_locked_ik_reaches_shifted_and_tilted_poses_with_the_base_still(locked_geo):
    g = locked_geo
    for dx, dy, dz, wx, wy in [(0.05, 0.0, 0.0, 0, 0), (0.0, 0.06, 0.02, 0.05, 0), (-0.04, -0.05, -0.03, 0, -0.07)]:
        Td = g.target_T(g.c_home + np.array([dx, dy, dz]), np.array([wx, wy]))
        q = g.home.copy()
        for _ in range(20):
            q = g.ik(Td, q, iters=4)
        T = g.face_T(q)
        assert q[0] == pytest.approx(g.home[0])
        assert np.linalg.norm(T[:3, 3] - Td[:3, 3]) < 1e-4  # centre
        assert np.degrees(math.acos(min(1.0, T[:3, 2] @ Td[:3, 2]))) < 0.05  # the face's normal (tilt); spin is free
        assert g._Jinv[0].any() == False  # the lag lead never moves the base


def test_unlocked_ik_is_unchanged():
    g = geometry([0.0, -110.0, -115.0, 45.0, 90.0, 90.0])
    assert g.lock is None
    Td = g.target_T(g.c_home + np.array([0.0, 0.05, 0.0]), np.zeros(2))
    q = g.ik(Td, g.home, iters=10)
    assert abs(q[0] - g.home[0]) > 1e-3  # all six: the base moves, as every policy before Bounce 7


def test_clamp_holds_speed_acceleration_and_the_base_on_a_wild_target_stream():
    cl = C.Clamp(BAL_HOME, floors={})
    rng = np.random.default_rng(0)
    q_prev, v_prev = cl.q.copy(), np.zeros(6)
    for k in range(400):
        tgt = BAL_HOME + np.radians(rng.normal(0, 25, 6)) if k % 20 == 0 else tgt
        q = cl(tgt)
        v = (q - q_prev) / C.TICK
        assert np.degrees(np.abs(v)).max() <= C.VMAX_DEG + 1e-6
        assert np.degrees(np.abs(v - v_prev)).max() / C.TICK <= C.AMAX_DEG + 1e-3
        assert q[0] == pytest.approx(BAL_HOME[0])
        q_prev, v_prev = q, v


def test_clamp_keeps_the_paddle_10_inches_above_the_table():
    cl = C.Clamp(BAL_HOME)
    tries = [BAL_HOME + np.radians([0, a, b, c, 0, 0]) for a in (-25, 0, 25) for b in (-25, 0, 25) for c in (-30, 0, 30)]
    low_target = min(tries, key=lambda q: (cl.fl.heights(q) - cl.floor).min())  # the reach closest to the table
    assert (cl.fl.heights(low_target) < cl.floor).any()
    for _ in range(300):
        q = cl(low_target)
        h = cl.fl.heights(q)
        assert (h >= cl.floor - 1e-4).all()
    assert cl.n["table"] > 0


def test_lowtour_stop_rests_on_the_floor_and_comes_home():
    """A tilted paddle pushed far below 10 in: the clamper stops it at the floor, the base never moves, and the way
    back (up first, untilt high) gets home: retracing the way down left it stuck on the floor (2026-12-13)."""
    import numpy as np

    from fr3.bounce import lowtour as L, sim as SIM
    from fr3.comms.guard import shared
    geo = SIM.geometry(L.HOME_DEG)
    geo.lock = 0
    g = shared().fork()
    g.begin(L.HOME_DEG)
    name, shift, lean = [s for s in L.stops() if s[0] == "middle / lean +x"][0]
    p = L.plan_stop(name, shift, lean, geo, g)
    assert p["ok"], p["why"]
    assert 25.39 <= p["bottom_paddle_cm"] <= 25.6
    assert p["base_range_deg"] == 0.0
    s = np.array(p["stream_deg"])
    assert np.abs(s[-1] - np.array(L.HOME_DEG)).max() < 0.1


def test_guard_sees_capsule_cylinder_pairs_exactly():
    """Upper arm (capsule) - wrist 2 (cylinder): MuJoCo's contact search only reported it at 4.4 mm; the guard now
    measures every pair exactly, so 9 mm is refused (2026-12-13)."""
    from fr3.comms.guard import Guard
    g = Guard()
    assert "upperarm_link and wrist2_link" in g.why([0, -83.3, -141.7, 71.7, 90, 90])
    assert g.why([0, -110, -115, 45, 90, 90]) == ""


def test_clamp_self_rule_stops_a_runaway_fold_at_speed_and_backs_out():
    """A diverged target (joint 2 at +515 deg) at 120 deg/s: the clamper's predicted arm path keeps the upper arm and
    wrist 2 at about 20 mm (guard line 10), the base still, and it can still go home afterwards."""
    import numpy as np

    from fr3.bounce import clamp as C, sim as SIM
    home = np.radians([0, -110, -115, 45, 90, 90])
    geo = SIM.geometry(np.degrees(home))
    cl = C.Clamp(geo.home, vmax_deg=120, amax_deg=1500)
    tgt = np.radians([0, 515.2, -1103.8, 433.6, 90, 90])
    for _ in range(150):
        cl(tgt)
    for _ in range(60):
        cl(cl.q)
    prs = cl.g.pairs(np.degrees(cl.qa))
    assert min(d - cl._allowed(p) for p, d in prs.items()) > -0.002
    assert cl.q[0] == home[0]
    for _ in range(400):
        cl(home)
    assert np.abs(cl.q - home).max() < 1e-3


# -- Bounce 7's training stages (user 2026-12-13: fixed start, then moving starts, then ball noise, then real timing) --

def test_b7_stages_turn_on_what_they_say_in_order():
    from fr3.bounce import train as TR
    s1, s2, s3, s4, s5 = (w for _, w in TR.B7_STAGES)
    assert all(w.clamp and w.room_deg is not None for w in (s1, s2, s3, s4, s5))
    assert s5.drift_v > 0 and s5.level_away and s5.shake_mm > 0 and s4.drift_v == 0 and s4.shake_mm == 0  # 5: drift, shake
    assert s1.start_r == 0 and s1.start_v == 0 and s1.kick_v == 0 and s1.smooth_w == 0  # 1: a fixed start
    assert s2.start_r >= 0.05 and s2.kick_v > 0 and 0 < s2.smooth_w < 1  # 2: put down anywhere, shoved
    assert s3.px[0] >= 0.6 and s3.px[1] >= 1.5 and s3.cal_mm >= 5 and s3.smooth_w == 1  # 3: the ball as unsure as measured
    assert s2.px[1] < 0.5 and s2.arm_delay[1] < 0.03
    assert s4.arm_delay[0] >= 0.045 and s4.arm_tau[1] >= 0.055 and s4.late_tick > 0.1 and s4.joint_bias_deg > 0  # 4: real timing
    assert s3.late_tick == 0 and s3.joint_bias_deg == 0
    assert TR.stages_of({"world": "b7-ladder"}) == TR.B7_STAGES and TR.world_of({"world": "b7-ladder"}) == s5


def test_b7_sim_locks_the_base_clamps_and_runs_late_ticks():
    import numpy as np
    from dataclasses import replace
    from fr3.bounce import core, env as E, train as TR
    env = E.BounceEnv(replace(TR.S4_REAL, seconds=3.0), seed=3)
    env.reset()
    s = env.sim
    assert s.geo.lock == 0 and s.clamp is not None and s.clamp.walls is not None
    assert np.abs(np.degrees(s.joint_bias)).max() <= 0.2 + 1e-9 and np.abs(s.joint_bias).max() > 0
    done, parts = False, []
    while not done:
        _, _, a, b, info = env.step(np.zeros(core.N_ACT))
        done = a or b
        parts += [info["parts"]] if info["parts"] else []
    assert 0.05 < s.n_late / s.ticks < 0.3
    assert abs(s.arm.q[0] - s.geo.home[0]) < 1e-9
    assert all("flaw_motion" in p and "flaw_stay" in p and "flaw_cut" in p for p in parts)


def test_soft_walls_slow_outward_never_inward():
    import math
    import numpy as np
    from fr3.bounce.clamp import Clamp
    from fr3.bounce.sim import room_box
    from fr3.bounce.train import ROOM5, _H
    home = np.radians(_H)
    c = Clamp(home, walls=room_box(ROOM5))
    c.reset(home)
    q = home.copy()
    for _ in range(300):  # j6 asked far past its 25 deg wall: it slows and stops at the wall
        q = c(home + np.radians([0, 0, 0, 0, 0, 60.0]))
    assert abs(math.degrees(q[5] - home[5]) - 25.0) < 0.3
    assert c.n["wall"] > 0
    back = [c(home)[5] for _ in range(3)]  # inward: full acceleration at once, nothing held back
    assert back[0] < q[5] and c.v[5] < -math.radians(1500) * 0.01 * 2.5


def test_b7_drift_pushes_away_from_the_robot():
    import numpy as np
    from fr3.bounce import train as TR
    from fr3.bounce.sim import draw
    rng = np.random.default_rng(1)
    for _ in range(50):
        w = draw(TR.S5_DRIFT, rng)
        assert w["drift"][0] > 0.017 and abs(w["drift"][1]) <= 0.5 * np.linalg.norm(w["drift"]) + 1e-9
        assert w["g"][0] >= -1e-9  # the paddle leans away: gravity pulls the ball out (+x), never in
