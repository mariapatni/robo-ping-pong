"""The bounce policy: ball physics, the hit maths, the Kalman filter, the planner, the env, the card, the recorder."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np
import pytest

from fr3.bounce import core
from fr3.bounce.sim import CALM, Sim, World, geometry


@pytest.fixture(scope="module")
def geo():
    return geometry()


def test_impact_still_face_gives_back_e():
    v_out, w = core.impact(np.array([0, 0, -2.0]), np.zeros(3), np.array([0, 0, 1.0]), np.zeros(3), 0.8, 0.4)
    assert v_out == pytest.approx([0, 0, 1.6])
    assert np.allclose(w, 0)


def test_impact_moving_face_adds_one_plus_e_times_its_speed():
    v_out, _ = core.impact(np.array([0, 0, -2.0]), np.zeros(3), np.array([0, 0, 1.0]), np.array([0, 0, 0.3]), 0.8, 0.4)
    assert v_out[2] == pytest.approx(0.8 * 2.0 + 1.8 * 0.3)


def test_grip_slows_a_sliding_ball_and_spins_it():
    v_out, w = core.impact(np.array([1.0, 0, -2.0]), np.zeros(3), np.array([0, 0, 1.0]), np.zeros(3), 0.8, 0.6)
    assert 0 < v_out[0] < 1.0  # grip took some sideways speed
    assert v_out[0] == pytest.approx(0.6)  # it sticks: a hollow ball keeps 1 - 1/2.5 of its slip
    assert abs(w[1]) > 0


def test_solve_hit_sends_the_ball_where_asked():
    v_in = np.array([0.1, -0.05, -2.2])
    want = np.array([-0.2, 0.1, 2.4])
    n, s = core.solve_hit(v_in, np.zeros(3), want, 0.84, 0.4)
    out, _ = core.impact(v_in, np.zeros(3), n, s * n, 0.84, 0.4)
    assert np.linalg.norm(out - want) < 0.03
    assert math.degrees(math.acos(n[2])) <= math.degrees(core.TILT_MAX) + 1e-6


def test_ik_round_trip(geo):
    T = geo.target_T(geo.c_home + [0.0, 0.0, 0.05], [0.05, -0.08])
    q = geo.ik(T, geo.home, iters=8)
    assert np.abs(geo.face_T(q) - T).max() < 1e-4


def test_bounce_home_face_is_level_and_out_front(geo):
    assert geo.R_home[:, 2] == pytest.approx([0, 0, 1], abs=1e-6)
    assert 0.6 < geo.c_home[0] < 0.75 and 0.2 < geo.c_home[2] < 0.35


def test_stroke_reaches_its_speed_with_no_acceleration_left():
    d, T = core.stroke(0.8)
    x0, v0, x1, v1 = 0.0, 0.0, d, 0.8
    a_end = (-6 * (x1 - x0) + (2 * v0 + 4 * v1) * T) / T ** 2
    assert abs(a_end) < 1e-9
    assert 2 * 0.8 / T == pytest.approx(core.A_MAX)


def test_filter_finds_a_falling_ball_with_a_perfect_camera(geo):
    from fr3.bounce.sim import calibration_camera
    cam = calibration_camera()
    est = core.Estimator(geo, [cam])
    est.joints(0.0, geo.home)
    p0, v0 = geo.c_home + [0.01, -0.01, 0.30], np.array([0.05, 0.0, 0.5])
    est.launched(0.0, p0 + [0.01, 0.01, -0.01], v0 + [0.1, -0.1, 0.1])
    p, v = tuple(p0), tuple(v0)
    for k in range(1, 21):  # 0.24 s: still above the paddle
        p, v = core.fly(p, v, 0.012)
        est.joints(k * 0.012, geo.home)
        est.frame(k * 0.012, 0, cam.project(np.array(p)))
    x = est.now(20 * 0.012)
    assert np.linalg.norm(x[:3] - p) < 0.005
    assert np.linalg.norm(x[3:] - v) < 0.1


def test_planner_tosses_and_hits_in_a_calm_world():
    hits = []
    for seed in range(4):
        s = Sim(replace(CALM, seconds=15)).reset(seed=seed)
        while s.run_until_decision():
            s.bot.decide(np.zeros(core.N_ACT))
        assert any(L["kind"] == "launch" for L in s.bot.log), "it never tossed"
        hits.append(s.bot.n_bounce)
    assert max(hits) >= 3


def test_obs_and_actions_have_their_sizes():
    from fr3.bounce.env import BounceEnv
    env = BounceEnv(replace(CALM, seconds=6), seed=1)
    o, _ = env.reset()
    assert o.shape == (core.N_OBS,) and np.isfinite(o).all()
    o, r, te, tr, info = env.step(np.zeros(core.N_ACT))
    assert o.shape == (core.N_OBS,) and np.isfinite(r)


def test_cost_parts_reward_height_and_punish_misses():
    from fr3.bounce.env import bounce_cost
    good = sum(bounce_cost(0.3, 0.0, 0.0, 0.0, 0.1, np.zeros(5)).values())
    off = sum(bounce_cost(0.3, 0.06, 0.06, 0.03, 0.1, np.zeros(5)).values())
    low = sum(bounce_cost(0.03, 0.0, 0.0, 0.0, 0.1, np.zeros(5)).values())
    high = sum(bounce_cost(0.9, 0.0, 0.0, 0.0, 0.1, np.zeros(5)).values())
    assert good > off and good > low and good > high


def test_card_follows_the_rules():
    from fr3.bounce.publish import VARIANTS, card
    from fr3.dash.check import _check_flow, _check_network
    for pid in VARIANTS:
        c = card(pid)
        assert len(c["one_line"]) <= 90
        assert not _check_flow(c["flow"])
        assert not _check_network(c, False)


def test_recorder_writes_every_kind_and_a_report(tmp_path):
    from fr3.bounce import debuglog
    s = Sim(replace(CALM, seconds=8)).reset(seed=2)
    rec = debuglog.Recorder(tmp_path / "run")
    rec.truth = lambda: {"ball": s.ball.p.copy(), "events": s.ball.events}
    rec.attach(s.bot)
    while s.run_until_decision():
        s.bot.decide(np.zeros(core.N_ACT))
    summ = rec.close({"why": s.cause})
    for k in ("frames", "ticks", "hits", "decisions"):
        assert (tmp_path / "run" / f"{k}.jsonl").exists()
    assert summ["lines"]["ticks"] > 100 and summ["dropped"] == 0
    first = json.loads((tmp_path / "run" / "ticks.jsonl").read_text().splitlines()[0])
    assert {"q_deg", "cmd_deg", "paddle_mm", "paddle_want_mm", "think_ms"} <= set(first)
    text = debuglog.report(tmp_path / "run")
    assert "frames" in text and "ticks" in text
    assert debuglog.picture(tmp_path / "run").exists()
