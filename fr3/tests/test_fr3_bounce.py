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


def test_planner_tosses_and_hits_in_a_calm_world(monkeypatch):
    """At the balance home, where we run (2026-12-09: at the old bounce home a stroke brings wrist 1 within 25 mm of the
    table, which the keep-out guard refuses). The unclamped planner at its old 30 cm aim (Bounces 1-6; their frozen
    copies keep it); Bounce 7's 40 cm aim inside the clamper is the next test."""
    monkeypatch.setattr(core, "H_TARGET", 0.30)
    monkeypatch.setattr(core, "H_SPAN", 0.12)
    for k, v in {"S_MAX": 0.95, "LAUNCH_BRAKE": 1.4 * core.G, "HIT_BRAKE": 1.4 * core.G, "A_MAX": 14.0,
                 "Z_GRID": (-0.08, -0.06, -0.04, -0.02, 0.0, 0.02, 0.04)}.items():
        monkeypatch.setattr(core, k, v)
    hits = []
    for seed in range(4):
        s = Sim(replace(CALM, seconds=15, home_deg=(0.0, -110.0, -115.0, 45.0, 90.0, 90.0))).reset(seed=seed)
        while s.run_until_decision():
            s.bot.decide(np.zeros(core.N_ACT))
        assert any(L["kind"] == "launch" for L in s.bot.log), "it never tossed"
        hits.append(s.bot.n_bounce)
    assert max(hits) >= 3


def test_planner_alone_bounces_inside_the_clamper_and_its_height_knob_works():
    """Bounce 7's planner inside the clamper (phase 1 world): it keeps bouncing, and aiming high (55 cm) bounces higher
    than aiming low (25 cm)."""
    from fr3.bounce.train import S1_FIXED
    med = {}
    for a0 in (-1.0, 1.0):
        tops, hits = [], []
        for seed in range(6_500_000, 6_500_016):  # 4 or 8 tries were too few to tell 40 cm from 25 (2026-12-14)
            s = Sim(replace(S1_FIXED, seconds=20)).reset(seed=seed)
            a = np.zeros(core.N_ACT)
            a[0] = a0
            while s.run_until_decision():
                s.bot.decide(a)
            hits.append(s.bot.n_bounce)
            tops += [L["seen_apex"] for L in s.bot.log if L.get("seen_apex") is not None][1:]
        med[a0] = float(np.median(tops))
        assert max(hits) >= 2
    assert core.H_TARGET == 0.40 and med[1.0] > med[-1.0] + 0.03, med


def test_obs_and_actions_have_their_sizes():
    from fr3.bounce.env import BounceEnv
    env = BounceEnv(replace(CALM, seconds=6), seed=1)
    o, _ = env.reset()
    assert o.shape == (core.N_OBS,) and np.isfinite(o).all()
    o, r, te, tr, info = env.step(np.zeros(core.N_ACT))
    assert o.shape == (core.N_OBS,) and np.isfinite(r)


def test_reward_pays_height_and_never_makes_a_bounce_worse_than_none():
    from fr3.bounce.env import W, bounce_reward
    z = np.zeros(5)
    r = lambda *x: bounce_reward(*x)["r"]
    good = r(0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, z)
    off = r(0.3, 0.06, 0.02, 0.2, 0.0, 0.05, 0.03, 0.06, z)
    low = r(0.03, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, z)
    high = r(0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, z)
    assert good > off and good > low and good > high
    worst = r(0.10, 1.0, 0.0, 5.0, 0.0, 5.0, 1.0, 1.0, np.ones(5))  # every flaw at its worst
    assert worst > 0 and low == 0  # a real bounce is always worth something; a dribble is worth nothing, not less
    assert W["drop"] > 0  # so dropping the ball is the only way to lose points (with lying down)
    # bringing a stray ball back is credited: came in 10 cm out, sent to land 4 cm out
    assert r(0.3, 0.04, 0.10, 0.1, 0.2, 0.0, 0.0, 0.0, z) > 0.95 * good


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


# -- Bounce 5 (2026-12-09): the balancer centres, the sim keeps the runner's limits --

def test_hybrid_deploy_file_makes_bouncer_the_hybrid(tmp_path):
    import importlib.util
    from fr3.bounce import train as TR
    f = tmp_path / "deploy.py"
    f.write_text(TR.deploy_source({"centre": "balance3"}))
    spec = importlib.util.spec_from_file_location("d5", f)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.Bouncer.__name__ == "Hybrid" and m.Bouncer.__mro__[1].__name__ == "Bouncer"
    assert TR.deploy_source({}) == open(core.__file__).read()  # older cards: core.py alone, as before


def test_balancer_centres_and_tosses_at_the_balance_home():
    from fr3.bounce import hybrid as HY
    from fr3.bounce import train as TR
    bal = HY.load_balancer()
    tossed = 0
    for i in range(4):
        s = Sim(replace(TR.R5, seconds=8.0), bouncer=lambda g, c, b=None: HY.Hybrid(g, c, b, balancer=bal)).reset(seed=i)
        assert np.degrees(s.geo.home)[1] == pytest.approx(-110.0)
        z = core.Zero()
        while s.run_until_decision():
            s.bot.decide(z(s.bot.obs(s.t)))
        tossed += any(L["kind"] == "launch" for L in s.bot.log)
    assert tossed >= 3


def test_sim_clamps_targets_to_the_runners_box():
    from fr3.bounce.sim import room_box
    lo, hi = room_box((20.0, (22.0, 35.0), 35.0, 35.0, 30.0, 25.0))
    assert lo[1] == 22.0 and hi[1] == 35.0 and lo[0] == hi[0] == 20.0
    w = replace(CALM, seconds=0.2, room_deg=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0))
    s = Sim(w).reset(seed=1)
    s.bot.tick = lambda t, q: s.geo.home + np.radians(30.0)  # asks far outside the box
    for _ in range(10):
        s.tick()
    assert np.degrees(np.abs(s.arm.cmd - s.geo.home)).max() <= 1.0 + 1e-6


def test_late_frames_arrive_late_and_kicks_change_the_bounce():
    from fr3.bounce.sim import Frames
    cam = core.Camera(1000.0, 640.0, 360.0, np.eye(3), np.array([0.0, 0.0, -1.0]))
    f = Frames(cam, 0, 100.0, 0.02, 0.5, 0.3, 0.0, np.random.default_rng(0), trouble={"late_p": 0.5, "late_s": (0.1, 0.1)})
    for k in range(200):
        f.shoot(k * 0.01, np.zeros(3), np.eye(4))
    late = np.array([a - t for t, a, _, _ in f.hist])
    assert 0.3 < np.mean(late > 0.05) < 0.7 and late.max() == pytest.approx(0.12)
