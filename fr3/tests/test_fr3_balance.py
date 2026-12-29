"""The balance task: frames, signs, the beat, and the frozen policies."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from fr3.balance import core, env as E
from fr3.balance.ball import set_mass
from fr3.balance.beats import Beats
from fr3.dash import cards, check, paths, runtime
from fr3.dash.robot import Arm
from fr3.sim import spec as S

CALM = E.fixed(level=0.0, offset=0.0, noise=0.0, miss=0.0, push_every=0.0, start_r=0.0, start_v=0.0)


@pytest.fixture(scope="module")
def env():
    return E.BalanceEnv(0.1, CALM, seconds=3.0)


def test_face_from_joints_matches_the_model(env):
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = S.HOME + rng.uniform(-.3, .3, 6)
        env.d.qpos[:6] = q
        mujoco.mj_forward(env.m, env.d)
        T = env.geo.face_T(q)
        assert np.allclose(T[:3, 3], env.d.site_xpos[env.s_face], atol=1e-6)
        assert np.allclose(T[:3, :3], env.d.site_xmat[env.s_face].reshape(3, 3), atol=1e-6)


@pytest.mark.parametrize("way", [(1, 0), (-1, 0), (0, 1), (0, -1)])
def test_tilting_one_way_rolls_the_ball_that_way(env, way):
    env.reset(seed=1)
    for _ in range(7):
        env.step(np.array(way) * 0.5)
    assert np.dot(env.b.on_face(env.d)[:2], way) > 0.004


def test_only_the_two_wrist_joints_are_asked_to_move():
    q = core.joints_for(np.radians([3, -2]), S.HOME)
    assert np.allclose(np.delete(q, [3, 5]), np.delete(S.HOME, [3, 5]))
    assert np.allclose(core.tilt_of(q, S.HOME), np.radians([3, -2]))


def test_an_answer_waits_exactly_one_beat(env):
    env.reset(seed=2)
    env.step([1.0, 0.0])
    assert np.allclose(env.goal, S.HOME)  # beat 0 plays what was known before it
    env.step([0.0, 0.0])
    assert env.goal[5] == pytest.approx(S.HOME[5] + core.TILT)


def test_the_ball_is_hollow_and_rolls_like_it(env):
    """On a slope a shell rolls at 3/5 g sin, a solid ball at 5/7. The slope is the face's own, servo sag included."""
    env.reset(seed=3)
    env.m.geom_friction[env.g_ball] = [0.8, 0.001, 0.0]
    g = 9.81 * np.array([np.sin(.05), 0, -np.cos(.05)])
    env.m.opt.gravity[:] = g
    for _ in range(100):
        mujoco.mj_step(env.m, env.d)
    R = env.d.site_xmat[env.b.face].reshape(3, 3).copy()
    v0 = R.T @ env.d.qvel[env.b.v:env.b.v + 3]
    for _ in range(50):
        mujoco.mj_step(env.m, env.d)
    got = (R.T @ env.d.qvel[env.b.v:env.b.v + 3] - v0)[:2] / 0.1
    assert got == pytest.approx(0.6 * (R.T @ g)[:2], abs=0.02)


@pytest.mark.parametrize("k", [0.9, 1.1])
def test_a_heavier_ball_falls_no_faster(env, k):
    """Editing the body alone would scale gravity instead."""
    env.reset(seed=3)
    set_mass(env.m, env.b.body, env.ball_mass * k, env.r)
    env.m.opt.gravity[:] = [0, 0, -9.81]
    env.d.qpos[env.b.q + 2] += 1.0
    mujoco.mj_forward(env.m, env.d)
    assert env.d.qacc[env.b.v + 2] == pytest.approx(-9.81)


def test_balance_1_still_sees_what_it_was_trained_on(env):
    o, _ = env.reset(seed=1)
    assert o.shape == (core.n_in(),) == (36,)


def test_balance_2_is_told_the_arms_delay():
    e = E.BalanceEnv(0.1, E.LATE, hist=E.HIST2, tell=True)
    seen = []
    for k in range(40):
        o, _ = e.reset(seed=k)
        assert o.shape == (53,)
        seen.append((e.arm_n * E.PHYS_DT, float(o[-1]) * core.DELAY_SPAN))
    true, told = np.array(seen).T
    assert 0.059 < true.min() < 0.1 and 0.25 < true.max() < 0.301
    assert np.abs(true - told).max() < 0.0601 and np.abs(true - told).max() > 0.03
    caps = set()
    for k in range(20):
        e.reset(seed=k)
        caps.add(round(float(np.degrees(e.ramp.vmax)), 1))
    assert len(caps) > 10 and 20 <= min(caps) and max(caps) <= 40


def test_a_late_arm_moves_that_much_later():
    def first_move(d):
        e = E.BalanceEnv(0.1, E.fixed(arm_delay=(d, d), cam_delay=(.01, .01), level=0.0, push_every=0.0, start_v=0.0), hist=E.HIST2, tell=True)
        e.reset(seed=0)
        e.step([1.0, 0.0])  # decided now, used from the next beat
        t, q0 = 0.0, e.d.qpos[5]
        for k in range(60):
            e.step([1.0, 0.0])
            if abs(e.d.qpos[5] - q0) > 2e-3:
                return e.t
    assert first_move(.28) - first_move(.06) == pytest.approx(0.22, abs=0.101)


def test_a_wobbling_arm_never_uses_commands_out_of_order():
    e = E.BalanceEnv(0.05, replace(E.LATE, arm_delay=(.06, .06)), hist=E.HIST2, tell=True)
    e.reset(seed=4)
    used = []
    for k in range(200):
        e.step(np.random.default_rng(k).uniform(-1, 1, 2))
        used.append(e.used)
    assert all(b >= a for a, b in zip(used, used[1:]))


def test_the_late_arm_in_the_dashboard():
    s = runtime.LateArm(0.28, 0.01, np.zeros(6))
    out = [s.step(np.full(6, k + 1.0))[0] for k in range(40)]
    assert out[27] == 0 and out[28] == 1
    s = runtime.LateArm(0.0, 0.01, np.zeros(6))
    assert s.step(np.ones(6))[0] == 1


def test_a_told_policy_gets_the_delay_from_the_dashboard():
    obs = runtime.observation(1.0, S.HOME, np.zeros(6), S.HOME, np.zeros(3), None, None, 0.15)
    assert obs["arm_delay"] == 0.15
    assert runtime.observation(1.0, S.HOME, np.zeros(6), S.HOME, np.zeros(3))["arm_delay"] is None
    net = core.Net([(np.zeros((64, 53)), np.zeros(64)), (np.zeros((2, 64)), np.zeros(2))], 12, True)
    s = core.Senses(0.1, 12, True)
    assert s.look([0, 0], [0, 0], 0.15)[-1] == pytest.approx(0.5)
    assert s.look([0, 0], [0, 0])[-1] == pytest.approx(0.28 / 0.3)


def test_beats_never_early_and_count_what_is_late():
    b = Beats(0.1)
    used = []
    for k in range(40):
        t = k * 0.01
        if b.due(t):
            b.tick(t, f"answer {k}", True)
            used.append(t)
    assert np.allclose(np.diff(used), 0.1)
    for k in range(3):
        assert not b.stop_why()
        b.tick(10 + k, None, False)
    assert b.missed == 3 and b.stop_why()
    assert b.goal == "answer 30"  # a late answer never replaces the last good one


def ours():
    return [d for d in sorted(paths.POLICIES.glob("fr3-balance-*")) if (d / "weights.npz").exists()]


@pytest.mark.parametrize("d", ours(), ids=lambda d: d.name)
def test_frozen_policy_runs_through_the_dashboards_own_check(d):
    card = {**cards.load_policy(d.name), "id": d.name}
    assert not check.check_card(d, {x.name for x in paths.POLICIES.iterdir()})
    if card["status"] == "deployable":
        r = runtime.sim_check(card, Arm(paths.SCENE))
        assert r["ok"], r["why"]


@pytest.mark.parametrize("d", ours(), ids=lambda d: d.name)
def test_a_policy_never_asks_for_more_than_its_tilt(d):
    pol = runtime.load({**cards.load_policy(d.name), "id": d.name})
    rng, T = np.random.default_rng(0), pol.geo.face_T(S.HOME)
    obs = lambda t, ball: runtime.observation(t, S.HOME, np.zeros(6), S.HOME, T[:3, 3], None, ball)
    pol.reset(obs(0, None))
    for k in range(300):
        ball = T[:3, 3] + T[:3, :3] @ rng.normal(0, .06, 3) if rng.random() > .1 else None
        q = pol.act(obs(10 + k * pol.beat, ball))
        assert np.all(np.abs(q - S.HOME)[[3, 5]] <= core.TILT + 1e-9) and np.allclose(np.delete(q, [3, 5]), np.delete(S.HOME, [3, 5]))
    for k in range(20):  # nothing seen: it goes level
        q = pol.act(obs(1000 + k, None))
    assert np.allclose(q, S.HOME)


def _face_world(m, q):
    d = mujoco.MjData(m)
    d.qpos[:6] = q
    mujoco.mj_kinematics(m, d)
    s = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "paddle_face")
    return d.site_xpos[s].copy(), d.site_xmat[s].reshape(3, 3).copy()


def test_turned_racket_at_turned_home_is_the_cad_racket_at_home():
    # 2026-12-05: the holder is bolted on turned -90 deg (fr3-holder-turned); j6 at +90 must put the face back exactly
    p0, R0 = _face_world(E.model(), S.HOME)
    p1, R1 = _face_world(E.model(-90.0), E.home_for(-90.0))
    assert np.allclose(p0, p1, atol=1e-9) and np.allclose(R0, R1, atol=1e-9)
    assert np.isclose(np.degrees(E.home_for(-90.0)[5] - S.HOME[5]), 90.0)
    # and the CAD home with the turned racket does NOT: the face would point sideways
    _, R2 = _face_world(E.model(-90.0), S.HOME)
    assert not np.allclose(R2, R0, atol=1e-3)


def test_balance_3_world_and_tilts_follow_the_turned_home():
    w, hist, tell = E.setup("fr3-balance3-100ms")
    assert w.mount_deg == -90.0 and hist == core.HIST and not tell
    e = E.BalanceEnv(0.1, replace(w, level=0.0, offset=0.0, noise=0.0, miss=0.0, push_every=0.0, start_r=0.0, start_v=0.0), seed=0)
    e.reset(seed=0)
    assert np.allclose(e.d.qpos[:6], E.home_for(-90.0))
    for _ in range(20):  # level answers keep a centred ball centred, as on the CAD racket
        _, _, out, _, info = e.step(np.zeros(2))
        assert not out
    assert info["off"] < 0.01
    e.cfg = CALM  # a world without the mount rebuilds the CAD racket
    e.reset(seed=0)
    assert e.mount == 0.0 and np.allclose(e.d.qpos[:6], S.HOME)


def test_a_policy_with_its_own_home_goes_there():
    net = core.Net([(np.zeros((64, core.N_IN)), np.zeros(64)), (np.zeros((64, 64)), np.zeros(64)), (np.zeros((2, 64)), np.zeros(2))])
    home = E.home_for(-90.0)
    b = core.Balance(net, E.geometry(E.model(-90.0)), 0.1, 0.0785, home)
    obs = runtime.observation(0.0, S.HOME, np.zeros(6), S.HOME, np.zeros(3))
    b.reset(obs)
    q = b.act({**obs, "t": 100.0})
    assert np.allclose(q, home)  # not the dashboard's home


def test_dashboard_runs_balance_3_on_the_turned_racket_only():
    card = paths.read_json(paths.POLICIES / "fr3-balance3-50ms" / "card.json")
    assert runtime.sim_check(card, Arm(paths.SCENE))["ok"]
    dep = {k: v for k, v in card["deploy"].items() if k not in ("mount_deg", "home_deg")}
    assert not runtime.sim_check({**card, "deploy": dep}, Arm(paths.SCENE))["ok"]  # the CAD racket drops it
    a = Arm(paths.SCENE).mount_for(card["deploy"])
    assert np.isclose(np.degrees(a.home[5]), 90.0)
    a.mount_for({})
    assert np.allclose(a.home, Arm(paths.SCENE).home)
