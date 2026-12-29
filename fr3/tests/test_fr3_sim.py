"""The FR3 model against published numbers, and the benchmark's moving parts against closed forms."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from fr3.bench import instant, mount
from fr3.bench.backend import RealBackend, SimBackend, SimParams, make
from fr3.bench.common import stream, trapezoid
from fr3.sim import check
from fr3.sim import spec as S

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def scene():
    return check.load()


def test_files_are_what_build_writes(scene):
    from fr3.sim import build
    kp, kv = build.servo_gains(build.reference_inertia())
    assert build.FR3_XML.read_text() == build.fr3_xml(kp, kv)
    assert build.SCENE_XML.read_text() == build.scene_xml()


def test_names_the_dashboard_relies_on(scene):
    m, _ = scene
    assert [m.joint(j).name for j in S.JOINTS] == [m.joint(i).name for i in range(6)]
    assert [m.actuator(i).name for i in range(m.nu)] == list(S.JOINTS)
    for c in ("front", "side", "top", "wrist"):
        m.camera(c)
    for s in ("tool0", "paddle_face"):
        m.site(s)
    for b in ("table", "ball", "paddle"):
        m.body(b)
    assert m.key("home").qpos[:6] == pytest.approx(S.HOME)
    assert m.key("photo").qpos[:6] == pytest.approx(S.PHOTO_POSE)
    with pytest.raises(KeyError):
        m.geom("net")  # the ping pong table is gone


def test_limits_are_the_manuals(scene):
    m, _ = scene
    assert np.rad2deg(m.jnt_range[:6]) == pytest.approx(
        np.array([[-175, 175], [-265, 85], [-150, 150], [-265, 85], [-175, 175], [-175, 175]]), abs=1e-5)


def test_forward_kinematics_matches_published_dh():
    mm, deg = check.fk_error_mm(300)
    assert mm < 1e-6 and deg < 1e-6


def test_it_is_the_3kg_model(scene):
    m, _ = scene
    assert -S.DH_A[1] - S.DH_A[2] + S.DH_D[4] == pytest.approx(S.REACH_M)
    arm = sum(m.body(b).mass[0] for b in ("base_link",) + S.LINKS)
    assert arm == pytest.approx(13.734, abs=0.01)
    assert abs(arm - S.WEIGHT_KG) < 1.5


def test_centres_of_mass_lie_inside_their_links():
    for link, (ours, urdf) in check.com_inside_mesh().items():
        assert ours == 0.0, link
    assert check.com_inside_mesh()["upperarm_link"][1] > 50  # the URDF's own number is outside


def test_torque_assumption_can_carry_the_rated_load():
    assert (check.gravity_torque(S.PAYLOAD_KG, n=2000) < S.TORQUE).all()
    assert (check.torque_floor(n=2000) < S.TORQUE).all()


def test_no_contacts_at_home_and_stable(scene):
    _, d = check.load()
    assert d.ncon == 0
    r = check.stability(10.0)
    assert r["finite"] and r["robot_contact_steps"] == 0
    assert r["joint_drift_deg"] < 0.01 and r["max_qvel"] < 1e-2


def test_both_keyframes_are_clear_and_inside_limits(scene):
    m, _ = scene
    d = mujoco.MjData(m)
    for k in ("home", "photo"):
        mujoco.mj_resetDataKeyframe(m, d, m.key(k).id)
        mujoco.mj_forward(m, d)
        assert d.ncon == 0, k
        assert (d.qpos[:6] >= S.SOFT_LOWER - 1e-9).all() and (d.qpos[:6] <= S.SOFT_UPPER + 1e-9).all()


def test_room_is_only_for_looking_at(scene):
    m, _ = scene
    room = [g for g in range(m.ngeom) if m.geom_group[g] == 1]
    assert len(room) > 20
    assert not m.geom_contype[room].any() and not m.geom_conaffinity[room].any()
    assert m.geom("table_top").size[0] == pytest.approx(S.TABLE_RADIUS)


def test_base_wrench_matches_the_sensor_and_the_weight():
    assert mount.sensor_check() < 1e-6
    F, M = mount.Base().wrench(S.HOME)
    assert F == pytest.approx([0, 0, -9.81 * (S.MASS.sum() + S.BASE_MASS + S.PADDLE_MASS)], abs=1e-6)


def test_tipping_and_bolt_formulas():
    F, M = np.array([0, 0, -100.0]), np.array([50.0, 0, 0])
    hold = (20 * 9.81 + 100) * 0.36 * np.cos(np.pi / 4)
    assert mount.tip_ratio(F, M, 20.0, 0.36)[0] == pytest.approx(50 / hold)
    F2 = np.array([30.0, 0, -100.0])  # a side push has the table height as its lever
    assert mount.tip_load(F2, np.zeros(3))[0][0] == pytest.approx(30 * S.TABLE_HEIGHT)
    assert mount.bolt_load(np.array([0, 0, -1e4]), M)[0] == 0.0  # pressed down hard: no pull
    assert mount.bolt_load(F, 2 * M)[0] > mount.bolt_load(F, M)[0] > 0


def test_faster_than_real_time():
    assert check.realtime_factor(1000) > 5


def test_trapezoid_respects_limits():
    T, f = trapezoid(np.zeros(6), np.deg2rad([90, 10, 0, 0, 0, -5]), np.pi, 6.0)
    q = np.array([f(t) for t in np.arange(0, T, 1e-3)])
    v = np.diff(q, axis=0) / 1e-3
    assert np.abs(v).max() <= np.pi * 1.001 and np.abs(np.diff(v, axis=0)).max() / 1e-3 <= 6.1
    assert f(T) == pytest.approx(np.deg2rad([90, 10, 0, 0, 0, -5]))


def test_latency_is_what_was_asked_for():
    for L in (0.0, 0.020):
        b = SimBackend(SimParams(latency=L, interp="hold"))
        b.connect()
        b.send_joint(S.HOME + np.deg2rad([1, 0, 0, 0, 0, 0]))
        log = b.wait_until(0.1)
        first = next(s.t for s in log if abs(s.q[0] - S.HOME[0]) > 1e-9)
        assert L < first <= L + 0.003


def test_limiter_caps_speed_and_acceleration():
    b = SimBackend(SimParams(amax=10.0, vmax=1.0))
    b.connect()
    b.send_joint(S.HOME + np.array([1.0, 0, 0, 0, 0, 0]))
    vs = []
    while b.now() < 2.0:
        b.step()
        vs.append(b.v[0])
    assert max(vs) <= 1.0 + 1e-9 and np.abs(np.diff(vs)).max() <= 10.0 * 0.001 + 1e-9
    assert b.read_state().q[0] == pytest.approx(S.HOME[0] + 1.0, abs=2e-3)


def test_move_settles_with_no_overshoot():
    b = make("sim", SimParams(amax=1.5 * S.LOAD_CURVE_ACC))
    b.connect()
    q1 = S.HOME + np.deg2rad([20, 0, 0, 0, 0, 0])
    T, f = trapezoid(S.HOME, q1, S.VMAX[0], S.LOAD_CURVE_ACC)
    _, q, qd, _ = stream(b, f, T, 0.008, 0.5)
    assert np.rad2deg(np.abs(q[-1] - q1).max()) < 0.01
    assert np.rad2deg((q[:, 0] - q1[0]).max()) < 0.05
    assert np.rad2deg(np.abs(qd).max()) <= 181


def test_minimum_time_matches_bang_bang_and_speed_bound():
    arm = instant.Arm()
    Q, ds = instant.joint_path(0, 20.0)
    T, _ = instant.topp(arm, Q, ds, amax=10.0)
    assert T == pytest.approx(2 * np.sqrt(np.deg2rad(20) / 10.0), rel=0.02)
    T, _ = instant.topp(arm, Q, ds, vmax=np.pi)
    assert T == pytest.approx(20 / 180, rel=0.02)


def test_more_torque_is_never_slower():
    arm = instant.Arm()
    Q, ds = instant.joint_path(1, 20.0)
    ts = [instant.topp(arm, Q, ds, tau=k * S.TORQUE)[0] for k in (0.75, 1.0, 1.5)]
    assert ts[0] > ts[1] > ts[2]


def test_ideal_time_is_achievable():
    """Feed the torque-limited plan back through the dynamics: it must stay inside the torque limits."""
    arm = instant.Arm()
    Q, ds = instant.joint_path(1, 20.0, n=400)
    T, t = instant.topp(arm, Q, ds, tau=S.TORQUE)
    sd = [0.0]
    for dt in np.diff(t):
        sd.append(2 * ds / dt - sd[-1])
    f, Qp = np.square(sd), np.gradient(Q, ds, axis=0)
    u = np.diff(f) / (2 * ds)  # constant acceleration between samples
    over = []
    for k in range(399):
        M, g, c = arm.dyn(0.5 * (Q[k] + Q[k + 1]), Qp[k])
        over.append(np.max(np.abs(M @ Qp[k] * u[k] + g + c * 0.5 * (f[k] + f[k + 1])) / S.TORQUE))
    assert max(over) < 1.02 and np.median(over) > 0.98  # inside the limit, and using all of it


def test_real_backend_refuses():
    with pytest.raises(NotImplementedError):
        RealBackend().connect()


def test_ball_bounces_like_a_ping_pong_ball():
    """ITTF table: dropped from 30 cm the ball comes back to about 23 cm."""
    m, d = check.load()
    d.qpos[8] = 0.32
    peak, rising = 0.0, False
    for _ in range(800):
        mujoco.mj_step(m, d)
        rising = rising or d.qvel[8] > 0.5
        peak = max(peak, d.qpos[8] - 0.02) if rising else peak
    assert peak == pytest.approx(0.23, abs=0.02)


# -- the hard floor over the table ------------------------------------------------------------------


def test_floor_height_is_the_true_lowest_point():
    """Against MuJoCo's own distance to a plane, over random poses."""
    from fr3.dash.robot import Arm
    from fr3.sim.build import SCENE_XML
    a = Arm(SCENE_XML)
    spec = mujoco.MjSpec.from_file(str(SCENE_XML))
    spec.worldbody.add_geom(name="probe", type=mujoco.mjtGeom.mjGEOM_BOX, size=[3, 3, 0.5], pos=[0, 0, -5], contype=0, conaffinity=0)
    m = spec.compile()
    d, probe, r = mujoco.MjData(m), m.geom("probe").id, np.random.default_rng(0)
    for _ in range(40):
        d.qpos[:6] = r.uniform(S.SOFT_LOWER, S.SOFT_UPPER)
        mujoco.mj_kinematics(m, d)
        near = min(mujoco.mj_geomDistance(m, d, probe, int(g), 10.0, None) for g in range(m.ngeom)
                   if m.geom_bodyid[g] in a.root and m.geom_contype[g]) - 4.5
        assert abs(near - a.floor.lowest(d.qpos[:6])) < 1e-3


def test_nothing_drives_the_arm_into_the_table():
    """Hostile targets below the table, through both command paths, as fast as the joints go.

    The arm may pass through itself here, so nothing but the floor can be what saves it."""
    from fr3.bench.backend import SimBackend, SimParams
    from fr3.dash.robot import Arm, Limiter
    from fr3.sim.build import SCENE_XML
    a, r = Arm(SCENE_XML), np.random.default_rng(1)
    b = SimBackend(SimParams(amax=S.ACC_FAST), scene=True)
    for m in (a.m, b.model):
        m.geom_contype[:] = m.geom_conaffinity[:] = 0
    dives = [q for q in r.uniform(S.SOFT_LOWER, S.SOFT_UPPER, (400, 6)) if a.floor.lowest(q) < -0.05][:25]
    assert len(dives) == 25
    d, lim, held, low = a.fresh(), Limiter(a, 180.0, a.home), 0, np.inf
    for q in dives:
        for _ in range(150):
            a.advance(d, 0.01, lim.step(q, 0.01))
            held += lim.held
            low = min(low, a.floor.lowest(a.q(d)))
            assert a.floor.lowest(lim.q) >= S.FLOOR_M - 1e-6
    assert held > 100 and low > 0.005
    b.connect()
    low = np.inf
    for q in dives[:8]:
        b.send_joint(q)
        for _ in range(1500):
            b.step()
            low = min(low, b.floor.lowest(b.data.qpos[:6]))
    assert low > 0.005


def test_below_the_floor_the_arm_may_only_rise():
    from fr3.dash.robot import Arm
    from fr3.sim.build import SCENE_XML
    a, r = Arm(SCENE_XML), np.random.default_rng(2)
    q = next(q for q in r.uniform(S.SOFT_LOWER, S.SOFT_UPPER, (500, 6)) if -0.05 < a.floor.lowest(q) < 0)
    for _ in range(200):
        to, _ = a.floor.guard(q, q + r.uniform(-0.02, 0.02, 6), 0.01)
        assert a.floor.lowest(to) >= a.floor.lowest(q) - 2e-9


def test_sim_replays_the_real_arm_within_a_tenth_of_a_degree():
    """Step C, 2026-12-03: joint 4's recorded steps and wiggle, replayed through the sim as built."""
    from fr3.sysid import analyse_servo as A
    from fr3.sysid import replay
    rec = ROOT / "out/fr3/sysid/servo-20261203-224219.npz"
    if not rec.is_file():
        pytest.skip("the real recording lives in out/, which is not in git")
    d, cols = A.load(rec)
    steps, (wiggle, _) = replay.errors(d, cols, 4, SimParams())
    assert steps < 0.1 and wiggle < 0.1
