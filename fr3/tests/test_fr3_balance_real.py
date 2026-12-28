"""fr3.balance.real against a drawn camera and a pretend arm: what it sends, and when."""
import numpy as np
import pytest

from fr3.balance import core, real
from fr3.cams import ball as B
from fr3.tests.test_fr3_ball import CAL, picture


@pytest.fixture(scope="module")
def setup():
    _, pol = real.load_policy()
    return pol, B.Paddle(CAL)


def run(setup, xy, seconds=1.0, ball=True):
    pol, paddle = setup
    home = np.asarray(pol.home)
    img = picture(paddle, home, xy)[0] if ball else picture(paddle, home, (0, 0.5), ring=False)[0]
    sent, logs, k = [], [], [0]

    def frame():
        k[0] += 1
        return k[0], img
    r = real.Runner(pol, paddle, frame, lambda: (home.copy(), np.zeros(6)), sent.append, 0.05, B.Colours(), logs.append)
    pol.reset(r.obs(0.0, home, np.zeros(6)))
    t, why = 0.0, ""
    while t < seconds and not why:
        why = r.step(t)
        t += real.TICK
    return home, np.array(sent), logs, why, r


def test_only_joints_4_and_6_move_and_never_past_the_tilt(setup):
    home, sent, logs, why, _ = run(setup, (0.05, -0.04), seconds=4.0)
    assert not why and len(sent) > 300
    d = sent - home
    assert np.abs(d[:, [0, 1, 2, 4]]).max() == 0
    assert np.abs(d[:, [3, 5]]).max() <= core.TILT + 1e-12
    assert np.abs(d[:, [3, 5]]).max() > np.radians(0.5)  # it does answer an off-centre ball
    assert all(l["ball_face_mm"] is not None for l in logs)
    assert abs(logs[-1]["ball_face_mm"][0] - 50) < 6 and abs(logs[-1]["ball_face_mm"][1] + 40) < 6


def test_an_answer_waits_for_the_next_beat(setup, monkeypatch):
    pol, paddle = setup
    home = np.asarray(pol.home)
    img = picture(paddle, home, (0.05, 0.0))[0]
    r = real.Runner(pol, paddle, lambda: (1, img), lambda: (home.copy(), np.zeros(6)), None, 0.05, B.Colours())
    pol.reset(r.obs(0.0, home, np.zeros(6)))
    monkeypatch.setattr(r.pol, "act", lambda obs: home + np.r_[0, 0, 0, 0.05, 0, 0])  # a fixed answer, this test only
    r.step(0.0)  # beat 0: asks
    assert np.allclose(r.goal, home)
    r.step(0.03)  # between beats: nothing new
    assert np.allclose(r.goal, home)
    r.step(0.05)  # beat 1: beat 0's answer takes effect
    assert np.isclose(r.goal[3] - home[3], 0.05)


def test_waits_level_for_a_dropped_ball(setup):
    home, sent, _, why, r = run(setup, None, seconds=8.0, ball=False)
    assert why == "" and r.first_t is None
    assert np.allclose(r.answer, home) and np.allclose(sent[-1], home)


def test_stops_soon_after_the_ball_falls_off(setup):
    pol, paddle = setup
    home = np.asarray(pol.home)
    on, off = picture(paddle, home, (0.0, 0.0))[0], picture(paddle, home, (0, 0.5), ring=False)[0]
    k = [0]

    def frame():
        k[0] += 1
        return k[0], (on if k[0] * real.TICK < 3.0 else off)  # on the paddle for 3 s, then gone
    r = real.Runner(pol, paddle, frame, lambda: (home.copy(), np.zeros(6)), None, 0.05, B.Colours())
    pol.reset(r.obs(0.0, home, np.zeros(6)))
    t, why = 0.0, ""
    while t < 10 and not why:
        why = r.step(t)
        t += real.TICK
    assert why.startswith("the ball fell off") and 3.9 < t < 4.3
    assert 2.8 < r.kept() < 3.1


def test_runner_records_every_frame_and_beat(setup, tmp_path):
    from fr3.balance.debuglog import Recorder
    pol, paddle = setup
    home = np.asarray(pol.home)
    img = picture(paddle, home, (0.02, 0.01))[0]
    k = [0]

    def frame():
        k[0] += 1
        return k[0], img
    rec = Recorder(tmp_path / "run", paddle, home_rad=home, tags=False)
    r = real.Runner(pol, paddle, frame, lambda: (home.copy(), np.zeros(6)), None, 0.05, B.Colours(), rec=rec)
    pol.reset(r.obs(0.0, home, np.zeros(6)))
    for i in range(100):
        r.step(i * real.TICK)
    s = rec.close()
    assert s["frames"] == 100 and s["beats"] == 20
    assert len((tmp_path / "run" / "beats.jsonl").read_text().splitlines()) >= 20
    assert len(list((tmp_path / "run" / "pictures").glob("*.jpg"))) >= 15


def test_a_glimpse_of_the_ball_does_not_start_or_end_the_run(setup):
    """2026-12-06: six frames of a ball going past (0.06 s) counted as balancing, then as "fell off"."""
    pol, paddle = setup
    home = np.asarray(pol.home)
    on, off = picture(paddle, home, (0.0, 0.0))[0], picture(paddle, home, (0, 0.5), ring=False)[0]
    k = [0]

    def frame():
        k[0] += 1
        t = k[0] * real.TICK
        return k[0], (on if 1.0 <= t < 1.1 or t >= 4.0 else off)  # a 0.1 s glimpse at 1 s; dropped on at 4 s
    r = real.Runner(pol, paddle, frame, lambda: (home.copy(), np.zeros(6)), None, 0.05, B.Colours())
    pol.reset(r.obs(0.0, home, np.zeros(6)))
    t, why = 0.0, ""
    while t < 3.5 and not why:
        why = r.step(t)
        t += real.TICK
    assert why == "" and r.first_t is None  # still waiting
    while t < 6.0 and not why:
        why = r.step(t)
        t += real.TICK
    assert why == "" and r.first_t is not None and 3.95 < r.first_t < 4.1  # counted from the first sighting
    assert 1.8 < r.kept() < 2.1
