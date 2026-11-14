"""The image-space ball tracker (hw/ball_track2d.py) on synthetic frames."""

from types import SimpleNamespace as C

import numpy as np

from hw.ball_track2d import Track2D

DT = 1 / 40  # the live watcher's detection rate


def ball(u, v, r=15.0, score=1.8):
    return C(u=u, v=v, r=r, score=score)


def run(track, frames, t0=0.0):
    t = t0
    for cands in frames:
        track.step(t, cands)
        t += DT
    return t


def test_one_frame_speck_does_not_steal_the_track():
    tr = Track2D()
    t = run(tr, [[ball(500, 400)]] * 10)
    # A far blob scoring higher than the ball, for one frame, beside the ball.
    out = tr.step(t, [ball(500, 400), ball(900, 200, score=3.0)])
    assert [o.chosen for o in out] == [True, False]
    assert out[1].confidence < 0.01
    u, v, _ = tr.position
    assert abs(u - 500) < 1 and abs(v - 400) < 1
    # Alone, the far blob doesn't win either: the track coasts instead.
    out = tr.step(t + DT, [ball(900, 200, score=3.0)])
    assert not out[0].chosen and tr.state == "coasting"
    assert abs(tr.position[0] - 500) < 2


def test_noise_is_smoothed():
    rng = np.random.default_rng(0)
    tr = Track2D()
    raw, filt = [], []
    t = 0.0
    for _ in range(80):
        z = np.array([600.0, 300.0]) + rng.normal(0, 3, 2)
        tr.step(t, [ball(*z)])
        t += DT
        raw.append(np.linalg.norm(z - [600, 300]))
        filt.append(np.linalg.norm(np.array(tr.position[:2]) - [600, 300]))
    assert np.mean(filt[20:]) < 0.7 * np.mean(raw[20:])


def test_follows_a_moving_ball_and_a_bounce():
    tr = Track2D()
    t, u, v, vu, vv = 0.0, 300.0, 200.0, 200.0, 400.0  # px/s
    for i in range(60):
        if i == 30:
            vv = -vv  # a bounce: the vertical velocity reverses in one frame
        u, v = u + vu * DT, v + vv * DT
        out = tr.step(t, [ball(u, v)])
        t += DT
        assert out[0].chosen, f"frame {i} rejected"
    assert np.hypot(tr.position[0] - u, tr.position[1] - v) < 5


def test_reacquires_after_the_ball_is_moved():
    tr = Track2D()
    t = run(tr, [[ball(500, 400)]] * 10)
    # Picked up and put down elsewhere: only the new spot is seen.
    t = run(tr, [[ball(1000, 600)]] * 20, t)
    assert tr.state == "tracking"
    assert np.hypot(tr.position[0] - 1000, tr.position[1] - 600) < 2


def test_specks_are_never_the_ball():
    tr = Track2D()
    out = tr.step(0.0, [ball(100, 100, r=3.0, score=5.0)])
    assert out == [] and tr.state == "searching"


def test_a_new_track_needs_confirming():
    tr = Track2D()
    tr.step(0.0, [ball(500, 400)])
    assert tr.state == "starting"
    run(tr, [[ball(500, 400)]] * 3, DT)
    assert tr.state == "tracking"
