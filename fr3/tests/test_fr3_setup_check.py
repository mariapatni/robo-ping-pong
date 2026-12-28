"""The setup check (fr3/setup_check.py) on made-up cameras: no camera, no arm."""

import itertools
import time

import numpy as np

from fr3 import setup_check as S


class Cam:
    """Hands out a new grey picture at `fps`; `grey` is its brightness."""

    def __init__(self, name, fps=80.0, grey=100):
        self.name, self.fps, self.t0 = name, fps, time.monotonic()
        self.img = np.full((720, 1280, 3), grey, np.uint8)

    @property
    def pts_list(self):
        return list(np.arange(int((time.monotonic() - self.t0) * self.fps)) / self.fps)

    def latest(self):
        return int((time.monotonic() - self.t0) * self.fps) / self.fps + self.t0, self.img


def test_fps_is_read_from_the_cameras_clock():
    assert abs(S.fps_of(np.arange(400) / 79.7) - 79.7) < 1e-6
    assert S.fps_of([]) == 0.0


def test_slow_camera_fails(monkeypatch, capsys):
    monkeypatch.setattr(S.real, "cut_share", lambda cams, s: [0.0] * len(cams))
    rep = S.Report()
    S.check_frames(rep, [Cam("a"), Cam("b")], 0.3)
    assert rep.failed == []
    S.check_frames(rep, [Cam("a"), Cam("b", fps=60)], 0.3)
    assert rep.failed == ["Frame rate"]


def test_broken_pictures_fail(monkeypatch):
    monkeypatch.setattr(S.real, "cut_share", lambda cams, s: [0.0, 0.7])
    rep = S.Report()
    S.check_frames(rep, [Cam("a"), Cam("b")], 0.3)
    assert rep.failed == ["Pictures"]


def test_exposure_needs_enough_light_and_not_too_much():
    for grey, bad in ((100, []), (20, ["Exposure"]), (250, ["Exposure"])):
        rep = S.Report()
        S.check_exposure(rep, [Cam("a", grey=grey), Cam("b", grey=100)], lambda k, e: None)
        assert rep.failed == bad


def test_ball_found_steady_missing_or_jittering(tmp_path):
    shaky = itertools.cycle([(x, 360.0, 12.0) for x in (640.0, 640.0, 644.0, 644.0)])  # the cameras take turns
    for find, bad in ((lambda img: (640.0, 360.0, 12.0), []), (lambda img: None, ["Ball"]),
                      (lambda img: next(shaky), ["Steady"])):
        rep = S.Report()
        S.check_ball(rep, [Cam("a"), Cam("b")], [find, find], tmp_path, wait_s=0.1, look_s=0.5)
        assert rep.failed == bad
        assert (tmp_path / "a.jpg").exists() and (tmp_path / "b.jpg").exists()


def test_the_network_is_in_the_repo():
    assert (S.paths.ROOT / "fr3" / "eye" / "model" / "finder.onnx").exists()
    grey = np.full((720, 1280, 3), 110, np.uint8)
    assert S.WholeEye(S.real.Still([grey] * 3))(grey) is None  # no ball in an empty picture


def test_something_taken_for_a_ball_fails():
    for find, bad in ((lambda img: None, []), (lambda img: (640.0, 360.0, 12.0), ["No ball"])):
        rep = S.Report()
        S.check_empty(rep, [Cam("a"), Cam("b")], [find, find], look_s=0.3)
        assert rep.failed == bad
