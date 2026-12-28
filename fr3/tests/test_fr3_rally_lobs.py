"""The lob recorder (fr3/rally/lobs.py): known lobs, seen through the calibrated cameras with the real rig's noise, come
back with the right place, height, angle and spread. No camera, no arm."""
import re
from pathlib import Path

import numpy as np
import pytest

from fr3.rally import core as C
from fr3.rally import lobs as LB


@pytest.fixture(scope="module")
def rig():
    from fr3.bounce.sim import real_cameras
    return real_cameras(), LB.ready_place()


def seen(cams, lobs, seed=0, px=1.2, miss=0.10, extra=None):
    """Both cameras' sightings of lobs [(start, p, v, T)]: noise, missed pictures, a lamp, and a stray thing now and then."""
    r, out = np.random.default_rng(seed), []
    end = lobs[-1][0] + lobs[-1][3] + 1.0
    for c, cam in enumerate(cams):
        rows, off = [], r.normal(0, 0.002)  # its clock, 2 ms out
        for t in np.arange(0.004 * c, end, 1 / 82.5):
            zs = [(400.3 + 300 * c, 220.8, 9.0, 0.6)]
            for s, p, v, T in lobs:
                if s <= t <= s + T and r.random() > miss:
                    u, w, rad = cam.project(LB.path(p, v, [t - s], extra)[0])
                    if 0 < u < 1280 and 0 < w < 720:
                        zs.append((u + px * r.normal(), w + px * r.normal(), rad, 0.8))
            if r.random() < 0.05:
                zs.append((r.uniform(0, 1280), r.uniform(0, 720), 8.0, 0.3))
            rows.append((t + off, zs))
        out.append(rows)
    return out


def throws(ready, n, seed=0, side=30.0, aim=0.07, up=(0.2, 0.55)):
    r, out = np.random.default_rng(seed), []
    for i in range(n):
        a, d = np.radians(r.uniform(-side, side)), r.uniform(0.7, 1.0)
        p = np.array([ready[0] + d * np.sin(a), ready[1] - d * np.cos(a), r.uniform(0.28, 0.45)])
        to = np.r_[ready[:2] + aim * r.normal(size=2), ready[2] + C.BALL_R]
        v = C.throw(p[None], to[None], r.uniform(*up, 1))[0]
        T = float(C.down_to(p[None], v[None], to[2:])[0][0])
        out.append((1.0 + 1.5 * i, p, v, T, to))
    return out


def test_noisy_lobs_are_all_found_and_measured(rig):
    cams, ready = rig
    true = throws(ready, 30)
    L = LB.measure(*seen(cams, [x[:4] for x in true]), cams, ready)
    assert len(L) == 30
    for seed in (1, 2):  # and no lob lost, split or invented in 60 more
        more = throws(ready, 30, seed)
        assert len(LB.measure(*seen(cams, [x[:4] for x in more], seed), cams, ready)) == 30
    land = np.array([np.subtract(x["lands_m"], y[4][:2]) for x, y in zip(L, true)])
    start = np.array([LB.path(x["from_m"], x["v_m_s"], [y[0] - x["t0"]])[0] - y[1] for x, y in zip(L, true)])
    print("landing off, cm:", 100 * np.abs(land).mean(0), 100 * np.abs(land).max(), "start", 100 * np.abs(start).max())
    assert np.linalg.norm(land, axis=1).max() < 0.03 and np.median(np.linalg.norm(land, axis=1)) < 0.012
    assert np.abs(start).max() < 0.03
    for x, y in zip(L, true):  # the side angle, where the ball was first seen (up to a few pictures after it left)
        at = LB.path(y[1], y[2], [x["t0"] - y[0]])[0]
        assert abs(x["side_deg"] - np.degrees(np.arctan2(at[0] - ready[0], ready[1] - at[1]))) < 2
    q = LB.person(L, ready)
    to = np.array([y[4][:2] for y in true])
    assert q["enough"] and abs(q["aim_sd_m"] - np.sqrt(to.var(0, ddof=1).mean())) < 0.01
    assert q["person"]["aim_sd"][0] < q["aim_sd_m"] < q["person"]["aim_sd"][1]
    assert abs(q["check"]["gravity_off_m_s2"]) < 0.5


def test_the_numbers_go_straight_into_the_sim(rig):
    from dataclasses import replace
    from fr3.rally.sim import Person
    cams, ready = rig
    q = LB.person(LB.measure(*seen(cams, [x[:4] for x in throws(ready, 8)]), cams, ready), ready)
    assert not q["enough"] and q["used"] == 8
    replace(Person(), **q["person"])


def test_a_spinning_ball_shows_a_bend_and_a_still_or_returning_ball_is_no_lob(rig):
    cams, ready = rig
    one = [x[:4] for x in throws(ready, 4, side=1.0, up=(0.45, 0.55))]
    bend = [x["bend_m_s2"] for x in LB.measure(*seen(cams, one, px=0.5, extra=np.array([1.0, 0, 0])), cams, ready)]
    assert len(bend) == 4 and np.median(bend) > 0.6
    back = [(s, np.array([0.5, -0.2, 0.45]), np.array([0.0, -1.3, 2.4]), 0.5) for s, *_ in one]
    assert LB.measure(*seen(cams, back), cams, ready) == []
    assert LB.measure(*seen(cams, [(1.0, np.array([0.5, -0.9, 0.4]), np.zeros(3), 0.0)]), cams, ready) == []


def test_the_whole_recorder_on_drawn_pictures(tmp_path):
    true, L, q, info, folder = LB.drawn(2, tmp_path / "run")
    assert info["counted_live"] == 2 and len(L) == 2 and info["not_packed"] == [0, 0]
    for (s, p, v, T), x in zip(true, L):
        assert np.abs(LB.path(x["from_m"], x["v_m_s"], [s - x["t0"]])[0] - p).max() < 0.005
    import cv2
    import json
    row = json.loads((folder / "elp-a.jsonl").read_text().splitlines()[5])  # a kept picture opens again
    with open(folder / "elp-a.bin", "rb") as f:
        f.seek(row["at"])
        assert cv2.imdecode(np.frombuffer(f.read(row["size"]), np.uint8), 1).shape == (720, 1280, 3)


def test_a_frozen_camera_ends_the_recording_and_keeps_the_lobs_so_far(tmp_path):
    true, L, q, info, folder = LB.drawn(4, tmp_path / "run", freeze=1.6)
    assert info["why"] == "Camera B stopped sending pictures" and info["seconds"] < 5 and len(L) == 1


def test_it_cannot_move_the_arm():
    src = Path(LB.__file__).read_text()
    assert not re.search(r"\bClient\b|ServoJ|MoveJ|StartJOG|set_target|rpc_proxy|move_home", src)


def test_too_dark_climbs_to_the_longest_exposure():
    class Cam:
        e = 0
        def latest(self):
            return 0.0, np.full((4, 4, 3), self.e * 0.05, np.float32)
    cams, at = [Cam(), Cam()], {}
    LB.brightness.__defaults__ = (0.0,)
    def set_(uid, e):
        at[uid] = e
        cams[uid].e = e * (2 if uid else 0.5)
    got = LB.light(cams, {"elp-a": 0, "elp-b": 1}, set_)
    assert got["elp-a"][0] == LB.LADDER[-1] and got["elp-a"][1] < LB.LIGHT and got["elp-b"][0] == 448
    LB.brightness.__defaults__ = (0.35,)
