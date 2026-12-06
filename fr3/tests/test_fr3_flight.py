"""The in-flight ball tracker (fr3/cams/flight.py) on drawn pictures: no camera, no arm."""

import numpy as np

from fr3.cams import flight


def test_one_camera_rests_then_flies():
    r = flight.test(cams=1)
    assert r["found_pct"] > 95
    assert r["rest_err_mm"] < 5  # the paddle plane gives depth
    assert r["flying_frames"] > 10  # it noticed the toss
    assert max(r["flight_rms_mm"]) < 30  # depth from size and fall: centimetres, as the sim assumes


def test_two_cameras_triangulate_to_millimetres():
    r = flight.test(cams=2)
    assert r["flying_frames"] > 10
    assert max(r["flight_rms_mm"]) < 3


def test_fast_enough_for_every_frame():
    assert flight.test(cams=2)["ms_median"] < 5  # 85 fps leaves 11.8 ms


def test_triangulate_two_rays():
    p = np.array([0.6, -0.1, 0.5])
    rays = []
    for o in (np.array([1.3, 0.9, 1.1]), np.array([-0.3, 0.5, 1.1])):
        d = p - o
        rays.append((o, d / np.linalg.norm(d)))
    assert np.allclose(flight.triangulate(rays), p, atol=1e-9)


def _held_out():
    import json
    from pathlib import Path
    f = Path(__file__).resolve().parents[2] / "out/fr3/eye/rig/labels.json"
    if not (f.exists() and flight.MODEL.exists()):
        return None
    by = {}
    for r in json.loads(f.read_text()):
        if r["kind"] != "doubt" and r["session"] != "pool":
            by.setdefault(r["session"], []).append(r)
    test = []
    for rs in by.values():
        rs.sort(key=lambda r: r["file"])
        test += rs if rs[0]["light"] == "lamps-no-ball" else rs[int(0.85 * len(rs)):]
    return test


def test_network_finds_the_real_ball_and_invents_none():
    """On recorded frames it never trained on (needs the model and the recordings in out/: skipped elsewhere)."""
    import math
    import cv2
    import pytest
    test = _held_out()
    if test is None:
        pytest.skip("no model or recordings on this machine")
    f = flight.NetFinder()
    hit = pos = false = neg = 0
    for r in test[::3]:
        z = f.search(cv2.imread(r["file"]))
        if r["ball"]:
            pos += 1
            hit += bool(z and math.hypot(z[0] - r["ball"][0], z[1] - r["ball"][1]) < max(10, 0.8 * r["ball"][2]))
        else:
            neg += 1
            false += z is not None
    assert hit / pos > 0.85
    assert false / max(neg, 1) < 0.03
