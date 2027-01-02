"""fr3.cams.ball on drawn pictures, with the real calibration of Camera A: no camera, no arm."""
import cv2
import numpy as np
import pytest

from fr3.balance.env import home_for
from fr3.cams import ball as B

CAL = B.CALIB / "20261205-041630.json"


@pytest.fixture(scope="module")
def paddle():
    return B.Paddle(CAL)


def picture(paddle, q, xy, ring=True, light=1.0):
    """A dim room, the ball resting on the face at `xy` (m), and an orange-red arm ring nearby."""
    img = np.full((B.H, B.W, 3), (40, 45, 50), np.uint8)
    cv2.fillPoly(img, [np.round(paddle.outline(q, 0.0)).astype(np.int32)], (40, 60, 30))  # the green face
    F = paddle.geo.face_T(q)
    c = (F @ [xy[0], xy[1], B.BALL_R, 1.0])[:3]
    u, v = paddle.project(c)[0]
    edge = paddle.project(c + B.BALL_R * paddle.T_bc[:3, 0])[0]  # a point one radius away, across the view
    r = float(np.hypot(*(edge - [u, v])))
    big = np.zeros((B.H * 8, B.W * 8, 3), np.uint8)
    cv2.circle(big, (round(u * 8 + 3.5), round(v * 8 + 3.5)), round(r * 8), (int(30 * light), int(120 * light), int(250 * light)), -1)
    if ring:  # a ring of the same orange, off the paddle
        x0, y0 = np.round(paddle.outline(q).min(0)).astype(int)
        cv2.rectangle(big, ((x0 - 40) * 8, (y0 - 10) * 8), ((x0 - 22) * 8, (y0 + 8) * 8), (30, 110, 240), -1)
    small = cv2.resize(big, (B.W, B.H), interpolation=cv2.INTER_AREA)
    m = small.any(2)
    img[m] = small[m]
    return cv2.GaussianBlur(img, (3, 3), 0), c, r


def test_the_paddle_at_balance_home_is_in_view_and_the_ball_small(paddle):
    q = home_for(-90.0)
    poly = paddle.outline(q)
    assert (poly >= 0).all() and (poly[:, 0] < B.W).all() and (poly[:, 1] < B.H).all()
    _, _, r = picture(paddle, q, (0, 0))
    assert 5 < r < 15  # 40 mm from 2 m: far smaller than the SO-101's 14-24 px


def test_line_of_sight_meets_the_face_where_the_ball_is(paddle):
    q = home_for(-90.0)
    for xy in [(0, 0), (0.05, -0.03), (-0.06, 0.04)]:
        F = paddle.geo.face_T(q)
        c = (F @ [xy[0], xy[1], B.BALL_R, 1.0])[:3]
        b = paddle.to_base(paddle.project(c)[0], q)
        assert np.linalg.norm(b - c) < 1e-4
        assert np.allclose(paddle.on_face(b, q)[:2], xy, atol=1e-4)


@pytest.mark.parametrize("xy", [(0.0, 0.0), (0.04, -0.03), (-0.05, 0.05)])
def test_tracker_finds_the_ball_and_not_the_ring(paddle, xy):
    q = home_for(-90.0)
    img, c, _ = picture(paddle, q, xy)
    tr = B.Tracker(paddle)
    res = tr.step(img, q)
    assert res["px"] is not None and res["mode"] == "search"
    assert np.linalg.norm(np.array(res["face"][:2]) - xy) < 0.006  # within 6 mm on the paddle
    res = tr.step(img, q)  # then it follows in its window
    assert res["mode"] == "window" and res["px"] is not None


def test_a_ball_off_the_paddle_is_not_reported(paddle):
    q = home_for(-90.0)
    img, _, _ = picture(paddle, q, (0.0, 0.25), ring=False)  # 25 cm away, in the plane
    assert B.Tracker(paddle).step(img, q)["px"] is None


def test_camera_a_is_found_in_whatever_port_it_is(monkeypatch, tmp_path):
    """2026-12-16: the old port's id was fixed here: no pictures, and a calibration from before the camera was moved."""
    import json

    from fr3.cams import ball as B
    from fr3.cams import stereo_calib as S
    monkeypatch.setattr(S, "present_uids", lambda: {"elp-a": "0x121000032e45234"})
    assert B.cam_uid() == "0x121000032e45234"
    for name, uid, ok in (("1-elp-a", "0x21000032e45234", True), ("2-elp-a", "0x121000032e45234", True),
                          ("3-elp-a", "0x121000032e45234", False), ("4-elp-b", "0x24100032e45234", True)):
        (tmp_path / f"{name}.json").write_text(json.dumps({"kind": "real", "pictures": str(tmp_path), "result": {"pass": ok}, "settings": {"camera_id": uid}}))
    monkeypatch.setattr(B, "CALIB", tmp_path)
    assert B.newest_calibration().name == "2-elp-a.json"
