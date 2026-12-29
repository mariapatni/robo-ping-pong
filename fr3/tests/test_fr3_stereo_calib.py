"""Two-camera calibration helpers: lines of sight, their gap, the pixel-space fuse, and the ball comparison."""
import numpy as np

from fr3.cams import stereo_calib as S
from fr3.dash import calib


def _cam(eye, look=(0.5, 0.0, 0.1)):
    eye, look = np.array(eye, float), np.array(look, float)
    z = (look - eye) / np.linalg.norm(look - eye)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    T = np.eye(4); T[:3, :3] = np.stack([x, np.cross(z, x), z], 1); T[:3, 3] = eye
    return T, np.array([1050.0, 640, 360, 0, 0])


def _px(cam, p):
    T, L = cam
    return S.C.project(L, (calib.inv(T) @ np.r_[p, 1])[None, :3])[0]


def test_two_true_cameras_meet_at_the_point():
    a, b, p = _cam([1.6, 0.9, 1.1]), _cam([0.4, -1.5, 1.0]), np.array([0.55, 0.05, 0.02])
    gap, mid = S.ray_gap(S.ray(*a, _px(a, p)), S.ray(*b, _px(b, p)))
    assert gap < 1e-6 and np.linalg.norm(mid - p) < 1e-6
    q, miss = S.fuse([a, b], [_px(a, p), _px(b, p)])
    assert np.linalg.norm(q - p) < 1e-6 and miss.max() < 1e-4


def test_a_moved_camera_shows_as_a_ray_gap():
    a, b, p = _cam([1.6, 0.9, 1.1]), _cam([0.4, -1.5, 1.0]), np.array([0.55, 0.05, 0.02])
    moved = (calib.se3([0, 0, 0.01], [0, 0, 0]) @ b[0], b[1])  # Camera B is 10 mm higher than its calibration says
    gap, _ = S.ray_gap(S.ray(*a, _px(a, p)), S.ray(*b, _px(moved, p)))
    assert 3 < gap * 1e3 < 12


def test_centre_is_the_diagonals_crossing():
    sq = np.array([[0, 0], [10, 0], [12, 9], [-1, 11]], float)
    c = S._centre(sq)
    d1, d2 = sq[2] - sq[0], sq[3] - sq[1]
    cr = lambda u, v: u[0] * v[1] - u[1] * v[0]
    assert abs(cr(d1, c - sq[0])) < 1e-9 and abs(cr(d2, c - sq[1])) < 1e-9


def test_ball_alone_on_table_and_by_size():
    from fr3.cams import ball_agree as B
    a, p = _cam([1.6, 0.9, 1.1]), np.array([0.55, 0.05, 0.02])
    uv = _px(a, p)
    r = a[1][0] * 0.02 / (calib.inv(a[0]) @ np.r_[p, 1])[2]
    out = B.alone(*a, np.r_[uv, r], 0.0)
    assert np.linalg.norm(np.array(out["on_table_m"]) - p) < 1e-6
    assert np.linalg.norm(np.array(out["by_size_m"]) - p) < 1e-6
