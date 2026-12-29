"""The lens maths and the two-tag solve in fr3.cams.calibrate, on made-up corners (no sim, no camera)."""
import pytest
import numpy as np

from fr3.cams import calibrate as C
from fr3.dash import calib


def test_undistort_inverts_project():
    lens = np.array([1040.0, 650.0, 350.0, -0.12, 0.0])
    p = np.array([[0.2, -0.1, 1.0], [-0.3, 0.2, 1.2], [0.0, 0.0, 0.9]])
    px = C.project(lens, p)
    flat = C.project(np.r_[lens[:3], 0, 0], p)
    assert np.abs(C.undistort(lens, px) - flat).max() < 0.01


def test_mount_turn_moves_tag_8_where_the_real_one_was_found():
    # 2026-12-05, calibration 20261205-001014 solved tag 8 at (-25.7, -0.8, 48.7) mm, face along -x of the flange
    assert np.linalg.norm(C.T_FM_CAD[:3, 3] * 1000 - [-25.7, -0.8, 48.7]) < 4.0
    assert C.T_FM_CAD[:3, 2] @ np.array([-1.0, 0, 0]) > 0.99
    assert abs(C.CAD_GAP_MM - 65.8) < 0.5


def test_solve_finds_camera_both_tags_and_lens():
    rng = np.random.default_rng(1)
    truth_lens = np.array([1060.0, 645.0, 355.0, -0.08, 0.0])
    T_f = C.T_FM_CAD @ calib.se3([0.0004, -0.0003, 0.0002], np.radians([0.2, -0.3, 0.1]))
    T_b = T_f @ C.BACK_REL_CAD @ calib.se3([0.001, 0.0, -0.001], np.radians([0.5, 0.0, -0.5]))
    marks = {C.FRONT: T_f, C.BACK: T_b}
    eye, look = np.array([-0.4, -0.9, 0.4]), np.array([0.1, -0.15, 0.35])
    z = (look - eye) / np.linalg.norm(look - eye)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    T_bc = np.eye(4); T_bc[:3, :3] = np.stack([x, np.cross(z, x), z], 1); T_bc[:3, 3] = eye
    K = np.array([[1060, 0, 640], [0, 1060, 360], [0, 0, 1.0]])
    views, tries = [], 0
    while len(views) < 20 and tries < 20000:
        tries += 1
        T = calib.se3(look + rng.uniform(-0.15, 0.15, 3), rng.normal(0, 1.2, 3))
        obs = {}
        for mid, Tm in marks.items():
            size = C.MARKERS[mid]["size"]
            if calib.visible(K, size, T_bc, Tm, T, C.W, C.H, 55, 35):
                pc = calib.to_camera(T_bc, T, Tm, calib.corners(size))
                obs[mid] = C.project(truth_lens, pc) + rng.normal(0, 0.2, (4, 2))
        if obs:
            views.append((None, T, obs, f"v{len(views)}"))
    assert sum(C.BACK in v[2] for v in views) >= 3
    sol = C.solve(views, np.array([C.F_GUESS, C.W / 2, C.H / 2, 0, 0]))
    assert sol["fit_px"] < 0.5
    assert np.linalg.norm(sol["T_bc"][:3, 3] - eye) < 0.01
    assert abs(sol["lens"][0] / truth_lens[0] - 1) < 0.01
    assert np.linalg.norm(sol["T_bm"][:3, 3] - T_b[:3, 3]) < 0.003


def test_edge_refinement_beats_rounded_corners():
    import cv2
    rng = np.random.default_rng(3)
    true = np.array([[300.3, 200.7], [361.9, 207.2], [355.1, 268.4], [293.6, 261.8]])  # pixel-centre +0.5 convention
    big = np.full((480 * 8, 640 * 8), 230, np.uint8)
    cv2.fillPoly(big, [np.round((8 * true - 0.5) * 16).astype(np.int32)], 30, cv2.LINE_AA, 4)  # subpixel drawing
    img = cv2.resize(cv2.GaussianBlur(big, (0, 0), 6), (640, 480), interpolation=cv2.INTER_AREA).astype(np.float32)
    img = np.clip(img + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)
    rough = np.round(true + rng.uniform(-0.8, 0.8, true.shape))
    fine = C.refine_corners(img, rough)
    assert np.abs(fine - true).max() < 0.25
    assert np.abs(fine - true).mean() < np.abs(rough - true).mean() / 2


def test_the_planner_never_plans_what_the_keep_out_guard_would_stop():
    """2026-12-15, real arm: a planned way came within 30 mm of the table and the guard ended the calibration."""
    from fr3.cams import calibrate as C
    from fr3.comms.guard import Guard
    p, g = C.Planner(0), Guard()
    home = np.radians((0.0, -110.0, -115.0, 45.0, 90.0, 90.0))
    p.begin(home)
    g.begin(np.degrees(home))
    rng, passed = np.random.default_rng(1), 0
    for _ in range(400):
        q = home + rng.uniform(-0.9, 0.9, 6)
        if p.way_clear(home, q):
            passed += 1
            assert not g.segment_why(np.degrees(home), np.degrees(q))
    assert passed > 5


class _SilentThenOk:
    """An AvCam stand-in: the first one opened for elp-b sends nothing; every other sends pictures at once."""
    opened, stopped = [], []

    def __init__(self, cam, w, h, rate, label=None):
        self.w, self.h, self.rate, self.label, self.events = w, h, rate, label, [{"what": "avcap: opened"}]
        n = len([o for o in self.opened if o == label])
        self.recv = [] if (label == "elp-b" and (n == 0 or self.silent_always)) else list(range(40))
        self.opened.append(label)

    silent_always = False

    def start(self):
        return self

    def stop(self):
        self.stopped.append(self.label)


def test_a_silent_camera_is_opened_once_more_and_else_closed(monkeypatch):
    """2026-12-20: Camera B sent nothing on its first open; the calibration stopped and left the helper holding it.
    Now: opened once more, and when it stays silent every camera is closed before the error."""
    from fr3.cams import avcam
    from fr3.cams import calibrate as C
    monkeypatch.setattr(avcam, "AvCam", _SilentThenOk)
    _SilentThenOk.opened, _SilentThenOk.stopped = [], []
    cams = {lab: _SilentThenOk("id:x", 1, 1, 80, label=lab) for lab in ("elp-a", "elp-b")}
    C.wait_for_pictures(cams, {"elp-a": "a", "elp-b": "b"}, first_s=0.1, again_s=0.1)
    assert _SilentThenOk.opened == ["elp-a", "elp-b", "elp-b"] and _SilentThenOk.stopped == ["elp-b"]

    _SilentThenOk.opened, _SilentThenOk.stopped, _SilentThenOk.silent_always = [], [], True
    try:
        cams = {lab: _SilentThenOk("id:x", 1, 1, 80, label=lab) for lab in ("elp-a", "elp-b")}
        with pytest.raises(RuntimeError, match="Camera B"):
            C.wait_for_pictures(cams, {"elp-a": "a", "elp-b": "b"}, first_s=0.1, again_s=0.1)
    finally:
        _SilentThenOk.silent_always = False

    from fr3.cams import stereo_calib as S
    rig = object.__new__(S.RealRig2)  # the both-cameras rig: on failure it closes every camera it opened
    rig.uids, rig.labels, rig.cams = {"elp-a": "a", "elp-b": "b"}, ["elp-a", "elp-b"], {}
    _SilentThenOk.opened, _SilentThenOk.stopped = [], []

    def silent(cams, uids):
        raise RuntimeError("no pictures from Camera B")
    monkeypatch.setattr(C, "wait_for_pictures", silent)
    with pytest.raises(RuntimeError):
        rig.open_camera()
    assert sorted(_SilentThenOk.stopped) == ["elp-a", "elp-b"] and rig.cams == {}
