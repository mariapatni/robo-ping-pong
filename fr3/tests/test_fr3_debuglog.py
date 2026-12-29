"""fr3.balance.debuglog on drawn pictures and saved files: no camera, no arm."""
import json
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from fr3.balance import debuglog as D
from fr3.balance.env import home_for
from fr3.cams import ball as B
from fr3.cams import calibrate as C
from fr3.dash import calib
from fr3.tests.test_fr3_ball import CAL, picture

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "so101"))


@pytest.fixture(scope="module")
def paddle():
    return B.Paddle(CAL)


@pytest.fixture(scope="module")
def marks(paddle):
    return D.load_marks(paddle.file)


def tag_px(paddle, marks, q, tid):
    """Where the calibration says the tag's four corners are in the picture, at joints q."""
    m = marks[tid]
    T_cm = paddle.T_cb @ paddle.geo.face_T(q) @ np.linalg.inv(paddle.geo.face) @ m["T_ft"]
    return C.project(paddle.lens, calib.corners(m["size"]) @ T_cm[:3, :3].T + T_cm[:3, 3])


def draw_tag(paddle, marks, img, q, tid, S=8):
    """The real STag HD21 pattern (so101's generator, checked against the detector) drawn where the tag is."""
    from sim.fiducials import BORDER, marker
    dst = tag_px(paddle, marks, q, tid)
    n = 800
    mk = marker(tid, hd=21, size=n)
    b = n * BORDER / (1 + 2 * BORDER)
    src = np.array([[b, b], [n - b, b], [n - b, n - b], [b, n - b]], np.float32)  # detect()'s corner order
    x0, y0 = np.floor(dst.min(0)).astype(int) - 30
    x1, y1 = np.ceil(dst.max(0)).astype(int) + 30
    Hm = cv2.getPerspectiveTransform(src - 0.5, ((dst - [x0, y0]) * S).astype(np.float32) - 0.5)
    size = ((x1 - x0) * S, (y1 - y0) * S)
    big = cv2.warpPerspective(mk, Hm, size, flags=cv2.INTER_LINEAR, borderValue=0)
    alpha = cv2.warpPerspective(np.full_like(mk, 255), Hm, size, flags=cv2.INTER_LINEAR)
    sm = cv2.resize(big, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA).astype(float)[..., None]
    a = cv2.resize(alpha, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA).astype(float)[..., None] / 255
    img = img.copy()
    img[y0:y1, x0:x1] = (a * (0.85 * sm + 20) + (1 - a) * img[y0:y1, x0:x1]).astype(np.uint8)
    return img


def q_facing(tid):
    """Balance 3's home shows tag 8 (hitting side) to Camera A; the wrist turned 180 deg shows tag 9 (lid)."""
    q = home_for(-90.0).copy()
    if tid == 9:
        q[5] = np.radians(-90.0)
    return q


def fake_res(paddle, q, img, tr=None):
    return (tr or B.Tracker(paddle)).step(img, q)


# -- the files --------------------------------------------------------------------------------------------------

def test_recorder_writes_consistent_files(paddle, tmp_path):
    q = home_for(-90.0)
    xy = (0.03, -0.02)
    img, _, _ = picture(paddle, q, xy)
    img = draw_tag(paddle, D.load_marks(paddle.file), img, q, 8)
    tr = B.Tracker(paddle)
    rec = D.Recorder(tmp_path / "run", paddle, home_rad=q, tag_period=0.0)
    for i in range(40):
        res = tr.step(img, q)
        rec.frame(i, 1000.0 + i / 80, img, q, res)
        if i % 4 == 3:
            goal = q.copy()
            goal[3] += np.radians(1.0)
            rec.beat(i * 0.0125, i // 4, None, q, goal, goal, 0.002)
        time.sleep(0.002)
    s = rec.close()
    d = tmp_path / "run"
    frames = [json.loads(l) for l in (d / "frames.jsonl").read_text().splitlines()]
    assert frames[0]["kind"] == "start" and frames[0]["calibration"] == CAL.name
    frames = frames[1:]
    beats = [json.loads(l) for l in (d / "beats.jsonl").read_text().splitlines()]
    tags = [json.loads(l) for l in (d / "tags.jsonl").read_text().splitlines()]
    assert [f["i"] for f in frames] == list(range(40))
    assert all(f["px"] is not None for f in frames)
    assert np.allclose(np.array([f["ball_face_fk_mm"][:2] for f in frames]), np.array(xy) * 1e3, atol=6)
    assert len(beats) == 10 and [b["k"] for b in beats] == list(range(10))
    assert all(b["i"] == 4 * b["k"] + 3 for b in beats)  # the newest frame is the beat's input
    assert all(b["goal_tilt_deg"] == [1.0, 0.0] and b["q_tilt_deg"] == [0.0, 0.0] for b in beats)
    assert all(b["think_ms"] == 2.0 for b in beats)
    for b in beats:
        pic = cv2.imread(str(d / "pictures" / b["picture"]))
        assert pic.shape == (B.H, B.W, 3)
        assert np.abs(pic.astype(int) - img.astype(int)).mean() < 3  # the raw frame, no overlay
    assert s["frames"] == 40 and s["beats"] == 10 and s["pictures"] == 10 and s["pictures_dropped"] == 0
    assert s["found_pct"] == 100.0 and s["find_ms_median"] > 0
    assert tags and s["tag_looks"] == len(tags)
    seen = [t for line in tags for t in line["tags"]]
    assert seen and all(t["id"] == 8 and t["side"] == "hitting" for t in seen)
    assert all(t["corners"] == "mixed" and t["diff_across_ray_mm"] < 3 and t["refined"]["diff_mm"] < 5 for t in seen)
    assert json.loads((d / "summary.json").read_text())["beats"] == 10


def test_frame_hook_never_makes_the_loop_wait(paddle, tmp_path):
    q = home_for(-90.0)
    img, _, _ = picture(paddle, q, (0.0, 0.0))
    res = B.Tracker(paddle).step(img, q)
    rec = D.Recorder(tmp_path / "run", paddle, home_rad=q, tag_period=0.0)
    rec.frame(0, 0.0, img, q, res)  # first call warms up
    t0 = time.perf_counter()
    for i in range(1, 501):
        rec.frame(i, i / 80, img, q, res)
    caller = time.perf_counter() - t0
    s = rec.close()
    assert caller < 0.050, f"{1e3 * caller:.1f} ms for 500 frames"
    assert s["frames"] == 501 and s["lines_dropped"] == 0
    assert len((tmp_path / "run" / "frames.jsonl").read_text().splitlines()) == 502


def test_full_picture_queue_drops_pictures_and_never_blocks(paddle, tmp_path, monkeypatch):
    q = home_for(-90.0)
    img, _, _ = picture(paddle, q, (0.0, 0.0))
    gate = threading.Event()
    real_encode = cv2.imencode

    def slow_encode(*a, **k):  # the disk stalls until the test lets it go
        gate.wait(10)
        return real_encode(*a, **k)
    monkeypatch.setattr(D.cv2, "imencode", slow_encode)
    rec = D.Recorder(tmp_path / "run", paddle, home_rad=q, tags=False, picture_queue=3)
    worst = 0.0
    for k in range(50):
        rec.frame(k, k / 20, img, q, None)
        t0 = time.perf_counter()
        rec.beat(k / 20, k, k, q, q, None, None)
        worst = max(worst, time.perf_counter() - t0)
    gate.set()
    s = rec.close()
    assert worst < 0.010
    assert s["pictures_dropped"] > 40 and s["pictures"] + s["pictures_dropped"] == 50
    beats = [json.loads(l) for l in (tmp_path / "run" / "beats.jsonl").read_text().splitlines()]
    assert len(beats) == 50
    named = [b["picture"] for b in beats if b["picture"]]
    assert len(named) == s["pictures"] and all((tmp_path / "run" / "pictures" / n).exists() for n in named)
    assert sum(1 for b in beats if b["px"] is None) == 50  # no tracker result was given


# -- the tags --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("tid,side", [(8, "hitting"), (9, "lid")])
def test_tag_geometry_is_exact_on_perfect_corners(paddle, marks, tid, side):
    q = q_facing(tid)
    xy = (0.04, -0.03)
    F = paddle.geo.face_T(q)
    ball = (F @ [xy[0], xy[1], B.BALL_R, 1.0])[:3]
    v = D.tag_view(paddle, marks, tid, tag_px(paddle, marks, q, tid), q, paddle.project(ball)[0])
    assert v["side"] == side
    assert v["diff_mm"] < 0.5 and v["normal_diff_deg"] < 0.05
    assert np.allclose(v["centre_tag_mm"], 1e3 * F[:3, 3], atol=0.5)
    assert np.allclose(v["ball_tag_face_mm"], [40, -30, 20], atol=0.5)
    assert np.allclose(v["ball_fk_face_mm"], [40, -30, 20], atol=0.5)


@pytest.mark.parametrize("tid,side", [(8, "hitting"), (9, "lid")])
def test_drawn_tag_gives_the_paddle_centre_within_a_few_mm(paddle, marks, tid, side):
    q = q_facing(tid)
    img, _, _ = picture(paddle, q, (0.03, -0.02), ring=False)
    img = draw_tag(paddle, marks, img, q, tid)
    x0, y0, x1, y1 = D.tag_box(paddle, q)
    seen = D.look_for_tags(paddle, marks, img[y0:y1, x0:x1], (x0, y0), q)
    assert [s["id"] for s in seen] == [tid] and seen[0]["side"] == side
    v = seen[0]
    assert v["refined"]["diff_mm"] < 4.0  # 0.5 mm (tag 8), 1.4 mm (tag 9) when written
    assert v["corners"] == "mixed" and v["diff_across_ray_mm"] < 2.0  # 1.0 / 0.6 mm when written
    assert abs(v["diff_along_ray_mm"]) < 20.0  # depth from STag's corners on a drawn tag: -13.8 / +7.0 mm


REAL_HOME_DEG = [0, -110, -115, 45, 90, 90]  # where the arm stood in the first recorded run


@pytest.mark.parametrize("depth", [False, True])
def test_projected_tag8_corners_put_the_centre_on_fk(paddle, marks, depth):
    """Tag 8's corners rebuilt as T_bc^-1 @ FK(q) @ T_fm, at the first real run's pose: the tag-seen centre is FK's."""
    q = np.radians(REAL_HOME_DEG)
    px = tag_px(paddle, marks, q, 8)
    v = D.tag_view(paddle, marks, 8, px, q, None, px if depth else None)
    assert v["side"] == "hitting" and v["diff_mm"] < 1.0
    assert abs(v["diff_along_ray_mm"]) < 1.0 and v["diff_across_ray_mm"] < 1.0


def test_a_tag_read_3pct_small_is_a_depth_error_not_a_sideways_one(paddle, marks):
    """What refine_corners did on the real run (every edge ~0.5 px in): ~50 mm along the line of sight, ~0 across."""
    q = np.radians(REAL_HOME_DEG)
    px = tag_px(paddle, marks, q, 8)
    small = px.mean(0) + 0.97 * (px - px.mean(0))
    v = D.tag_view(paddle, marks, 8, small, q)
    assert 40 < v["diff_along_ray_mm"] < 60 and v["diff_across_ray_mm"] < 1.0
    assert D.tag_view(paddle, marks, 8, small, q, None, px)["diff_mm"] < 1.0  # distance from the right-size corners


REAL_RUN = D.OUT / "20261206-012912-shadow"


@pytest.mark.skipif(not (REAL_RUN / "pictures").exists(), reason="the first real run's pictures are not on this machine")
def test_first_real_run_tag8_depth_comes_out_right(paddle, marks):
    """Real frames, saved (no camera): the mixed reading's depth is near FK's, the refined one's 54 mm far."""
    q = np.radians(REAL_HOME_DEG)
    x0, y0, x1, y1 = D.tag_box(paddle, q)
    seen = []
    for f in sorted((REAL_RUN / "pictures").glob("beat-*.jpg"))[::10]:
        img = cv2.imread(str(f))
        seen += [t for t in D.look_for_tags(paddle, marks, img[y0:y1, x0:x1], (x0, y0), q) if t["id"] == 8]
    assert len(seen) >= 20
    med = lambda k, f: float(np.median([t[k][f] for t in seen]))
    assert abs(med("mixed", "diff_along_ray_mm")) < 15  # 1.9 mm when written
    assert med("refined", "diff_along_ray_mm") > 40      # the bias this works around (53.8 mm)
    assert med("mixed", "diff_across_ray_mm") < 10       # 7.1 mm: a real sideways offset, the same either way


def test_a_tilted_paddle_shows_up_as_a_tag_vs_kinematics_difference(paddle, marks):
    """The arm reports home, but the racket really sits 2 deg further on j4: the tag sees the truth."""
    q_true = home_for(-90.0).copy()
    q_true[3] += np.radians(2.0)
    q_said = home_for(-90.0)
    v = D.tag_view(paddle, marks, 8, tag_px(paddle, marks, q_true, 8), q_said)
    assert 1.8 < v["normal_diff_deg"] < 2.2 and v["diff_mm"] > 3


# -- reading back -----------------------------------------------------------------------------------------------

def test_report_sheet_and_movie(paddle, tmp_path, capsys):
    q = home_for(-90.0)
    tr = B.Tracker(paddle)
    rec = D.Recorder(tmp_path / "run", paddle, home_rad=q, tags=False)
    for i in range(30):
        img, _, _ = picture(paddle, q, (0.002 * i - 0.03, 0.0))
        rec.frame(i, i / 80, img, q, tr.step(img, q))
        rec.beat(i / 20, i, i, q, q, q, 0.001)
    rec.close()
    run = tmp_path / "run"
    assert D.main([str(run), "--sheet", "--mp4", "--outline"]) == 0
    text = capsys.readouterr().out
    assert "ball found in 100.0% of frames" in text and "commanded tilt j4" in text
    sheet = cv2.imread(str(run / "sheet.jpg"))
    assert sheet is not None and sheet.shape[1] == 8 * 240
    cap = cv2.VideoCapture(str(run / "beats.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 30
    cap.release()


def test_drawn_pictures_never_go_into_the_repo_outside_out():
    with pytest.raises(SystemExit):
        D._out_ok(D.ROOT / "fr3" / "sheet.jpg")
    D._out_ok(D.ROOT / "out" / "fr3" / "balance" / "real" / "x" / "sheet.jpg")
