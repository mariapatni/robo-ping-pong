"""The dashboard's real calibration: which program, how far it is, what it said, and that it refuses to start unsafely."""

import sys
import time

import pytest

from fr3.dash import realcal as R

STEREO_LOG = """cameras: {'elp-a': '0x21000032e45234', 'elp-b': '0x124100032e45234'}
plan: ['elp-b'] unknown: the find poses come first
find: ['elp-b'] not known yet; 9 find poses
  p01-w0: elp-a: tag 8 36 px; elp-b: tag 8 44 px
look: 24 poses planned (2 candidates seen by both); tag 8 expected in {'elp-a': 13, 'elp-b': 13}
  p02-w0: elp-a: tag 8 41 px; elp-b: no tag
  p07-w180: elp-a: tag 9 30 px; elp-b: tag 9 29 px
look: elp-a re-solved on 20 (worst 3.0 px, moved 1 cm)
elp-a: joint held out 0.56 px / 0.7 mm (PASS); alone 0.58 px / 0.8 mm; f 1051 px
elp-b: joint held out 0.44 px / 0.6 mm (PASS); alone 0.46 px / 0.6 mm; f 1063 px
agreement joint held_out: 10 sightings; ray gap median 0.2 mm (worst 1.1); crossing vs arm 0.6 mm
PASS: both cameras agree (held-out ray gap limit 5 mm)""".splitlines()

ONE_LOG = """look: 14 poses planned; expected: tag 8 in 14
  view-08.jpg (wrist 0): tag 8 41 px
  view-09.jpg (wrist 180): tag 9 33 px
look: 10 poses planned; expected: tag 8 in 10
  view-10.jpg (wrist 0): tag 8 43 px
PASS: held out 0.95 px, 1.5 mm (worst 3.7)""".splitlines()


def test_progress_two_cameras():
    p = R.progress(STEREO_LOG[:6])
    assert (p["poses_done"], p["poses_total"], p["phase"]) == (2, 33, "photographing the tags")
    p = R.progress(STEREO_LOG)
    assert p["verdict"].startswith("PASS") and p["phase"] == "solving"
    assert p["cameras"]["elp-b"] == {"px": 0.44, "mm": 0.6, "pass": True} and p["cameras"]["gap_mm"] == 0.2


def test_progress_one_camera_counts_only_the_first_plan():
    p = R.progress(ONE_LOG)
    assert p["poses_total"] == 14 and p["pictures"] == 3 and p["verdict"].startswith("PASS")


def test_command_picks_the_program():
    two = R.command({"elp-a": "0x21000032e45234", "elp-b": "0x124100032e45234"}, find=False)
    assert "fr3.cams.stereo_calib" in two and "--find" not in two and two[-4:] == ["--go", "--confirm", "at the e-stop", "--quiet"]
    one = R.command({"elp-b": "0x124100032e45234"}, find=True)
    assert "fr3.cams.calibrate" in one and one[one.index("--cam") + 1] == "0x124100032e45234" and "--find" in one
    with pytest.raises(PermissionError):
        R.command({}, find=False)


def fake_cal(monkeypatch, tmp_path, script, busy=False):
    monkeypatch.setattr(R, "LOGS", tmp_path)
    monkeypatch.setattr(R, "command", lambda cams, find: [sys.executable, "-c", script])
    ended = []
    c = R.RealCal(busy=lambda: busy, on_end=lambda: ended.append(1), find=lambda: [], stop_stream=lambda: False)
    return c, ended


def test_runs_reports_and_gives_the_stream_back(monkeypatch, tmp_path):
    c, ended = fake_cal(monkeypatch, tmp_path, "print('  p01-w0: elp-a: tag 8 36 px'); print('PASS: both cameras agree')")
    c.start({"elp-a": "x"})
    for _ in range(200):
        if c.last:
            break
        time.sleep(0.02)
    assert c.last["pass"] and c.last["why"].startswith("PASS") and ended == [1]
    assert c.state()["running"] is None


def test_refuses_while_a_policy_runs(monkeypatch, tmp_path):
    c, _ = fake_cal(monkeypatch, tmp_path, "pass", busy=True)
    with pytest.raises(PermissionError):
        c.start({"elp-a": "x"})


def test_refuses_a_second_one(monkeypatch, tmp_path):
    c, _ = fake_cal(monkeypatch, tmp_path, "import time; time.sleep(5)")
    c.start({"elp-a": "x"})
    try:
        with pytest.raises(PermissionError):
            c.start({"elp-a": "x"})
    finally:
        c.proc.kill()


def test_newest_reads_each_camera(tmp_path):
    import json
    for name, cam, ok in (("20261207-222126-elp-b.json", "elp-b", True), ("20261206-222120-elp-b.json", "elp-b", False),
                          ("20261207-222126-elp-a.json", "elp-a", True)):
        (tmp_path / name).write_text(json.dumps({"kind": "real", "pictures": str(tmp_path), "made": "2026-12-07 22:31", "settings": {"camera": cam},
                                                 "result": {"pass": ok, "px": 0.4, "mm": 0.6, "camera_in_base": {}}}))
    n = R.newest(tmp_path)
    assert set(n) == {"elp-a", "elp-b"} and n["elp-b"]["file"].startswith("20261207") and n["elp-b"]["pass"]
