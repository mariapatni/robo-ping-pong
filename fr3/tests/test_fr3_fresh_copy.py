"""Someone else's copy of the repo: our calibrations must not count there, and their cameras are found in any USB port."""

import json

import pytest

from fr3.cams import ball, ball_agree, flight
from fr3.cams import calibrate as C
from fr3.cams import stereo_calib as S
from fr3.dash import hardware, paths, realcal, realrun

UIDS = {"elp-a": "0x121000032e45234", "elp-b": "0x24100032e45234"}


def put(folder, session, pictures):
    for lab, uid in UIDS.items():
        (folder / f"{session}-{lab}.json").write_text(json.dumps({
            "kind": "real", "session": session, "pictures": str(pictures), "settings": {"camera": lab, "camera_id": uid},
            "stereo": {"session": session},
            "result": {"pass": True, "px": 0.5, "mm": 1.0, "camera_in_base": {"position_m": [1, 1, 1], "quat_xyzw": [0, 0, 0, 1]}}}))


def found():
    """What every reader of the real calibrations answers: session or file, None when there is none."""
    def ask(f):
        try:
            return f()
        except FileNotFoundError:
            return None
    return [realrun.stereo_calibration(), realrun.real_calibration(), ask(lambda: flight.newest_calibration(UIDS["elp-a"])),
            S.known_cameras(UIDS) or None, C.last_camera()[1], realcal.newest() or None]


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "CALIBRATION", tmp_path)
    for m in (ball, flight):
        monkeypatch.setattr(m, "CALIB", tmp_path)
    return tmp_path


def test_a_calibration_from_another_computer_is_never_used(folder):
    put(folder, "20270101-000000", folder / "not-here")
    assert found() == [None] * 6
    with pytest.raises(FileNotFoundError, match="this computer"):  # fr3.bounce.real starts with this
        ball_agree.newest_stereo()


def test_their_own_calibration_is_used_even_beside_a_newer_one_of_ours(folder):
    put(folder, "20270101-000000", folder / "not-here")
    put(folder, "20260101-000000", folder)
    got = found()
    assert None not in got and got[0] == "20260101-000000" and "20270101" not in str(got)


def test_without_the_dashboard_the_cameras_are_looked_up_on_usb(monkeypatch):
    def down(*a, **k):
        raise OSError("no dashboard")
    monkeypatch.setattr(S.urllib.request, "urlopen", down)
    monkeypatch.setattr(hardware, "_sh", lambda *a, **k: b"")
    bus = [{"uid": u, "vendor": 0x32E4, "product": 0x5234} for u in UIDS.values()]
    monkeypatch.setattr(hardware, "usb_devices", lambda plist: bus)
    assert S.present_uids() == UIDS
    bus.clear()
    assert S.present_uids() == {}  # none plugged in is none, not our old ports
