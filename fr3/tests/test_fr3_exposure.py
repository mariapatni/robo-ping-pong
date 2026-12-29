"""Calibration runs on auto exposure and puts every camera back as it found it, even when the run fails."""

import pytest

from fr3.cams import exposure as E


def fake(monkeypatch, start):
    cams = {uid: dict(s) for uid, s in start.items()}

    def ctl(uid, *args):
        c = cams[uid]
        if args[0] == "auto":
            c["ae_mode_name"] = "aperture priority"
        elif args[0] == "manual":
            c.update(ae_mode_name="manual", exposure_100us=int(args[1]), gain=int(args[2]))
        return dict(c)
    monkeypatch.setattr(E, "_ctl", ctl)
    return cams


A = {"ae_mode_name": "manual", "exposure_100us": 400, "gain": 190}
B = {"ae_mode_name": "aperture priority", "exposure_100us": 800, "gain": 128}


def test_auto_inside_then_restored(monkeypatch):
    cams = fake(monkeypatch, {"0x21000032e45234": A, "0x124100032e45234": B})
    uids = {"elp-a": "0x21000032e45234", "elp-b": "0x124100032e45234"}
    with E.auto_for_calibration(uids, log=lambda m: None):
        assert all(c["ae_mode_name"] != "manual" for c in cams.values())
    assert cams["0x21000032e45234"] == A
    assert cams["0x124100032e45234"] == B  # auto again, and its own gain again


def test_balance_gain_finds_the_middle(monkeypatch):
    import numpy as np
    cams = fake(monkeypatch, {"0x21000032e45234": A})
    # brightness follows the gain, as on the real ELP: 190 -> 191, 0 -> 71
    grab = lambda lab: np.full((40, 40, 3), 71 + 120 * cams["0x21000032e45234"]["gain"] / 190, np.uint8)
    got = E.balance_gain({"elp-a": "0x21000032e45234"}, grab, log=lambda m: None, wait_s=0)
    g, mean, blown = got["elp-a"]
    assert E.TARGET[0] <= mean <= E.TARGET[1] and cams["0x21000032e45234"]["gain"] == g
    assert cams["0x21000032e45234"]["ae_mode_name"] == "aperture priority"


def test_restored_when_the_run_fails(monkeypatch):
    cams = fake(monkeypatch, {"0x21000032e45234": A})
    with pytest.raises(KeyboardInterrupt):
        with E.auto_for_calibration({"elp-a": "0x21000032e45234"}, log=lambda m: None):
            raise KeyboardInterrupt
    assert cams["0x21000032e45234"] == A


def test_location():
    assert E.location("0x124100032e45234") == "0x01241000"
    assert E.location("0x21000032e45234") == "0x00210000"


def test_ladder_climbs_keeps_a_margin_and_starts_over_at_the_top():
    set_ = []
    lad = E.Ladder({"elp-a": "u"}, log=lambda m: None, set_=lambda uid, e, g: set_.append((e, g)))
    assert set_[-1] == (E.LADDER[0], E.GAIN_MAX) and not lad.settled("elp-a")
    assert lad.up("elp-a") and lad.up("elp-a")
    lad.found("elp-a")
    assert lad.chosen["elp-a"] == round(E.LADDER[2] * E.MARGIN) and set_[-1][0] == lad.chosen["elp-a"]
    lad2 = E.Ladder({"elp-b": "v"}, log=lambda m: None, set_=lambda *a: None)
    while lad2.up("elp-b"):
        pass
    assert lad2.step["elp-b"] == 0 and not lad2.settled("elp-b")


def test_lowest_keeps_the_chosen_and_restores_the_rest(monkeypatch, tmp_path):
    cams = fake(monkeypatch, {"0x21000032e45234": A, "0x124100032e45234": B})
    monkeypatch.setattr(E, "CHOSEN", tmp_path / "chosen.json")
    uids = {"elp-a": "0x21000032e45234", "elp-b": "0x124100032e45234"}
    with E.lowest_for_calibration(uids, log=lambda m: None) as lad:
        lad.up("elp-a")
        lad.found("elp-a")
    assert cams["0x21000032e45234"]["exposure_100us"] == lad.chosen["elp-a"]
    assert cams["0x124100032e45234"] == B
    assert "elp-a" in (tmp_path / "chosen.json").read_text()
