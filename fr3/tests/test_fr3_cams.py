"""The camera checks against fake cameras: the analysis must find the faults that were put in.
No real camera is opened by any test here."""

import json
import shutil

import numpy as np
import pytest

from fr3.cams import analyze as A
from fr3.cams import check as C
from fr3.cams import devices as D
from fr3.cams.source import FakeCam, FakeScreen, FfmpegCam, flash_plan, record

T0 = 1000.0


def rec(**kw):
    return FakeCam(**kw).record(T0, kw.pop("seconds", 30.0) if "seconds" in kw else 30.0)


def flash(cams, seconds=60.0, lag=0.0):
    s = FakeScreen(display_lag=lag)
    return record(cams, seconds, s, flash_plan(seconds))


# -- opening by name only -------------------------------------------------------------------------------


@pytest.mark.parametrize("bad", ["0", "1", "[2]", "Maria's iPhone Camera", "iPhone Continuity", "Desk View Camera", ""])
def test_refuses_indices_and_iphone(bad):
    with pytest.raises(ValueError):
        D.check_name(bad)


def test_command_opens_by_name():
    cmd = FfmpegCam("Global Shutter Camera", 1280, 720, "80.000000").cmd()
    i = cmd[cmd.index("-i") + 1]
    assert i == "Global Shutter Camera:none"
    assert cmd[cmd.index("-pixel_format") + 1] == "nv12" and "-copyts" in cmd and "showinfo" in cmd
    with pytest.raises(ValueError):
        FfmpegCam("0")


def test_list_and_resolve():
    names = D.parse_list(C.FAKE_LIST)
    assert names == ["Maria's iPhone Camera", "FaceTime HD Camera", "Fake A", "Fake B"]  # no microphone, no indices
    ok = D.resolve(["Fake A", "Fake B"], names)
    assert ok["ok"] and ok["forbidden_present"] == ["Maria's iPhone Camera"]
    dup = D.resolve(["Global Shutter Camera"], ["Global Shutter Camera", "Global Shutter Camera"])
    assert not dup["ok"] and "share" in dup["cams"]["Global Shutter Camera"]["why"]
    assert not D.resolve(["Missing"], names)["ok"]
    pre = D.resolve(["USB Camera"], ["USB Camera 2", "USB Camera"])  # ffmpeg would open "USB Camera 2"
    assert not pre["ok"] and "prefix" in pre["cams"]["USB Camera"]["why"]
    with pytest.raises(ValueError):
        D.resolve(["Maria's iPhone Camera"], names)


def test_modes_and_exact_rate():
    m = D.parse_modes("  1280x720@[80.000000 80.000000]fps\n  1280x720@[60.000240 60.000240]fps\n  640x480@[30.000030 120.000480]fps")
    assert D.pick_rate(m, 1280, 720, 60) == "60.000240"
    assert D.pick_rate(m, 1280, 720, 80) == "80.000000"
    assert D.pick_rate(m, 640, 480, 90) == "90.000000"
    assert D.pick_rate(m, 1280, 720, 200) is None


def test_usb_links_and_bandwidth():
    prof = {"SPCameraDataType": [{"_name": "Cam A", "spcamera_unique-id": "0x1420000032e45234"},
                                 {"_name": "Cam B", "spcamera_unique-id": "0x0110000012345678"}],
            "SPUSBDataType": [{"_name": "USB31Bus", "host_controller": "AppleT8103USBXHCI", "_items": [
                {"_name": "Global Shutter Camera", "location_id": "0x14200000 / 3", "device_speed": "super_speed"},
                {"_name": "Other", "location_id": "0x01100000 / 2", "device_speed": "high_speed"}]}]}
    links = D.usb_links(prof, ["Cam A", "Cam B", "Cam C"])
    assert links["Cam A"]["speed"] == "super_speed" and links["Cam B"]["speed"] == "high_speed"
    assert links["Cam C"]["matched"] is False and links["Cam C"]["speed"] is None
    assert D.bandwidth(1280, 720, 80, "nv12") == pytest.approx(110.6, abs=0.1)
    v = D.bandwidth_verdict([{"name": n, "w": 1280, "h": 720, "fps": 80} for n in ("Cam A", "Cam B")], links)
    rows = {r["name"]: r for r in v["streams"]}
    assert rows["Cam A"]["fits_alone"] and not rows["Cam B"]["fits_alone"]
    assert rows["Cam B"]["max_fps_on_link"] == pytest.approx(17.8, abs=0.1)  # USB 2.0 caps raw 720p near 18 fps
    assert v["buses"]["USB31Bus"]["fits"] is False


# -- the analysis finds what was put in ------------------------------------------------------------------


def test_drops_found():
    r = FakeCam(fps=80, drop=0.02, seed=3).record(T0, 60)
    iv = A.intervals(r)
    assert iv["missing_frames"] == pytest.approx(r.truth["dropped"], rel=0.05)
    assert iv["drop_rate"] == pytest.approx(0.02, abs=0.004)
    assert A.intervals(FakeCam(fps=80, drop=0.0).record(T0, 60))["missing_frames"] == 0


def test_jitter_seen():
    quiet = A.intervals(FakeCam(jitter=0.0002).record(T0, 30))["interval_ms"]
    loud = A.intervals(FakeCam(jitter=0.003).record(T0, 30))["interval_ms"]
    assert loud["p99"] > quiet["p99"] + 4 and loud["std"] > 3 * quiet["std"]


def test_stall_found():
    r = FakeCam(fps=80, stalls=((10.0, 0.3),)).record(T0, 30)
    iv, s = A.intervals(r), A.soak(r)
    assert iv["longest_gap_ms"] == pytest.approx(300, abs=15) and iv["gaps_over_beat"] == 1
    assert A.beat_replay([r], 0.05)["missed_looks"] > 0.005
    assert s["stalls_over_beat"] == 1


def test_beat_replay_ages():
    r = FakeCam(fps=80, jitter=0.0).record(T0, 30)
    rep = A.beat_replay([r], 0.05, {r.name: 0.02})
    assert rep["missed_looks"] == 0
    assert 20 <= rep["picture_age_ms"]["min"] and rep["picture_age_ms"]["max"] <= 20 + 12.5 + 0.5


def test_latency_recovered():
    (a,), cmd = flash([FakeCam(fps=80, latency=0.025, exposure=0.002, jitter=0.0003)])
    lat = A.latency(a, cmd, 1 / 80)
    assert lat["ok"] and lat["found"] == len(cmd)
    assert lat["L_ms"] == pytest.approx(25.0, abs=2.0)
    assert lat["edge_to_recv_ms"]["p99"] <= 25.0 + 12.5 + 1.5


def test_screen_lag_counts_as_latency():
    (a,), cmd = flash([FakeCam(fps=80, latency=0.025)], lag=0.015)
    assert A.latency(a, cmd, 1 / 80)["L_ms"] == pytest.approx(40.0, abs=2.0)  # upper bound: the screen is in it


def test_exposure_estimated():
    (a,), cmd = flash([FakeCam(fps=60, exposure=0.008)], seconds=120)
    assert A.latency(a, cmd, 1 / 60)["exposure_upper_ms"] == pytest.approx(8.0, abs=2.0)


def test_offset_recovered():
    cams = [FakeCam(name="A", fps=80, latency=0.015, seed=1), FakeCam(name="B", fps=80, clock=1.0004, phase=0.004, latency=0.023, seed=2)]
    (a, b), cmd = flash(cams, seconds=120)
    off = A.offset(a, b, cmd, 1 / 80, 1 / (80 * 1.0004))
    assert off["b_minus_a_ms"] == pytest.approx(8.0, abs=3 * off["stderr_ms"] + 0.5)


def test_pairing_bounds():
    a = FakeCam(name="A", fps=80, latency=0.015, seed=1).record(T0, 30)
    b = FakeCam(name="B", fps=80, clock=1.0004, phase=0.004, latency=0.023, seed=2).record(T0, 30)
    p = A.pairing(a, b, 0.015, 0.023)
    assert p["nearest_ms"]["max"] <= 12.5 / 2 + 0.2
    assert p["interp_error_mm_p99"] < 0.05
    assert p["b_faster_than_a_ppm"] == pytest.approx(400, abs=50)


def test_brightness_drift_found():
    still = A.brightness(FakeCam(drift=0.0).record(T0, 30))
    drift = A.brightness(FakeCam(drift=0.3).record(T0, 30))
    assert abs(still["drift"]) < 0.01 and drift["drift"] > 0.1


def test_pts_clock_and_queue_growth():
    r = FakeCam().record(T0, 30)
    c = A.pts_clock(r)
    assert c["clock"] == "host" and abs(c["growth_ms"]) < 1
    r.recv = r.recv + np.linspace(0, 0.03, r.n)  # a queue builds up: frames reach Python later and later
    assert A.pts_clock(r)["growth_ms"] == pytest.approx(30, abs=2)
    r.pts = r.pts + 5000.0  # a different clock
    assert A.pts_clock(r)["clock"] == "other"


def test_triangulate_exact():
    K = np.array([[1000.0, 0, 640], [0, 1000, 360], [0, 0, 1]])
    P1 = K @ np.hstack([np.eye(3), [[0], [0], [0]]])
    P2 = K @ np.hstack([np.eye(3), [[-0.3], [0], [0]]])
    X = np.array([0.05, -0.02, 1.2])
    assert np.allclose(A.triangulate([P1, P2], [A.project(P1, X), A.project(P2, X)]), X, atol=1e-9)


# -- the command line ----------------------------------------------------------------------------------------


def test_cli_fake_passes_and_faults_fail(capsys):
    runs = ["pytest-fake", "pytest-faults"]
    try:
        assert C.main(["--fake", "--run", runs[0], "--soak-min", "2"]) == 0
        s = json.loads((C.OUT / runs[0] / "summary.json").read_text())
        assert set(s["tests"]) == set(C.ALL) and "fail" not in s["tests"].values() and "error" not in s["tests"].values()
        assert C.main(["--fake", "--fake-faults", "--run", runs[1], "--soak-min", "2"]) == 1
        s = json.loads((C.OUT / runs[1] / "summary.json").read_text())
        for t in ("fps", "both", "latency", "exposure", "soak", "budget"):
            assert s["tests"][t] == "fail", t
    finally:
        for r in runs:
            shutil.rmtree(C.OUT / r, ignore_errors=True)


def test_cli_refuses_without_names():
    with pytest.raises(SystemExit):
        C.main([])
    with pytest.raises(ValueError):
        C.main(["--cams", "0", "--tests", "fps"])


def test_delay_sums_find_each_cameras_known_delay():
    """fr3.cams.delay: made-up arm packets and two cameras 27.3 and 31.8 ms late, clocks off and drifting."""
    from fr3.cams.delay import sim_proof
    for seed in range(3):
        assert sim_proof(seed)["pass"]


def test_delay_rock_starts_and_ends_still_and_stays_small():
    from fr3.cams import delay as D
    t = np.linspace(0, D.SECONDS, 4001)
    x = np.array([D.rock(s) for s in t])
    assert abs(x[0]) < 1e-9 and abs(x[-1]) < 1e-9 and np.abs(x).max() <= sum(a for a, _ in D.TONES)
    assert np.abs(np.diff(x) / np.diff(t)).max() < 45.0  # deg/s
