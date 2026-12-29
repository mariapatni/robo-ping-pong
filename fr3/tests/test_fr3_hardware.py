"""The hardware watcher, on canned answers: no arm, no camera, no network, nothing started or stopped for real."""

from __future__ import annotations

import plistlib

import pytest

from fr3.dash import hardware as H
from fr3.dash.realrun import Robot

A_UID, B_UID = H.CAMS["elp-a"][1], H.CAMS["elp-b"][1]
PORTS = "Hardware Port: Wi-Fi\nDevice: en0\nEthernet Address: x\n\nHardware Port: AX88179A\nDevice: en9\nEthernet Address: y\n"
UP = "en9: flags=8863<UP>\n\tinet 192.168.57.10 netmask 0xffffff00\n\tstatus: active\n"
DOWN = "en9: flags=8863<UP>\n\tinet 192.168.57.10 netmask 0xffffff00\n\tstatus: inactive\n"


def usb(*cams):
    """An ioreg -a answer with a hub, the network adapter and these cameras (labels) under it."""
    kids = [{"USB Product Name": "AX88179A", "idVendor": 0x0B95, "idProduct": 0x1790, "locationID": 0x220000}]
    for lab in cams:
        uid = H.CAMS[lab][1] if lab in H.CAMS else lab  # a label, or the id of a camera in another port
        kids.append({"USB Product Name": "Global Shutter Camera", "idVendor": 0x32E4, "idProduct": 0x5234,
                     "locationID": int(uid[2:-8], 16)})
    hub = {"USB Product Name": "USB3.0 Hub", "idVendor": 8457, "idProduct": 2071, "locationID": 0x200000,
           "IORegistryEntryChildren": kids}
    return plistlib.dumps({"IORegistryEntryChildren": [{"IORegistryEntryChildren": [hub]}]})


def test_usb_ids_match_what_avcam_opens():
    ids = {d["uid"] for d in H.usb_devices(usb("elp-a", "elp-b"))}
    assert A_UID in ids and B_UID in ids
    assert H.usb_devices(b"not a plist") == []


def test_parsers():
    assert H.adapter_device(PORTS) == "en9" and H.adapter_device("Hardware Port: Wi-Fi\nDevice: en0\n") is None
    assert H.link(UP) == {"active": True, "inet": ["192.168.57.10"]} and not H.link(DOWN)["active"]
    assert H.arm_users("p10\ncpython\np99\ncpython3.11\n", {10}) == [{"pid": 99, "name": "python3.11"}]
    ps = H.processes(f" 5 .venv/bin/python -m fr3.cams.stream --only elp-a\n 6 /x/avcap {A_UID} 1280 720 80\n"
                     f" 7 /x/avcap --list\n 8 .venv/bin/python -m fr3.dash\n")
    assert [(p["pid"], p["kind"]) for p in ps] == [(5, "stream"), (6, "avcap")] and ps[0]["cams"] == ["elp-a"]


@pytest.mark.parametrize("dev,ln,answers,users,stage", [
    (None, None, False, [], "no-adapter"),
    ("en9", H.link(DOWN), False, [], "off"),
    ("en9", {"active": True, "inet": []}, False, [], "no-address"),
    ("en9", H.link(UP), False, [{"pid": 3, "name": "python"}], "elsewhere"),
    ("en9", H.link(UP), False, [], "starting"),
    ("en9", H.link(UP), True, [], "on"),
])
def test_robot_stage(dev, ln, answers, users, stage):
    assert H.robot_stage(dev, ln, answers, users)[0] == stage


def stream(pid, *labs):
    return {"pid": pid, "kind": "stream", "cams": list(labs)}


def holder(pid, lab):
    return {"pid": pid, "kind": "avcap", "uid": H.CAMS[lab][1]}


def test_camera_plan():
    plan = H.camera_plan
    assert plan([], [stream(5, "elp-a")], set(), False)[:2] == ("stop", 5)          # unplugged: stop its stream
    assert plan([], [stream(5, "elp-a")], set(), True)[:2] == ("stop", 5)           # ... even during a run
    assert plan(["elp-a"], [], {"elp-a"}, False)[:2] == ("start", "elp-a")          # plugged in: start
    assert plan(["elp-a", "elp-b"], [], {"elp-a", "elp-b"}, False)[:2] == ("start", "elp-a elp-b")  # both, one stream
    assert plan(["elp-a", "elp-b"], [stream(5, "elp-a")], {"elp-b"}, False)[:2] == ("stop", 5)       # B joins: restart
    assert plan(["elp-a", "elp-b"], [stream(5, "elp-a")], set(), False)[0] == "none"            # B stopped by hand
    assert plan(["elp-a", "elp-b"], [stream(5, "elp-a", "elp-b")], {"elp-b"}, False)[0] == "none"  # both streaming
    assert plan(["elp-a", "elp-b"], [], {"elp-b"}, False)[:2] == ("start", "elp-a elp-b")       # after the restart
    assert plan(["elp-a"], [stream(5, "elp-a", "elp-b")], set(), False)[:2] == ("stop", 5)       # B left: restart
    assert plan(["elp-a"], [], {"elp-a"}, False)[:2] == ("start", "elp-a")                      # ... with A alone
    assert plan(["elp-b"], [], {"elp-b"}, False)[1] == "elp-b"
    assert plan(["elp-a"], [], set(), False)[0] == "none"                           # stopped by hand: leave it
    assert plan(["elp-a"], [], {"elp-a"}, True)[0] == "none"                        # a real run has it
    assert plan(["elp-a"], [holder(6, "elp-a")], {"elp-a"}, False)[0] == "none"     # calibrate holds it
    assert plan(["elp-a"], [stream(5, "elp-a")], {"elp-a"}, False)[0] == "none"     # already streaming
    assert plan(["elp-a"], [], {"elp-a"}, False, ready=[])[0] == "none"             # just appeared


class Mac:
    """Answers the watcher's questions from a few switches."""

    def __init__(self):
        self.adapter, self.link, self.cams, self.ps, self.lsof = True, UP, [], "", ""

    def __call__(self, cmd, binary=False, timeout=3.0):
        if cmd[0] == "networksetup":
            return PORTS if self.adapter else ""
        if cmd[0] == "ifconfig":
            return self.link if self.adapter else ""
        if cmd[0] == "lsof":
            return self.lsof
        if cmd[0] == "ioreg":
            return usb(*self.cams)
        if cmd[0] == "ps":
            return self.ps
        raise AssertionError(cmd)


@pytest.fixture
def watch(tmp_path, monkeypatch):
    mac, started, killed, robot = Mac(), [], [], []
    monkeypatch.setattr(H.os, "kill", lambda pid, sig: killed.append(pid))
    w = H.Watch(sh=mac, answers=lambda: mac.link == UP and not mac.lsof, start_stream=started.append, log=tmp_path / "hw.jsonl")
    w.on_robot = robot.append
    return w, mac, started, killed, robot


def test_robot_comes_and_goes(watch):
    w, mac, _, _, robot = watch
    mac.link = DOWN
    w.tick(0)
    assert w.robot["stage"] == "off"
    mac.link = UP
    w.tick(2)
    assert w.robot["stage"] == "on" and robot == ["off", "on"]
    mac.lsof = "p4242\ncpython\n"  # a command-line run took the arm
    w.tick(4)
    assert w.robot["stage"] == "elsewhere" and not w.arm_free()
    mac.adapter = False
    w.tick(6)
    assert w.robot["stage"] == "no-adapter"
    assert [e["what"] for e in w.events] == ["robot off", "robot on", "robot elsewhere", "robot no-adapter"]
    assert (w.log.read_text().count("\n")) == 4


def test_camera_plugged_in_then_out(watch):
    w, mac, started, killed, _ = watch
    w.tick(0)  # nothing plugged in at start
    assert started == []
    mac.cams = ["elp-a"]
    w.tick(10)
    assert started == []  # just appeared: waits for USB to settle
    w.tick(10 + H.SETTLE_S)
    assert started == ["elp-a"]
    mac.ps = f" 5 python -m fr3.cams.stream --only elp-a\n 6 /x/avcap {A_UID} 1280 720 80\n"
    w.tick(20)
    assert started == ["elp-a"] and "elp-a" not in w.new and w.view()["cameras"][0]["streaming"]
    mac.cams = []  # unplugged: the stream is stopped, at once
    w.tick(22)
    assert killed == [5]
    mac.ps = ""
    mac.cams = ["elp-a"]  # back again: started again
    w.tick(24)
    w.tick(24 + H.SETTLE_S)
    assert started == ["elp-a", "elp-a"]


def test_camera_there_at_start_streams_at_once_but_not_after_a_hand_stop(watch):
    w, mac, started, _, _ = watch
    mac.cams = ["elp-a"]
    w.tick(0)
    assert started == ["elp-a"]
    mac.ps = f" 5 python -m fr3.cams.stream --only elp-a\n 6 /x/avcap {A_UID} 1280 720 80\n"
    w.tick(2)
    mac.ps = ""  # someone pressed Ctrl-C on it, to run something else
    w.tick(4)
    w.tick(60)
    assert started == ["elp-a"]
    w.start_now()  # the page's Start button
    assert started == ["elp-a", "elp-a"]


def test_no_stream_during_a_real_run(watch):
    w, mac, started, _, _ = watch
    w.busy = lambda: True
    mac.cams = ["elp-a"]
    w.tick(0)
    assert started == [] and w.robot["text"] == "In use by the dashboard's run"


def test_robot_reader_follows_the_watcher(watch):
    w, mac, _, _, _ = watch
    reads = []
    r = Robot(read=lambda host, ports: reads.append(1) or {"main_code": 0, "emergency_stop": 0, "collision_state": 0,
                                                             "rbt_enable_state": 1}, watch=w, every=3600)
    mac.link = DOWN
    w.tick(0)
    assert not r._wanted() and not r.ok and r.text() == "Robot off (no network link)"
    mac.link = UP
    w.tick(2)
    assert r._wanted() and r.text() == "On, reading its state"
    r.poll()
    assert r.ok and r.text() == "Connected, no fault"
    mac.lsof = "p4242\ncpython\n"
    assert not r._wanted()  # looked again just before reading: someone else has the arm
    r._on = False


def test_second_camera_joins_and_leaves(watch):
    """B plugged in while A streams: restarted with both. B unplugged: restarted with A alone (2026-12-06: A stalled)."""
    w, mac, started, killed, _ = watch
    mac.cams = ["elp-a"]
    w.tick(0)
    w.tick(H.SETTLE_S + 1)
    assert started == ["elp-a"]
    mac.ps = f" 5 python -m fr3.cams.stream --only elp-a\n 6 /x/avcap {A_UID} 1280 720 80\n"
    w.tick(20)
    mac.cams = ["elp-a", "elp-b"]
    w.tick(30)
    w.tick(30 + H.SETTLE_S)
    assert killed == [5]  # B is here: the A-only stream stops to make room
    mac.ps = ""
    w.tick(40)
    assert started[-1] == "elp-a elp-b"  # both, in one stream, same settings
    mac.ps = f" 7 python -m fr3.cams.stream --only elp-a elp-b\n 8 /x/avcap {A_UID} 1280 720 80\n 9 /x/avcap {B_UID} 1280 720 80\n"
    w.tick(50)
    mac.cams = ["elp-a"]
    w.tick(60)
    assert killed == [5, 7]  # B left a shared stream: restart
    mac.ps = ""
    w.tick(62)
    assert started[-1] == "elp-a"  # A again, alone, without being plugged in again


NEW_PORT = "0x11000032e45234"  # an ELP in a port it has never been in (location 0x110000)


def test_assign_names_cameras_in_any_port():
    devs = lambda *c: H.usb_devices(usb(*c))
    assert H.assign(devs("elp-a", "elp-b")) == {"elp-a": A_UID, "elp-b": B_UID}
    assert H.assign(devs(NEW_PORT)) == {"elp-a": NEW_PORT}                       # alone in a new port: Camera A
    assert H.assign(devs("elp-a", NEW_PORT)) == {"elp-a": A_UID, "elp-b": NEW_PORT}
    assert H.assign(devs("elp-b", NEW_PORT)) == {"elp-a": NEW_PORT, "elp-b": B_UID}
    assert H.assign(devs("elp-a", "elp-b", NEW_PORT)) == {"elp-a": A_UID, "elp-b": B_UID}  # a third is left out


def test_processes_read_ids_in_any_port():
    ps = H.processes(f" 5 python -m fr3.cams.stream --only elp-a elp-b --uid=elp-b={NEW_PORT}\n 6 /x/avcap {NEW_PORT} 1280 720 80\n")
    assert ps[0]["uids"] == {"elp-a": A_UID, "elp-b": NEW_PORT} and ps[1]["uid"] == NEW_PORT


def test_camera_in_a_new_port_streams_by_its_id(watch, tmp_path):
    w, mac, started, killed, _ = watch
    mac.cams = [NEW_PORT]
    w.tick(0)
    assert started == ["elp-a"] and w._uids() == {"elp-a": NEW_PORT}
    v = w.view()["cameras"][0]
    assert v["present"] and not v["usual_port"] and "another USB port" in w.events[-2]["port"]
    mac.ps = f" 5 python -m fr3.cams.stream --only elp-a --uid=elp-a={NEW_PORT}\n 6 /x/avcap {NEW_PORT} 1280 720 80\n"
    w.tick(2)
    assert "elp-a" not in w.new  # it got its camera
    mac.cams = ["elp-a"]  # moved back to its usual port while streaming: the old stream stops, a new one starts
    w.tick(4)
    assert killed == [5] and w.events[-2]["why"] == "moved to another USB port"
    mac.ps = ""
    w.tick(6)
    w.tick(6 + H.SETTLE_S)
    assert started == ["elp-a", "elp-a"] and w._uids() == {"elp-a": A_UID}


def test_held_in_a_new_port_is_left_alone(watch):
    w, mac, started, _, _ = watch
    mac.cams = [NEW_PORT]
    mac.ps = f" 6 /x/avcap {NEW_PORT} 1280 720 80\n"  # calibrate has it
    w.tick(0)
    assert started == [] and "held" in w.stream["why"]


def test_stream_takes_an_id(monkeypatch, tmp_path):
    from fr3.cams import stream as S
    opened = []

    class Cam:
        def __init__(self, cam, *a, label=None, **k):
            opened.append((label, cam))
            self.uid, self.recv, self.events = cam, [], []

        def start(self):
            return self

        def latest(self):
            raise KeyboardInterrupt  # stop at once

        def stop(self):
            pass
    monkeypatch.setattr(S, "AvCam", Cam)
    monkeypatch.setattr(S, "OUT", tmp_path)
    monkeypatch.setattr(S.time, "sleep", lambda s: None)
    S.main(["--only", "elp-a", f"--uid=elp-a={NEW_PORT}"])
    assert opened == [("elp-a", "id:" + NEW_PORT)]


def test_a_shell_that_launched_a_stream_is_not_a_second_stream():
    """2026-12-06: a stream started from tmux showed as two (the zsh -c wrapper too), so B joining never restarted it."""
    ps = (" 28844 zsh -c cd /x && .venv/bin/python -m fr3.cams.stream --only elp-a; exec zsh\n"
          " 28851 .venv/bin/python -m fr3.cams.stream --only elp-a\n"
          f" 28857 /x/out/fr3/cams/bin/avcap {A_UID} 1280 720 80.000000\n")
    procs = H.processes(ps)
    assert [p["pid"] for p in procs if p["kind"] == "stream"] == [28851]
    assert H.camera_plan(["elp-a", "elp-b"], procs, {"elp-b"}, False)[:2] == ("stop", 28851)


def test_a_stream_on_a_port_the_camera_left_is_replaced(watch, monkeypatch):
    """2026-12-16: after a run the dashboard restarted streams by their old ids; one ignored Ctrl-C. Pictures froze."""
    import signal
    w, mac, started, _, _ = watch
    sent = []
    monkeypatch.setattr(H.os, "kill", lambda pid, sig: sent.append((pid, sig)))
    mac.cams = [NEW_PORT]
    mac.ps = f" 5 python -m fr3.cams.stream --only elp-a --uid=elp-a={A_UID}\n"
    w.tick(0)
    w.tick(2)  # still there: it ignores Ctrl-C
    assert sent == [(5, signal.SIGINT), (5, signal.SIGTERM)] and started == []
    mac.ps = ""
    w.tick(4)
    assert started == ["elp-a"]
    mac.ps = f" 7 python -m fr3.cams.stream --only elp-a --uid=elp-a={NEW_PORT}\n 8 /x/avcap {NEW_PORT} 1280 720 80\n"
    w.tick(6)
    assert len(sent) == 2 and started == ["elp-a"]  # the right one is left alone


def test_a_run_never_loses_the_camera_to_the_stale_stream_check():
    stale = H.processes(f" 5 python -m fr3.cams.stream --only elp-a --uid=elp-a={A_UID}\n")
    assert H.camera_plan(["elp-a"], stale, set(), True, uids={"elp-a": NEW_PORT})[0] == "none"


def test_an_orphan_camera_helper_is_stopped_and_frees_its_camera(watch):
    """2026-12-20: a calibration stopped on an error and left its Camera B helper running (parent launchd, ppid 1): the
    page said "Camera B is held by another program" and the next calibration got no pictures. The watcher stops it."""
    w, mac, started, killed, _ = watch
    ps = H.processes(f"  5     1 /x/avcap {B_UID} 1280 720 80\n  6  4000 /x/avcap {A_UID} 1280 720 80\n 7 /x/avcap {A_UID} 1 2 3\n")
    assert [(p["pid"], p["kind"]) for p in ps] == [(5, "orphan"), (6, "avcap"), (7, "avcap")]
    mac.cams = ["elp-a", "elp-b"]
    mac.ps = f" 96429     1 /x/avcap {B_UID} 1280 720 80\n"
    w.tick(0)
    assert killed == [96429] and started == ["elp-a elp-b"]  # freed, and the stream starts with both, not "held"
    assert any(e["what"] == "camera freed" and "Camera B" in e["why"] for e in w.events)
