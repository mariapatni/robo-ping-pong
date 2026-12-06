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
        uid = H.CAMS[lab][1]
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


def stream(pid, lab):
    return {"pid": pid, "kind": "stream", "cams": [lab]}


def holder(pid, lab):
    return {"pid": pid, "kind": "avcap", "uid": H.CAMS[lab][1]}


def test_camera_plan():
    plan = H.camera_plan
    assert plan([], [stream(5, "elp-a")], set(), False)[:2] == ("stop", 5)          # unplugged: stop its stream
    assert plan([], [stream(5, "elp-a")], set(), True)[:2] == ("stop", 5)           # ... even during a run
    assert plan(["elp-a"], [], {"elp-a"}, False)[:2] == ("start", "elp-a")          # plugged in: start
    assert plan(["elp-a", "elp-b"], [], {"elp-a", "elp-b"}, False)[1] == "elp-a"    # one at a time, A first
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
