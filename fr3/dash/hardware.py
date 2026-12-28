"""Notices, on its own, when the FR3 and its cameras are turned on, plugged in, turned off or pulled out.

Every two seconds it asks the Mac a few cheap questions (each under 50 ms, none opens a camera or the arm's state
stream):

    robot     is the USB network adapter there (ioreg), is its link up and does it have 192.168.57.10 (ifconfig),
              does the controller answer on its XML-RPC port (a TCP connect, closed at once), and is another
              program already talking to the arm (lsof)
    cameras   which ELPs are on the USB bus (ioreg; the unique id is the USB location + vendor + product, the same id
              fr3.cams.avcam opens), and who is streaming or holding each one (ps)

and acts on what changed:

    robot on        the dashboard starts reading the arm's state, so Real and the deploy gate are ready
    robot off       says so plainly, and why (adapter out, link down, starting up, wrong address)
    camera in       starts the picture stream for every camera plugged in (fr3.cams.stream --only <cams>), all with the
                    same settings; a camera that appears while another streams restarts the stream with both
    camera out      stops a stream whose camera has gone, so it comes back cleanly when plugged in again; if other
                    cameras were in that stream, it starts again with them (a shared stream can stall without it)

It never starts a stream while a real run has the camera, while another program holds it, or just because a stream
was stopped by hand: only a camera that appears (or the dashboard starting) starts one. Every change is one line in
out/fr3/dash/hardware.jsonl.

The parsers take text, so tests feed them canned output.
"""

from __future__ import annotations

import json
import os
import plistlib
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import paths

HOST, XMLRPC = "192.168.57.2", 20003
MAC_ADDR = "192.168.57.10"
ADAPTER = "AX88179A"  # the hardware port name of the USB network adapter the arm is cabled to
# label -> (name on the page, unique id). The order is the preference: one USB link carries one camera at a time.
# The ids are the usual ports: the id is USB location + vendor + product, so a camera in another port gets another id.
# Any ELP (ELP_VP) is recognised in any port: the usual ports keep their names, a new port takes the first name free.
CAMS = {"elp-a": ("Camera A", "0x21000032e45234"), "elp-b": ("Camera B", "0x24000032e45234")}
ELP_VP = (0x32E4, 0x5234)  # USB vendor and product of our ELP global-shutter cameras
UID_RE = re.compile(r"\b(0x[0-9a-f]+32e45234)\b")
LIVE = paths.ROOT / "out" / "fr3" / "cams" / "live"
LOG = paths.ROOT / "out" / "fr3" / "dash" / "hardware.jsonl"
EVERY = 2.0
SETTLE_S = 3.0  # a camera must have been there this long before its stream starts (USB enumerates in steps)
RETRY_S = 20.0  # a stream that failed to start is tried again after this long, while its camera is still new
FIX_ADDR = f'networksetup -setmanual "{ADAPTER}" {MAC_ADDR} 255.255.255.0'


# -- the parsers ------------------------------------------------------------------------------------------------


def usb_devices(plist: bytes) -> list[dict]:
    """Every USB device in `ioreg -p IOUSB -l -a`: name, vendor, product, location, and the AVFoundation id."""
    out = []

    def walk(node):
        if isinstance(node, dict):
            if "idVendor" in node and "locationID" in node:
                v, p, loc = int(node["idVendor"]), int(node.get("idProduct", 0)), int(node["locationID"])
                out.append({"name": str(node.get("USB Product Name", node.get("IORegistryEntryName", ""))).strip(),
                            "vendor": v, "product": p, "location": loc, "uid": f"0x{loc:x}{v:04x}{p:04x}"})
            for k in ("IORegistryEntryChildren",):
                for c in node.get(k, []):
                    walk(c)
        elif isinstance(node, list):
            for c in node:
                walk(c)
    try:
        walk(plistlib.loads(plist))
    except Exception:  # noqa: BLE001 - an unreadable answer is "nothing seen"
        return []
    return out


def assign(devs: list[dict]) -> dict[str, str]:
    """Name the ELPs on the bus: label -> unique id. A camera in its usual port keeps its name; one in another port
    takes the first name not taken (A, then B). More than two: the extras are left out."""
    elps = sorted(d["uid"] for d in devs if (d["vendor"], d["product"]) == ELP_VP)
    out = {lab: uid for lab, (_, uid) in CAMS.items() if uid in elps}
    for uid in (u for u in elps if u not in out.values()):
        free = next((lab for lab in CAMS if lab not in out), None)
        if free is None:
            break
        out[free] = uid
    return out


def adapter_device(text: str, port: str = ADAPTER) -> str | None:
    """`networksetup -listallhardwareports` -> the BSD name (en9) of the named port, or None."""
    m = re.search(rf"Hardware Port:\s*{re.escape(port)}\s*\nDevice:\s*(\S+)", text)
    return m.group(1) if m else None


def link(text: str) -> dict:
    """`ifconfig en9` -> is the cable live, and its IPv4 addresses."""
    return {"active": bool(re.search(r"status:\s*active", text)), "inet": re.findall(r"inet (\d+\.\d+\.\d+\.\d+)", text)}


def arm_users(text: str, me: set[int]) -> list[dict]:
    """`lsof -Fpc` lines -> the programs (not this one) with a connection open to the arm."""
    out, pid = [], None
    for line in text.splitlines():
        if line.startswith("p"):
            pid = int(line[1:]) if line[1:].isdigit() else None
        elif line.startswith("c") and pid is not None and pid not in me:
            out.append({"pid": pid, "name": line[1:]})
    return out


def processes(text: str) -> list[dict]:
    """`ps -axww -o pid=,ppid=,command=` (or without ppid) -> the fr3 programs and avcap helpers, with what they hold.
    An avcap helper whose parent is launchd (ppid 1) is an orphan: its program died without stopping it."""
    out = []
    for line in text.splitlines():
        m = re.match(r"\s*(\d+)\s+(?:(\d+)\s+)?(\D.*)", line)
        if not m:
            continue
        pid, ppid, cmd = int(m.group(1)), int(m.group(2)) if m.group(2) else None, m.group(3)
        if re.match(r"(\S*/)?(zsh|bash|sh|tmux)\b", cmd):  # a shell or tmux that only launched it: not a second program
            continue
        if "avcap" in cmd and "--list" not in cmd and "--modes" not in cmd:
            uid = UID_RE.search(cmd)
            if uid:
                out.append({"pid": pid, "kind": "orphan" if ppid == 1 else "avcap", "uid": uid.group(1), "cmd": cmd})
        elif "fr3.cams.stream" in cmd:
            only = re.search(r"--only\s+((?:elp-[a-z]\s*)+)", cmd)
            given = dict(re.findall(r"--uid[=\s]+(elp-[a-z])=(0x[0-9a-f]+)", cmd))
            labs = only.group(1).split() if only else list(CAMS)
            out.append({"pid": pid, "kind": "stream", "cams": labs, "cmd": cmd,
                        "uids": {lab: given.get(lab, CAMS[lab][1]) for lab in labs if lab in CAMS}})
    return out


def robot_stage(dev: str | None, ln: dict | None, answers: bool, users: list[dict]) -> tuple[str, str]:
    """Where the robot is, from the outside in: (stage, words for the page)."""
    if dev is None:
        return "no-adapter", "The network adapter is not plugged into the Mac"
    if not ln or not ln["active"]:
        return "off", "Robot off (no network link)"
    if MAC_ADDR not in ln["inet"]:
        return "no-address", f"The adapter has no {MAC_ADDR} address: run {FIX_ADDR}"
    if users:
        return "elsewhere", f"On, in use by {users[0]['name']} (pid {users[0]['pid']})"
    if not answers:
        return "starting", "Link up, the controller is still starting"
    return "on", "On and answering"


def camera_plan(present: list[str], procs: list[dict], new: set[str], busy: bool,
                ready: list[str] | None = None, uids: dict[str, str] | None = None) -> tuple[str, str | int | None, str]:
    """What to do about the picture stream: ("start", "elp-a elp-b"), ("stop", pid), or ("none", None), and why.

    Every camera on the bus streams, in one stream, with the same settings (2026-12-06: both cameras, side by side).
    `present` are the labels on the bus now (a stream is stopped only when none of its cameras is among them); `ready`
    the ones that have been there long enough to start (default: all present); `new` the ones that appeared (or were
    there when the dashboard started) and have not had a stream started yet; `busy` is a real run holding or taking it.
    A camera that appears while another one streams stops that stream, so the next look starts one with both."""
    uids = {lab: u for lab, (_, u) in CAMS.items()} | (uids or {})  # where each camera is now (ports move)
    streams = [p for p in procs if p["kind"] == "stream"]
    held = {p["uid"] for p in procs if p["kind"] == "avcap"}
    for s in streams:  # a stream whose cameras all left keeps running with nothing to show: stop it
        mine = [c for c in s["cams"] if c in CAMS]
        if mine and not any(c in present for c in mine):
            return "stop", s["pid"], f"{CAMS[mine[0]][0]} was unplugged"
        gone = [c for c in mine if c not in present]
        if gone and not busy:  # one camera left a shared stream: the others can stall (one hub, 2026-12-06): restart
            return "stop", s["pid"], f"{CAMS[gone[0]][0]} was unplugged: restarting the stream with the rest"
    if busy:
        return "none", None, "a real run has the camera"
    for s in streams:  # opened by the id of a port the camera has left: it runs, and shows nothing (2026-12-16)
        old = [c for c in s["cams"] if c in present and c in uids and s.get("uids", {}).get(c, uids[c]) != uids[c]]
        if old:
            return "stop", s["pid"], f"{CAMS[old[0]][0]} is in another USB port: restarting the stream"
    ready = present if ready is None else ready
    if streams:
        covered = {c for s in streams for c in s["cams"]}
        joining = [c for c in CAMS if c in present and c in ready and c in new and c not in covered]
        if joining and len(streams) == 1:
            return "stop", streams[0]["pid"], f"{CAMS[joining[0]][0]} is plugged in: restarting the stream with every camera"
        return "none", None, "streaming"
    want = [c for c in CAMS if c in present]
    if not want:
        return "none", None, "no camera plugged in"
    waiting = [c for c in want if c not in ready]
    if waiting:
        return "none", None, f"{CAMS[waiting[0]][0]} just appeared, waiting a moment"
    taken = [c for c in want if uids[c] in held]
    if taken:
        return "none", None, f"{CAMS[taken[0]][0]} is held by another program"
    if not any(c in new for c in want):
        return "none", None, "the stream was stopped by hand: plug the camera in again, or press Start"
    names = " and ".join(CAMS[c][0] for c in want)
    return "start", " ".join(want), f"{names} {'is' if len(want) == 1 else 'are'} plugged in"


PS = ["ps", "-axww", "-o", "pid=,ppid=,command="]


def clear_orphans(sh=None, procs: list[dict] | None = None) -> list[int]:
    """Stop camera helpers left behind by a program that died (2026-12-20: a calibration that stopped on an error left
    Camera B held, and the next calibration got no pictures from it). Nobody reads an orphan, so stopping it is safe.
    Returns the pids stopped."""
    if procs is None:
        procs = processes((sh or _sh)(PS))
    gone = []
    for p in procs:
        if p["kind"] == "orphan":
            try:
                os.kill(p["pid"], signal.SIGKILL)  # an old helper ignores SIGTERM while it waits for its camera
                gone.append(p["pid"])
            except OSError:
                pass
    return gone


# -- the watcher ------------------------------------------------------------------------------------------------


def _sh(cmd: list[str], binary=False, timeout=3.0):
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=timeout)
        return r.stdout if binary else r.stdout.decode("utf-8", "replace")
    except (OSError, subprocess.SubprocessError):
        return b"" if binary else ""


def _answers(host=HOST, port=XMLRPC, timeout=0.4) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


class Watch:
    """The thread. `busy()` is True while a dashboard run holds (or is taking) the camera and the arm."""

    def __init__(self, busy=lambda: False, every=EVERY, sh=_sh, answers=_answers, start_stream=None, log=LOG):
        self.busy, self.every, self.sh, self.answers, self.log = busy, every, sh, answers, Path(log)
        self.start_stream = start_stream or self._start_stream
        self.kill_orphans = lambda procs: clear_orphans(procs=procs)
        self._dev = None  # en9, found once and looked up again only when it goes missing
        self.robot = {"stage": "unknown", "text": "Looking for the robot", "since": time.time()}
        self.cams = {lab: {"present": False, "since": None} for lab in CAMS}
        self.new = set(CAMS)  # cameras already plugged in when the dashboard starts count as new
        self._at_start = {lab: True for lab in CAMS}  # ... and need no settling: they have been there a while
        self.tried: dict[str, float] = {}
        self._asked: set[int] = set()  # streams asked to stop (Ctrl-C) once already
        self.stream = {"state": "unknown", "why": ""}
        self.events: list[dict] = []
        self.users: list[dict] = []
        self._on, self._thread = False, None
        self.on_robot = None  # called with the new stage when the robot changes

    def start(self):
        self._on = True
        self._thread = threading.Thread(target=self._loop, name="hardware-watch", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._on = False

    def _loop(self):
        while self._on:
            try:
                self.tick()
            except Exception as e:  # noqa: BLE001 - the watcher must outlive any one odd answer
                self.stream = {"state": "error", "why": f"{type(e).__name__}: {e}"}
            time.sleep(self.every)

    def _event(self, what: str, **more):
        e = {"t": time.time(), "what": what, **more}
        self.events = (self.events + [e])[-20:]
        try:
            self.log.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log, "a") as f:
                f.write(json.dumps(e) + "\n")
        except OSError:
            pass

    # -- one look --------------------------------------------------------------------------------------------
    def tick(self, now: float | None = None):
        now = time.time() if now is None else now
        self._robot_tick(now)
        self._camera_tick(now)

    def _robot_tick(self, now):
        if self.busy():
            stage, text = "on", "In use by the dashboard's run"
        else:
            said = self.sh(["ifconfig", self._dev]) if self._dev else ""
            if not said:  # first look, or the adapter was pulled out (it may come back as another enN)
                self._dev = adapter_device(self.sh(["networksetup", "-listallhardwareports"]))
                said = self.sh(["ifconfig", self._dev]) if self._dev else ""
            ln = link(said) if said else None
            up = bool(ln and ln["active"] and MAC_ADDR in ln["inet"])
            self.users = arm_users(self.sh(["lsof", "-nP", f"-iTCP@{HOST}", "-sTCP:ESTABLISHED", "-Fpc"]),
                                   {os.getpid()}) if up else []
            answers = up and not self.users and self.answers()
            stage, text = robot_stage(self._dev, ln, answers, self.users)
        if stage != self.robot["stage"]:
            self.robot = {"stage": stage, "text": text, "since": now}
            self._event(f"robot {stage}", text=text)
            if self.on_robot:
                self.on_robot(stage)
        else:
            self.robot["text"] = text

    def _camera_tick(self, now):
        named = assign(usb_devices(self.sh(["ioreg", "-p", "IOUSB", "-l", "-a"], binary=True)))
        for lab, (name, usual) in CAMS.items():
            c, there, uid = self.cams[lab], lab in named, named.get(lab)
            if there and c["present"] and uid != c.get("uid"):  # moved to another port between two looks: gone first
                self._event(f"{lab} unplugged", camera=name, why="moved to another USB port")
                c["present"], c["since"] = False, now
                self.new.discard(lab)
                continue
            if there:
                c["uid"] = uid
            if there != c["present"]:
                c["present"], c["since"] = there, now
                port = {} if not there or uid == usual else {"port": f"another USB port ({uid})"}
                self._event(f"{lab} {'plugged in' if there else 'unplugged'}", camera=name, **port)
                if there:
                    self.new.add(lab)
                    self.tried.pop(lab, None)
                else:
                    self.new.discard(lab)
        present = [lab for lab, c in self.cams.items() if c["present"]]
        settled = [lab for lab in present if self._at_start.get(lab) or now - self.cams[lab]["since"] >= SETTLE_S]
        procs = processes(self.sh(PS))
        if any(p["kind"] == "orphan" for p in procs):
            freed = sorted({p["uid"] for p in procs if p["kind"] == "orphan"})
            gone = self.kill_orphans(procs)
            names = [CAMS[lab][0] for lab, u in self._uids().items() if u in freed and lab in CAMS]
            self._event("camera freed", why=f"a helper left by a program that died held {' and '.join(names) or 'a camera'}",
                        pids=gone)
            procs = [p for p in procs if p["kind"] != "orphan"]
        new = {lab for lab in self.new if now - self.tried.get(lab, -1e9) >= RETRY_S}
        do, arg, why = camera_plan(present, procs, new, self.busy(), settled, self._uids())
        self._at_start = {}
        if do == "start":
            for lab in arg.split():
                self.tried[lab] = now
            self._event(f"stream {arg} started", why=why)
            self.start_stream(arg)
        elif do == "stop":
            self._event("stream stopped", why=why, pid=arg)
            if "restarting" in why:  # stopped by us to restart: the cameras still here should start again
                stopped = next((p for p in procs if p.get("pid") == arg), None)
                for lab in (stopped or {}).get("cams", []):
                    if lab in present:
                        self.new.add(lab)
                        self.tried.pop(lab, None)
            try:
                # one started in the background ignores Ctrl-C (2026-12-09 to 12-16 one did, for a week): then SIGTERM
                os.kill(int(arg), signal.SIGTERM if arg in self._asked else signal.SIGINT)
                self._asked.add(arg)
            except OSError:
                pass
        streaming = [p for p in procs if p["kind"] == "stream"]
        if streaming and do != "stop":  # it started and got its camera: it no longer needs starting (not if just stopped)
            for c in streaming[0]["cams"]:
                if any(p["kind"] == "avcap" and p["uid"] == self._uids().get(c) for p in procs):
                    self.new.discard(c)
        self.stream = {"state": "streaming" if streaming or do == "start" else "stopped", "why": why,
                       "cams": streaming[0]["cams"] if streaming else (arg.split() if do == "start" else [])}

    def arm_free(self) -> bool:
        """No other program has a connection open to the arm, looked at now."""
        return not arm_users(self.sh(["lsof", "-nP", f"-iTCP@{HOST}", "-sTCP:ESTABLISHED", "-Fpc"]), {os.getpid()})

    def start_now(self, lab: str | None = None):
        """The page's Start button: stream the first camera that is there (or `lab`)."""
        lab = lab or next((c for c in CAMS if self.cams[c]["present"]), None)
        if lab is None or not self.cams.get(lab, {}).get("present"):
            raise ValueError("no camera is plugged in")
        self.new.add(lab)
        self.tried.pop(lab, None)
        self.tick()

    def _uids(self) -> dict[str, str]:
        """label -> the id each present camera has now (its port)."""
        return {lab: c["uid"] for lab, c in self.cams.items() if c["present"] and c.get("uid")}

    def _start_stream(self, labs: str):
        ids = [f"--uid={lab}={self._uids()[lab]}" for lab in labs.split() if lab in self._uids()]
        subprocess.Popen([sys.executable, "-m", "fr3.cams.stream", "--only", *labs.split(), *ids], cwd=paths.ROOT,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
                         env={**os.environ, "PYTHONPATH": str(paths.ROOT)})

    def view(self) -> dict:
        now = time.time()
        return {"robot": {**self.robot, "for_s": round(now - self.robot["since"])},
                "cameras": [{"id": lab, "name": name, "present": self.cams[lab]["present"],
                             "uid": self.cams[lab].get("uid") if self.cams[lab]["present"] else None,
                             "usual_port": not self.cams[lab]["present"] or self.cams[lab].get("uid") == usual,
                             "streaming": lab in self.stream.get("cams", [])} for lab, (name, usual) in CAMS.items()],
                "stream": self.stream, "events": self.events[-6:][::-1]}
