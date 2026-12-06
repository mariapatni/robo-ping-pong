"""Runs a policy on the real FR3 from the dashboard: the same runner as the command line, as a child process.

A card that can run for real names its runner in `deploy.real_entry` (a module with --go/--confirm/--seconds/--status,
like fr3.balance.real). The dashboard checks the robot and the person at the e-stop (fr3/RULES.md, Deploying), hands
Camera A over (the live picture stream holds it; one process per camera), starts the runner, shows its status file,
and puts the picture stream back when it ends. Stop sends Ctrl-C: the runner eases back to level home itself.

Every run, from here or the command line, is one line in fr3/policies/<id>/runs.jsonl (written by the runner).
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import paths

HOST = "192.168.57.2"
PORTS = {"xmlrpc": 20003, "cnde": 20005, "udp": 20007, "tcp": 8080}
CONFIRM = "at the e-stop"
STATUS = paths.ROOT / "out" / "fr3" / "dash" / "real-status.json"
LOGS = paths.ROOT / "out" / "fr3" / "dash" / "real-runs"
MAX_S = 120.0
STREAM = [sys.executable, "-m", "fr3.cams.stream", "--only", "elp-a"]


class Robot:
    """The arm's state, read every few seconds on a thread so the page never waits on the network."""

    def __init__(self, host=HOST, every=3.0, read=None, busy=None, idle_after=120.0, watch=None):
        # busy(): True while a run holds the controller's one state stream; then this does not read (a second
        # stream times out, 2026-12-06). It also stops reading when nobody has asked for `idle_after` s.
        # watch (fr3.dash.hardware.Watch): then it reads exactly while the watcher sees the robot on and free, asked or
        # not, and says what the watcher says when the robot is off, starting, or used by another program.
        self.host, self.every, self._read, self.busy, self.idle_after = host, every, read, busy, idle_after
        self.watch = watch
        self.asked = time.time()
        self.s, self.why, self.t = None, "Not checked yet", 0.0
        self._on = True
        threading.Thread(target=self._loop, daemon=True, name="robot-state").start()

    def _loop(self):
        while self._on:
            if not (self.busy and self.busy()) and self._wanted():
                self.poll()
            time.sleep(self.every)

    def _wanted(self) -> bool:
        if self.watch is None:
            return time.time() - self.asked < self.idle_after
        return self.watch.robot["stage"] == "on" and self.watch.arm_free()  # looked again: a run may have just begun

    def _away(self) -> str:
        """The watcher's words when the robot is not on and free, else ""."""
        if self.watch is None or self.watch.robot["stage"] == "on":
            return ""
        return self.watch.robot["text"]

    def poll(self):
        try:
            read = self._read
            if read is None:
                from fr3.comms.jog_in import read
            s = read(self.host, PORTS)
            bad = [w for w, v in (("fault", s["main_code"]), ("e-stop pressed", s["emergency_stop"]),
                                  ("collision", s["collision_state"])) if v] + ([] if s["rbt_enable_state"] else ["disabled"])
            self.s, self.why, self.t = s, ", ".join(bad), time.time()
        except Exception as e:  # noqa: BLE001 - not there is an answer too
            self.s, self.why, self.t = None, f"Not connected ({type(e).__name__}: {str(e)[:80]})", time.time()

    @property
    def ok(self) -> bool:
        self.asked = time.time()
        if self.busy and self.busy():
            return True  # a run has the arm: its own client watches faults
        if self._away():
            return False
        return self.s is not None and not self.why and time.time() - self.t < 15

    def text(self) -> str:
        if self.busy and self.busy():
            return "In use by the run"
        if self._away():
            return self._away()
        if self.s is None and self.why == "Not checked yet":
            return "On, reading its state"
        return "Connected, no fault" if self.ok else (self.why or "Not connected")


def real_calibration():
    """The newest passing real calibration of Camera A, or None."""
    try:
        from fr3.cams.ball import newest_calibration
        return newest_calibration()
    except FileNotFoundError:
        return None


class RealRun:
    def __init__(self):
        self.proc, self.card, self.t0, self.log, self.last = None, None, 0.0, None, None
        self._stream_was, self.claim = False, 0.0

    @property
    def taking(self) -> bool:
        """Handing the camera over to a run that is starting: nobody else may start a stream now."""
        return time.time() - self.claim < 15.0

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, card: dict, seconds: float = MAX_S):
        if self.running:
            raise PermissionError("a real run is going already")
        entry = (card.get("deploy") or {}).get("real_entry")
        if not entry:
            raise PermissionError("this policy has no real runner (deploy.real_entry)")
        self.claim = time.time()
        self._stream_was = self._stop_stream()
        LOGS.mkdir(parents=True, exist_ok=True)
        STATUS.unlink(missing_ok=True)
        self.log = LOGS / (time.strftime("%Y%m%d-%H%M%S") + f"-{card['id']}.log")
        cmd = [sys.executable, "-m", entry, "--go", "--confirm", CONFIRM, "--seconds", str(float(seconds)),
               "--policy", card["id"], "--status", str(STATUS)]
        self.proc = subprocess.Popen(cmd, cwd=paths.ROOT, stdout=open(self.log, "w"), stderr=subprocess.STDOUT,
                                     env={**os.environ, "PYTHONPATH": str(paths.ROOT)})
        self.card, self.t0, self.last = card, time.time(), None
        threading.Thread(target=self._wait, daemon=True, name="real-run").start()

    def _wait(self):
        p = self.proc
        p.wait()
        tail = [x for x in self.log.read_text(errors="replace").splitlines() if x.strip()][-3:] if self.log else []
        self.last = {"ended": time.time(), "id": self.card["id"], "name": self.card.get("name"), "target": "real", "code": p.returncode,
                     "why": next((x.split("stopped: ", 1)[1] for x in tail if x.startswith("stopped: ")), tail[-1] if tail else ""),
                     "seconds": round(time.time() - self.t0, 1), "log": str(self.log.relative_to(paths.ROOT))}
        if self._stream_was:
            self._start_stream()

    def stop(self):
        if self.running:
            self.proc.send_signal(signal.SIGINT)  # the runner eases home and leaves servo mode

    def state(self) -> dict | None:
        if not self.running:
            return None
        try:
            st = json.loads(STATUS.read_text())
        except (OSError, ValueError):
            st = {}
        kept = st.get("kept_s")
        return {"id": self.card["id"], "name": self.card.get("name"), "target": "real",
                "seconds": round(time.time() - self.t0, 1), "beats": st.get("beats"),
                "ball": None if "ball_on" not in st else {"on": st["ball_on"], "s": kept or 0.0, "best_s": kept or 0.0,
                                                          "drops": 0, "off_mm": st.get("off_mm")},
                "phase": st.get("phase", "starting")}

    # -- the camera: one process at a time -------------------------------------------------------------------
    @staticmethod
    def _stop_stream() -> bool:
        r = subprocess.run(["pkill", "-INT", "-f", "fr3.cams.stream"], capture_output=True)
        if r.returncode == 0:
            time.sleep(2.0)
            return True
        return False

    @staticmethod
    def _start_stream():
        subprocess.Popen(STREAM, cwd=paths.ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         env={**os.environ, "PYTHONPATH": str(paths.ROOT)}, start_new_session=True)


def runs(pid: str, base: Path | None = None, n: int = 20) -> list[dict]:
    """The newest `n` runs of a policy, newest first."""
    f = (base or paths.POLICIES) / pid / "runs.jsonl"
    if not f.exists():
        return []
    out = []
    for line in f.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out[::-1][:n]
