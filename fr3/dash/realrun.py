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
import shlex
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


# A real runner's command line (pgrep -f), started from here or a terminal. It must be python itself: a shell whose
# command text merely mentions a runner (zsh -c "... -m fr3.balance.real --go") matched before.
RUNNER = r"^[^ ]*python[0-9.]* (.* )?-m fr3\.[a-z_.]+ .*--go"


def stereo_calibration() -> str | None:
    """The newest two-camera calibration's session, if both cameras passed (what fr3.bounce.real will use)."""
    try:
        from fr3.cams.ball_agree import newest_stereo
        session, recs = newest_stereo()
    except Exception:  # noqa: BLE001 - none yet
        return None
    return session if all((r.get("result") or {}).get("pass") for r in recs.values()) else None


def find_runners() -> list[int]:
    """Pids of real runners now going, whoever started them."""
    r = subprocess.run(["pgrep", "-f", "--", RUNNER], capture_output=True, text=True)
    from .realcal import find_calibrations  # a calibration also runs "-m fr3.cams.... --go": it is not a policy run
    cal = set(find_calibrations())
    return [int(x) for x in r.stdout.split() if x.strip().isdigit() and int(x) != os.getpid() and int(x) not in cal]


class RealRun:
    """One real run at a time. Two Deploy clicks a second apart both started a runner (2026-12-06): the second crashed
    on the controller's one state stream and this kept the crashed one, so the page lost the live run and its Stop.
    Now start() is locked, and a runner this did not start (an orphan, or one from a terminal) counts as running:
    it blocks a new run, shows on the page, and Stop reaches it."""

    def __init__(self, find=None):
        self.proc, self.card, self.t0, self.log, self.last = None, None, 0.0, None, None
        self._stream_was, self.claim, self.endless = False, 0.0, False
        self._lock, self._find, self._others, self._others_t = threading.Lock(), find or (lambda: find_runners()), [], 0.0

    def others(self) -> list[int]:
        """Runners going that this did not start; looked up at most once a second."""
        if time.time() - self._others_t > 1.0:
            mine = self.proc.pid if self.proc is not None and self.proc.poll() is None else None
            self._others, self._others_t = [p for p in self._find() if p != mine], time.time()
        return self._others

    @property
    def taking(self) -> bool:
        """Handing the camera over to a run that is starting: nobody else may start a stream now."""
        return time.time() - self.claim < 15.0

    @property
    def mine(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    @property
    def running(self) -> bool:
        return self.mine or bool(self.others())

    def start(self, card: dict, seconds: float = MAX_S, endless: bool = False):
        entry = (card.get("deploy") or {}).get("real_entry")
        if not entry:
            raise PermissionError("this policy has no real runner (deploy.real_entry)")
        if not self._lock.acquire(blocking=False):
            raise PermissionError("a real run is starting already")
        try:
            if self.mine:
                raise PermissionError("a real run is going already")
            self._others_t, self.endless = 0.0, endless  # no time limit (the Longest bounce page)
            if self.others():
                raise PermissionError(f"another real run is going (pid {', '.join(map(str, self.others()))}): stop it first")
            self._start(card, entry, seconds)
        finally:
            self._lock.release()

    def _start(self, card: dict, entry: str, seconds: float):
        self.claim = time.time()
        self._stream_was = self._stop_stream()
        LOGS.mkdir(parents=True, exist_ok=True)
        STATUS.unlink(missing_ok=True)
        self.log = LOGS / (time.strftime("%Y%m%d-%H%M%S") + f"-{card['id']}.log")
        cmd = [sys.executable, "-m", entry, "--go", "--confirm", CONFIRM, "--seconds", str(float(seconds)),
               "--policy", card["id"], "--status", str(STATUS)]
        if self.endless:
            cmd.append("--endless")
        if (card.get("deploy") or {}).get("exposure"):  # a dim room: the cameras' exposure, as on the command line
            cmd += ["--exposure", str(int(card["deploy"]["exposure"]))]
        self.proc = subprocess.Popen(cmd, cwd=paths.ROOT, stdout=open(self.log, "w"), stderr=subprocess.STDOUT,
                                     env={**os.environ, "PYTHONPATH": str(paths.ROOT)})
        self.card, self.t0, self.last = card, time.time(), None
        threading.Thread(target=self._wait, daemon=True, name="real-run").start()

    def _wait(self):
        p = self.proc
        p.wait()
        tail = [x for x in self.log.read_text(errors="replace").splitlines() if x.strip()][-3:] if self.log else []
        self.last = {"ended": time.time(), "id": self.card["id"], "name": self.card.get("name"), "target": "real", "code": p.returncode, "endless": self.endless,
                     "why": next((x.split("stopped: ", 1)[1] for x in tail if x.startswith("stopped: ")), tail[-1] if tail else ""),
                     "seconds": round(time.time() - self.t0, 1), "log": str(self.log.relative_to(paths.ROOT))}
        if self._stream_was:
            self._start_stream(self._stream_was)

    def stop(self):
        if self.mine:
            self.proc.send_signal(signal.SIGINT)  # the runner eases home and leaves servo mode
        for pid in self.others():  # Ctrl-C does the same for a runner this did not start
            try:
                os.kill(pid, signal.SIGINT)
            except OSError:
                pass

    @staticmethod
    def status() -> dict:
        """What the runner last wrote about itself, {} if nothing."""
        try:
            return json.loads(STATUS.read_text())
        except (OSError, ValueError):
            return {}

    def state(self) -> dict | None:
        if not self.running:
            return None
        st = self.status()
        kept = st.get("kept_s")
        if self.mine:
            pid, name, secs = self.card["id"], self.card.get("name"), round(time.time() - self.t0, 1)
        else:  # its status file is ours only if this page started it once; else its numbers are missing
            pid, name, secs = None, "A real run this page did not start (pid " + ", ".join(map(str, self.others())) + ")", st.get("t", 0.0)
        return {"id": pid, "name": name, "target": "real",
                "seconds": secs, "beats": st.get("beats"),
                "ball": None if "ball_on" not in st else {"on": st["ball_on"], "s": kept or 0.0, "best_s": kept or 0.0,
                                                          "drops": 0, "off_mm": st.get("off_mm")},
                "phase": st.get("phase", "starting"), "hits": st.get("hits")}

    # -- the camera: one process at a time -------------------------------------------------------------------
    @staticmethod
    def _stop_stream():
        """Stop the picture stream (one process per camera); returns the command lines it ran with, to start again."""
        r = subprocess.run(["pgrep", "-f", r"^[^ ]*python[0-9.]* (.* )?-m fr3\.cams\.stream"], capture_output=True, text=True)
        cmds = []
        for pid in r.stdout.split():
            c = subprocess.run(["ps", "-o", "command=", "-p", pid], capture_output=True, text=True).stdout.strip()
            if c and shlex.split(c) not in cmds:  # one of each: copies were all started again, one more every run
                cmds.append(shlex.split(c))
        if subprocess.run(["pkill", "-INT", "-f", "fr3.cams.stream"], capture_output=True).returncode == 0:
            time.sleep(2.0)
        return cmds

    @staticmethod
    def _start_stream(cmds=None):
        """The stream as it was (both cameras, by unique id): STREAM (Camera A alone) only when nothing was running.
        2026-12-09: restarting with STREAM after a bounce run left the dashboard with Camera A only."""
        for cmd in (cmds if isinstance(cmds, list) and cmds else [STREAM]):
            subprocess.Popen(cmd, cwd=paths.ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             env={**os.environ, "PYTHONPATH": str(paths.ROOT)}, start_new_session=True)


class SimBounce:
    """A bounce policy played in its own sim (fr3.bounce.loop: its cameras, ball and controller), from the Deploy menu. The
    dashboard's own sim cannot: it wants .act(obs) six times a tick, and a bounce policy brings its whole controller.
    Its pictures are the Live page's "Bounce (sim, on loop)". Nothing here reaches the arm."""

    def __init__(self, spawn=None):
        self.proc, self.card, self.t0, self.last = None, None, 0.0, None
        self._spawn = spawn or (lambda pid: subprocess.Popen(
            [sys.executable, "-m", "fr3.bounce.loop", "--id", pid], cwd=paths.ROOT, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, env={**os.environ, "PYTHONPATH": str(paths.ROOT)}))

    @property
    def running(self) -> bool:
        if self.proc is not None and self.proc.poll() is not None:
            self._ended(f"The sim stopped by itself (code {self.proc.returncode})")
        return self.proc is not None

    def start(self, card: dict):
        self.stop("Replaced")
        self.proc, self.card, self.t0, self.last = self._spawn(card["id"]), card, time.time(), None

    def stop(self, why="Stopped by you"):
        if not self.running:
            return
        self.proc.terminate()
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self._ended(why)

    def _ended(self, why):
        self.last = {"ended": time.time(), "id": self.card["id"], "name": self.card.get("name"), "target": "sim", "why": why,
                     "seconds": round(time.time() - self.t0, 1), "beats": None, "ball": None}
        self.proc = None

    def state(self) -> dict | None:
        return {"id": self.card["id"], "name": self.card.get("name"), "target": "sim", "beats": None, "ball": None,
                "seconds": round(time.time() - self.t0, 1)} if self.running else None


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
