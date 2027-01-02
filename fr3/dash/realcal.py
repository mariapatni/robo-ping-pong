"""Calibrates the real cameras from the dashboard: the same programs as the command line, as a child process.

Two cameras plugged in -> fr3.cams.stereo_calib (both at once); one -> fr3.cams.calibrate for that camera. Like a real
policy run (realrun.RealRun): the page checks the robot and the person at the e-stop, the picture stream hands the
cameras over, the program runs with --go --confirm, its log is read for progress, Stop sends Ctrl-C (StopMotion), and
the picture stream comes back when it ends. A calibration started from a terminal counts too: it blocks a new one,
shows on the page, and Stop reaches it.

The calibration itself sets every camera to auto exposure and puts each back afterwards (fr3.cams.exposure).
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import paths
from .realrun import CONFIRM, LOGS

PROGRAMS = r"fr3\.cams\.(stereo_calib|calibrate)"
RUNNER = r"^[^ ]*python[0-9.]* (.* )?-m " + PROGRAMS + r" .*--go"
POSE = re.compile(r"^\s+p(\d+)-w\d+:")          # two cameras: "  p07-w180: elp-a: tag 9 30 px; ..."
VIEW = re.compile(r"^\s+view-\d+\.jpg")          # one camera: "  view-08.jpg (wrist 0): tag 8 41 px" (it re-plans as it goes)
LABELS = {"elp-a": "Camera A", "elp-b": "Camera B"}


def find_calibrations() -> list[int]:
    """Pids of real calibrations now going, whoever started them."""
    r = subprocess.run(["pgrep", "-f", "--", RUNNER], capture_output=True, text=True)
    return [int(x) for x in r.stdout.split() if x.strip().isdigit() and int(x) != os.getpid()]


def command(cams: dict, find: bool) -> list[str]:
    """The program for the cameras plugged in ({label: unique id})."""
    if len(cams) >= 2:
        cmd = [sys.executable, "-m", "fr3.cams.stereo_calib"]
    elif len(cams) == 1:
        (lab, uid), = cams.items()
        cmd = [sys.executable, "-m", "fr3.cams.calibrate", "--cam", uid, "--label", lab]
    else:
        raise PermissionError("no camera is plugged in")
    return cmd + (["--find"] if find else []) + ["--go", "--confirm", CONFIRM, "--quiet"]


def progress(lines: list[str]) -> dict:
    """What the program's log says so far: poses done of planned, its phase, and its verdict once it ends."""
    total = done = views = 0
    phase, verdict, cams, looked = "starting", None, {}, False
    for x in lines:
        if m := re.search(r"(\d+) find poses", x):
            total += int(m.group(1))
            phase = "finding the cameras"
        elif m := re.search(r"look: (\d+) poses planned", x):
            if not looked:  # the plan; the one-camera program re-plans the rest later, which is not more poses
                total += int(m.group(1))
            looked = True
            phase = "photographing the tags"
        elif m := POSE.match(x):
            done, views = max(done, int(m.group(1))), views + 1
        elif VIEW.match(x):
            views += 1
        elif x.startswith(("solve", "elp-a:", "elp-b:", "agreement")):
            phase = "solving"
        if m := re.match(r"(elp-[ab]): joint held out ([\d.]+) px / ([\d.]+) mm \((PASS|FAIL)\)", x):
            cams[m.group(1)] = {"px": float(m.group(2)), "mm": float(m.group(3)), "pass": m.group(4) == "PASS"}
        if x.startswith(("PASS", "FAIL")):
            verdict = x
        if m := re.search(r"ray gap median ([\d.]+) mm", x):
            gap = float(m.group(1))
            if "joint held_out" in x:
                cams["gap_mm"] = gap
    if not done:  # one camera: about two pictures (wrist 0 and 180) per planned pose
        done = views // 2
    return {"phase": phase, "poses_done": min(done, total) if total else done, "poses_total": total, "pictures": views,
            "verdict": verdict, "cameras": cams}


def newest(calib_dir: Path | None = None) -> dict:
    """{label: the newest real calibration of that camera: session, made, pass, px, mm}."""
    out = {}
    for f in sorted((calib_dir or paths.CALIBRATION).glob("*.json"), reverse=True):
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        lab, r = (d.get("settings") or {}).get("camera"), d.get("result") or {}
        if d.get("kind") != "real" or lab not in LABELS or lab in out or "camera_in_base" not in r or not paths.made_here(d):
            continue
        gap = ((d.get("stereo") or {}).get("agreement") or {}).get("joint", {}).get("held_out") or {}
        out[lab] = {"file": f.name, "session": d.get("session"), "made": d.get("made"), "pass": bool(r.get("pass")),
                    "px": r.get("px"), "mm": r.get("mm"), "gap_mm": gap.get("gap_median_mm")}
    return out


class RealCal:
    """One real calibration at a time, and never with a real policy run (busy() says when one holds the arm)."""

    def __init__(self, busy=lambda: False, on_end=None, find=None, start_stream=None, stop_stream=None):
        from .realrun import RealRun
        self.busy, self.on_end = busy, on_end or (lambda: None)
        self._find = find or find_calibrations
        self._stop_stream = stop_stream or RealRun._stop_stream
        from .hardware import clear_orphans
        self._clear_orphans = clear_orphans if stop_stream is None else (lambda: [])
        self.proc, self.log, self.t0, self.last, self.claim, self.cams = None, None, 0.0, None, 0.0, {}
        self._lock, self._others, self._others_t = threading.Lock(), [], 0.0

    def others(self) -> list[int]:
        if time.time() - self._others_t > 1.0:
            mine = self.proc.pid if self.mine else None
            self._others, self._others_t = [p for p in self._find() if p != mine], time.time()
        return self._others

    @property
    def mine(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    @property
    def running(self) -> bool:
        return self.mine or bool(self.others())

    @property
    def taking(self) -> bool:
        return time.time() - self.claim < 15.0

    def start(self, cams: dict, find: bool = False):
        if not self._lock.acquire(blocking=False):
            raise PermissionError("a calibration is starting already")
        try:
            self._others_t = 0.0
            if self.running:
                raise PermissionError("a calibration is going already")
            if self.busy():
                raise PermissionError("a policy is running on the real arm: stop it first")
            cmd = command(cams, find)
            self.claim = time.time()
            self._stop_stream()
            self._clear_orphans()  # a camera helper left by a program that died holds its camera: no pictures (12-20)
            LOGS.mkdir(parents=True, exist_ok=True)
            self.log = LOGS / (time.strftime("%Y%m%d-%H%M%S") + "-calibrate.log")
            self.proc = subprocess.Popen(cmd, cwd=paths.ROOT, stdout=open(self.log, "w"), stderr=subprocess.STDOUT,
                                         env={**os.environ, "PYTHONPATH": str(paths.ROOT), "PYTHONUNBUFFERED": "1"})
            self.t0, self.last, self.cams = time.time(), None, dict(cams)
            threading.Thread(target=self._wait, daemon=True, name="real-calibration").start()
        finally:
            self._lock.release()

    def _lines(self) -> list[str]:
        try:
            return [x for x in self.log.read_text(errors="replace").splitlines() if x.strip() and not x.startswith("objc[")]
        except (OSError, AttributeError):
            return []

    def _wait(self):
        p = self.proc
        p.wait()
        lines = self._lines()
        pr = progress(lines)
        why = pr["verdict"] or next((x for x in reversed(lines) if "Error" in x or "refusing" in x or "not ready" in x),
                                    lines[-1] if lines else "it ended without a word")
        self.last = {"ended": time.time(), "code": p.returncode, "pass": p.returncode == 0 and bool(pr["verdict"]) and pr["verdict"].startswith("PASS"),
                     "why": why, "seconds": round(time.time() - self.t0, 1), "cameras": pr["cameras"],
                     "log": str(self.log.relative_to(paths.ROOT)) if self.log.is_relative_to(paths.ROOT) else str(self.log)}
        self.claim = 0.0
        self.on_end()

    def stop(self):
        if self.mine:
            self.proc.send_signal(signal.SIGINT)  # Ctrl-C: StopMotion, cameras closed, exposure put back
        for pid in self.others():
            try:
                os.kill(pid, signal.SIGINT)
            except OSError:
                pass

    def state(self) -> dict:
        run = None
        if self.running:
            if self.mine:
                lines = self._lines()
                run = {**progress(lines), "seconds": round(time.time() - self.t0, 1), "mine": True,
                       "cameras_used": [LABELS.get(k, k) for k in self.cams], "tail": lines[-4:]}
            else:
                run = {"phase": "started elsewhere (pid " + ", ".join(map(str, self.others())) + ")", "mine": False,
                       "poses_done": 0, "poses_total": 0, "verdict": None, "cameras": {}, "tail": []}
        return {"running": run, "last": self.last, "newest": newest()}
