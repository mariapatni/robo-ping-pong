"""The streamed sim, the calibration session and the running policy.

One thread owns MuJoCo: physics, rendering and the arm's commands all happen
there, so nothing races. It renders a camera only while a page asks for it,
and sleeps when nobody is watching and nothing is running.

The calibration session starts uncalibrated. In the sim, each session hides
the camera at a slightly different place (and the marker slightly off where
the settings say), and the calibration has to find both.
"""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from concurrent.futures import Future
from pathlib import Path

import numpy as np

from fr3.balance.ball import Ball, dress
from fr3.balance.beats import Beats

from fr3.sim import spec as S

from . import calib, hardware, paths, realcal, realrun, runtime
from .paths import read_json, write_json
from .robot import Arm, Limiter

CTL_DT = 0.01
SIZES = {"main": (960, 720, 12.0), "thumb": (320, 240, 4.0)}  # width, height, frames a second
WATCH_S = 2.5  # a camera is watched if it was asked for this recently
SENSOR = (1280, 960)  # the simulated camera's pixels, for calibration
NOISE_PX = 0.35
VIEWS, HELD_OUT = 18, 5
MIN_VIEWS, ENOUGH_VIEWS = 8, 12  # fewer than the first fails; past the second, a dead end is not worth backing out of
MOVE_DEG_S = 100.0
CAL_DEG_S, CAL_DEG_S2 = 30.0, 60.0  # calibration moves slowly and smoothly: top speed and acceleration of any joint
SETTLE_S, SETTLE_MAX_S = 0.5, 10.0  # rest before each calibration picture: default, and the most allowed; 0 = no rest
WATCHDOG_S = 0.5  # a policy silent for this long is stopped
FAMILIES = {"STag": 1 << 13, "ArUco": 1024}  # family -> how many ids it can have
MOUNTS = {"racket-holder": "Racket holder, hitting side", "racket-holder-back": "Racket holder, lid (56 mm, id 9)", "paddle-back": "Back of the paddle", "wrist-bracket": "Bracket on the wrist"}
# how far a marker may really be from where its mount puts it: m, deg. The holder's is printed on and
# located by the flange's ring and pin; the others are stuck on by hand.
MOUNT_SLOP = {"racket-holder": (0.0003, 0.3), "racket-holder-back": (0.0008, 1.0)}
DEFAULT_SETTINGS = {"family": "STag", "id": S.HOLDER_TAG_ID, "size_mm": S.HOLDER_TAG_MM, "mount": "racket-holder", "camera": "front",
                    "settle_s": SETTLE_S}
BALL_NOISE, BALL_LATE = 0.001, 3  # m (one sigma) and control steps: how well and how late the sim's cameras see the ball
BALL_BACK_S = 1.5  # a dropped ball is put back after this long, as a person would
BALL_START, BALL_PUSH = 0.02, 0.10  # m from the centre, m/s
REAL_CAL_TEXT = {"robot": "Robot connected, no fault", "cameras": "Cameras plugged in",
                 "free": "Nothing else is using the arm", "person": "Someone is at the e-stop"}
GATE_TEXT = {"calibrated": "Calibrated this session", "still": "Camera has not moved since",
             "sim": "Passed its sim check", "robot": "Robot connected, no fault",
             "person": "Someone is at the e-stop", "runner": "Has a real runner and debug recorder"}


def clean_settings(s: dict, cams: list[str]) -> dict:
    """Settings as typed by a person, or ValueError saying what is wrong."""
    if not isinstance(s, dict):
        raise ValueError("settings must be an object")
    fam, mount, cam = s.get("family"), s.get("mount"), s.get("camera")
    if fam not in FAMILIES:
        raise ValueError("marker family must be STag or ArUco")
    if mount not in MOUNTS:
        raise ValueError("choose where the marker is mounted")
    if cam not in cams:
        raise ValueError("choose a camera to calibrate")
    try:
        mid, size = int(s.get("id")), float(s.get("size_mm"))
        settle = float(s.get("settle_s", SETTLE_S))  # sessions saved before this existed do not have it
    except (TypeError, ValueError, OverflowError):
        raise ValueError("id, size and settle time must be numbers") from None
    if not 0 <= mid < FAMILIES[fam]:
        raise ValueError(f"{fam} ids go from 0 to {FAMILIES[fam] - 1}")
    if not (20 <= size <= 400):
        raise ValueError("marker size must be 20 to 400 mm")
    if not (0 <= settle <= SETTLE_MAX_S):
        raise ValueError(f"settle time must be 0 to {SETTLE_MAX_S:g} s")
    return {"family": fam, "id": mid, "size_mm": size, "mount": mount, "camera": cam, "settle_s": settle}


def mount_T(mount: str) -> np.ndarray:
    """Where the marker sits on the flange by design; its printed face looks along +z."""
    if mount == "wrist-bracket":
        return calib.se3([0.07, 0.0, 0.0], [0, np.pi / 2, 0])
    if mount == "racket-holder":
        return calib.se3(S.HOLDER_TAG_POS, [np.pi / 2, 0, 0])  # printed on the holder, looks along -y like the hitting face
    if mount == "racket-holder-back":
        return calib.se3(S.BACK_TAG_POS, [-np.pi / 2 - np.arctan(S.BACK_TAG_TILT), 0, 0])  # on the lid, looks along +y
    return calib.se3([0.0, 0.012, 0.135], [-np.pi / 2, 0, 0])  # the paddle's face looks along -y



class Runner:
    """The policy on its own thread, so one that hangs cannot freeze Stop."""

    def __init__(self, obj):
        self.obj, self.goal, self.error, self.asked, self.busy = obj, None, "", 0.0, False
        self.think: deque = deque(maxlen=400)  # s, wall clock inside act()
        self._in: queue.Queue = queue.Queue()
        threading.Thread(target=self._run, name="policy", daemon=True).start()

    def ask(self, what, obs):
        self.busy, self.asked = True, time.monotonic()
        self._in.put((what, obs))

    def stop(self):
        self._in.put(None)

    def _run(self):
        while (item := self._in.get()) is not None:
            try:
                if item[0] == "reset":
                    if hasattr(self.obj, "reset"):
                        self.obj.reset(item[1])
                else:
                    t0 = time.perf_counter()
                    goal = np.asarray(self.obj.act(item[1]), float)
                    self.think.append(time.perf_counter() - t0)
                    self.goal = goal
            except Exception as e:
                self.error = f"{type(e).__name__}: {e}"
            self.busy = False


class World:
    def __init__(self, scene: Path | None = None, cameras: Path | None = None, calibration_dir: Path | None = None,
                 policies_dir: Path | None = None, seed: int | None = None):
        self.scene = Path(scene or paths.SCENE)
        self.cameras_file = Path(cameras or paths.CAMERAS)
        self.cal_dir = Path(calibration_dir or paths.CALIBRATION)
        self.policies_dir = Path(policies_dir or paths.POLICIES)
        self.rng = np.random.default_rng(seed)
        self.lock = threading.RLock()
        self.arm: Arm | None = None
        self.error = "sim model not built yet"
        self._tried = None
        self._q: queue.Queue = queue.Queue()
        self._watch: dict[tuple, float] = {}
        self._frames: dict[tuple, tuple[int, bytes]] = {}
        self._last_render: dict[tuple, float] = {}
        self._renderers: dict = {}
        self._fresh = threading.Condition()
        self._stop = threading.Event()
        self._checks: dict[str, dict] = {}
        self._checking: set[str] = set()
        self.policy = None  # the running one
        self.simbounce = realrun.SimBounce()  # a bounce policy in its own sim
        self.last_run = None
        self.real, self._robot = realrun.RealRun(), None
        # The real cameras' calibration (fr3/dash/realcal.py): never at the same time as a real policy run.
        self.realcal = realcal.RealCal(busy=lambda: self.real.running or self.real.taking, on_end=self._stream_back)
        # Notices the robot and cameras coming and going (fr3/dash/hardware.py). Started by the server, not by tests.
        self.hw = hardware.Watch(busy=lambda: self.real.running or self.real.taking or self.realcal.running or self.realcal.taking)
        self.job = None  # the calibration generator
        self.render_fault = ""
        self.settings = {**DEFAULT_SETTINGS, **self._last_settings()}
        self._new_session()
        self.thread = threading.Thread(target=self._loop, name="fr3-sim", daemon=True)

    # -- from other threads ------------------------------------------------------

    def start(self):
        self.thread.start()
        return self

    def close(self):
        self._stop.set()
        self.simbounce.stop("The dashboard closed")
        if self.thread.is_alive():
            self.thread.join(timeout=5)

    def call(self, fn, timeout=15.0):
        """Run `fn` on the sim thread and return (or raise) what it did."""
        if not self.thread.is_alive():
            raise ValueError("the sim is not running")
        f: Future = Future()
        self._q.put((fn, f))
        return f.result(timeout)

    def cameras(self) -> list[dict]:
        cams = read_json(self.cameras_file, [])
        return [c for c in cams if isinstance(c, dict) and paths.valid_id(c.get("id"))] if isinstance(cams, list) else []

    def sim_cameras(self) -> list[str]:
        return [c["id"] for c in self.cameras() if c.get("kind") == "sim"]

    def frame(self, cam_id: str, size: str, after: int = -1, wait: float = 0.0):
        """(number, jpeg) newer than `after`, or None. Asking is what makes it render."""
        key = (cam_id, size)
        with self._fresh:
            self._watch[key] = time.monotonic()
            end = time.monotonic() + wait
            while True:
                got = self._frames.get(key)
                if got and got[0] != after:
                    return got
                left = end - time.monotonic()
                if left <= 0:
                    return None
                self._fresh.wait(left)
                self._watch[key] = time.monotonic()

    # -- session -----------------------------------------------------------------

    def _last_settings(self) -> dict:
        for p in sorted(self.cal_dir.glob("*.json"), reverse=True):
            s = (read_json(p, {}) or {}).get("settings")
            try:
                return clean_settings(s, self.sim_cameras())
            except ValueError:
                continue
        return {}

    def _new_session(self):
        base = time.strftime("%Y%m%d-%H%M%S")
        n, sid = 1, base
        while (self.cal_dir / f"{sid}.json").exists() or sid == getattr(self, "session", None):
            n += 1
            sid = f"{base}-{n}"
        self.session = sid
        self.cal = {"status": "uncalibrated", "why": "A new session: the camera may have moved", "progress": 0.0,
                    "step": "", "result": None, "views": 0, "skipped": 0}
        self.camera_moves = 0
        self.truth = None
        if self.arm is not None:
            self._hide_truth(first=True)

    def _hide_truth(self, first: bool):
        """Put the camera (and marker) somewhere only the sim knows."""
        a, cam = self.arm, self._cal_camera()
        if cam < 0:
            self.truth = None
            return
        if first:
            a.m.cam_pos[:], a.m.cam_quat[:] = self._cam_pos0, self._cam_quat0
        r = self.rng
        dp, dr = (r.uniform(-0.04, 0.04, 3), r.uniform(-4, 4, 3)) if first else (r.uniform(-0.05, 0.05, 3), r.uniform(-4, 4, 3))
        if not first:  # a knock you can see
            dp += np.sign(dp) * 0.02
            dr += np.sign(dr) * 2
        import mujoco
        dq, out = np.zeros(4), np.zeros(4)
        mujoco.mju_axisAngle2Quat(dq, dr / np.linalg.norm(dr), np.radians(np.linalg.norm(dr)))
        mujoco.mju_mulQuat(out, a.m.cam_quat[cam], dq)
        a.m.cam_quat[cam] = out
        a.m.cam_pos[cam] += dp
        mujoco.mj_forward(a.m, a.data)
        slop, turn = MOUNT_SLOP.get(self.settings["mount"], (0.004, 3.0))
        T_fm = self.truth["T_fm"] if self.truth is not None and not first else \
            mount_T(self.settings["mount"]) @ calib.se3(r.uniform(-slop, slop, 3), np.radians(r.uniform(-turn, turn, 3)))
        self.truth = {"T_bc": self._camera_T(a.data, cam), "T_fm": T_fm}

    def _cal_camera(self) -> int:
        c = next((c for c in self.cameras() if c["id"] == self.settings["camera"]), None)
        return self.arm.camera(c.get("camera", "")) if c and c.get("kind") == "sim" else -1

    def _camera_T(self, d, cam) -> np.ndarray:
        W = np.eye(4)
        W[:3, :3] = d.cam_xmat[cam].reshape(3, 3) @ np.diag([1, -1, -1])  # MuJoCo looks along -z
        W[:3, 3] = d.cam_xpos[cam]
        return calib.inv(self.arm.base_T(d)) @ W

    def _void(self, why: str):
        if self.cal["status"] == "running":
            self.job = None
            self.cal.update(status="void", why=why, progress=0.0)
        elif self.cal["status"] in ("passed", "failed", "void"):
            self.cal.update(status="void", why=why)
            p = self.cal_dir / f"{self.session}.json"
            rec = read_json(p)
            if rec:
                write_json(p, {**rec, "void": why, "voided": time.strftime("%Y-%m-%d %H:%M:%S")})
        if self.policy and self.policy["needs_calibration"]:
            self._end_policy("Stopped: " + why[0].lower() + why[1:])

    # -- requests (each runs on the sim thread) -----------------------------------

    def new_session(self):
        def go():
            if self.policy:
                self._end_policy("Stopped: new session")
            self.job, self.cmd_goal = None, None
            if self.arm is not None:  # it is a sim: the arm starts every session at home
                self.arm.data = self.arm.fresh()
                self.lim = Limiter(self.arm, MOVE_DEG_S, self.arm.q())
            self._new_session()
        self.call(go)

    def set_settings(self, s: dict):
        s = clean_settings(s, self.sim_cameras())

        def go():
            if {**s, "settle_s": 0} == {**self.settings, "settle_s": 0}:
                self.settings = s  # only the settle time, if anything: what was found still stands
                return
            what = "camera" if s["camera"] != self.settings["camera"] else \
                "mount" if s["mount"] != self.settings["mount"] else "marker"
            self.settings = s
            self._void(f"The {what} was changed")
            if self.arm is not None:
                self._hide_truth(first=True)
        self.call(go)

    def move_camera(self):
        def go():
            if self.arm is None or self.truth is None:
                raise ValueError("there is no sim camera to move")
            before = self.truth["T_bc"].copy()
            self._hide_truth(first=False)
            self.camera_moves += 1
            mm, deg = calib._gap(before, self.truth["T_bc"])
            self._void(f"The camera moved ({mm:.0f} mm, {deg:.1f}°)")
        self.call(go)

    def calibrate(self, target: str = "sim", person: bool = False, find: bool = False):
        if target == "real":
            bad = [r for r in self.real_calibration_checklist(person) if not r["ok"]]
            if bad:
                raise PermissionError("; ".join(f"{r['text']}: {r['why'] or 'no'}" for r in bad))
            self.realcal.start(self.hw._uids(), find=bool(find))  # both cameras if both are in, else the one
            return
        if target != "sim":
            raise ValueError("target is sim or real")

        def go():
            if self.arm is None:
                raise ValueError("the sim model is not built yet")
            if self.truth is None:
                raise ValueError(f"the sim has no camera called {self.settings['camera']}")
            if self.policy:
                raise PermissionError("stop the running policy first")
            if self.cal["status"] == "running":
                raise PermissionError("already calibrating")
            self.cal = {"status": "running", "why": "", "progress": 0.0, "step": "plan", "result": None, "views": 0,
                        "skipped": 0, "total": VIEWS}
            self.job = self._calibration()
        self.call(go)

    def cancel_calibration(self):
        if self.realcal.running:
            self.realcal.stop()  # Ctrl-C: the arm stops, the cameras get their exposure back
            return

        def go():
            if self.cal["status"] == "running":
                self.job = None
                self.cal.update(status="uncalibrated", why="Stopped before it finished", step="", progress=0.0)
                self.cmd_goal = None
        self.call(go)

    # -- the checklist -------------------------------------------------------------

    def check_policy(self, card: dict) -> dict:
        """The stored sim check for this exact policy and robot, running one if it is missing."""
        key = card["id"]
        if self.arm is None:
            return {"state": "waiting", "why": self.error}
        fp = runtime.fingerprint(card, self.scene, self.policies_dir)
        with self.lock:
            c = self._checks.get(key)
            if c and c["fp"] == fp:
                return {"state": "pass" if c["ok"] else "fail", "why": c["why"],
                        "fastest_deg_s": c.get("fastest_deg_s")}
            if key in self._checking:
                return {"state": "running", "why": "checking"}
            if self.real.running:  # a check is 20 s of sim: not while the arm needs the Mac
                return {"state": "waiting", "why": "Not checked while the real arm is running"}
            self._checking.add(key)

        def run():
            try:
                res = runtime.sim_check(card, Arm(self.scene), self.policies_dir)
            except Exception as e:
                res = {"ok": False, "why": f"{type(e).__name__}: {e}"}
            with self.lock:
                self._checks[key] = {**res, "fp": fp}
                self._checking.discard(key)
        threading.Thread(target=run, name="sim-check", daemon=True).start()
        return {"state": "running", "why": "checking"}

    @property
    def robot(self) -> realrun.Robot:
        if self._robot is None:
            self._robot = realrun.Robot(busy=lambda: self.real.running or self.realcal.running, watch=self.hw)
        return self._robot

    def _real_checklist(self, card: dict, person: bool) -> list[dict]:
        """For the real arm: a passing real calibration of Camera A, the sim check, the robot, the person."""
        dep, chk = card.get("deploy") or {}, self.check_policy(card)
        rb = self.robot
        if card.get("task") == "bounce":  # both cameras: the newest two-camera calibration, both halves passed
            stereo = realrun.stereo_calibration()
            cal_row = {"key": "calibrated", "ok": stereo is not None, "needed": bool(dep.get("needs_calibration")),
                       "why": f"Two-camera calibration {stereo}" if stereo else "No passing two-camera calibration"}
        else:
            cal = realrun.real_calibration()
            cal_row = {"key": "calibrated", "ok": cal is not None, "needed": bool(dep.get("needs_calibration")),
                       "why": f"Real calibration {cal.stem}" if cal else "No passing real calibration of Camera A"}
        rows = [
            cal_row,
            {"key": "still", "ok": False, "needed": False, "why": "Not watched on the real camera yet: if it moved, calibrate again"},
            {"key": "sim", "ok": chk["state"] == "pass", "needed": True, "state": chk["state"], "why": chk["why"]},
            {"key": "robot", "ok": rb.ok, "needed": True, "why": rb.text()},
            {"key": "person", "ok": bool(person), "needed": True, "why": "" if person else "Tick when someone is there"},
            {"key": "runner", "ok": bool(dep.get("real_entry")), "needed": True,
             "why": dep.get("real_entry") or "This policy has no real runner yet"},
        ]
        for r in rows:
            r["text"] = GATE_TEXT[r["key"]]
        return rows

    def real_calibration_checklist(self, person: bool) -> list[dict]:
        """Before the real arm moves for a calibration: robot, cameras, nothing else on the arm, a person."""
        cams = self.hw._uids()
        names = " and ".join(realcal.LABELS.get(k, k) for k in cams)
        rb = self.robot
        rows = [
            {"key": "robot", "ok": self.realcal.running or rb.ok, "why": rb.text()},
            {"key": "cameras", "ok": bool(cams), "why": (names + (" together" if len(cams) > 1 else " alone")) if cams else "No camera plugged in"},
            {"key": "free", "ok": not (self.real.running or self.realcal.running),
             "why": "A policy is running on the real arm" if self.real.running else "A calibration is going" if self.realcal.running else ""},
            {"key": "person", "ok": bool(person), "why": "" if person else "Tick when someone is there"},
        ]
        for r in rows:
            r["text"] = REAL_CAL_TEXT[r["key"]]
        return rows

    def checklist(self, card: dict, target: str, person: bool) -> list[dict]:
        dep = card.get("deploy") or {}
        need = bool(dep.get("needs_calibration")) and card.get("task") != "bounce"  # its own sim has its own cameras
        real = target == "real"
        if real:
            return self._real_checklist(card, person)
        st, chk = self.cal["status"], self.check_policy(card)
        rows = [
            {"key": "calibrated", "ok": st == "passed" or st == "void", "needed": need,
             "why": "" if st in ("passed", "void") else "Press Calibrate first"},
            {"key": "still", "ok": st == "passed", "needed": need, "why": self.cal["why"] if st == "void" else "" if st == "passed" else "Not calibrated yet"},
            {"key": "sim", "ok": chk["state"] == "pass", "needed": True, "state": chk["state"], "why": chk["why"]},
            {"key": "robot", "ok": False, "needed": real, "why": "Not connected"},
            {"key": "person", "ok": bool(person), "needed": real, "why": "" if person else "Tick when someone is there"},
        ]
        for r in rows:
            r["text"] = GATE_TEXT[r["key"]]
        if st == "void" and not self.cal["why"].startswith("The camera moved"):
            rows[0].update(ok=False, why=self.cal["why"])
        return rows

    def deploy(self, card: dict, target: str, person: bool = False, wait_check: float = 20.0, endless: bool = False):
        """Run a policy, if every rule allows it. Raises PermissionError with the reason."""
        if card is None or card.get("status") != "deployable":
            raise PermissionError("this policy is not deployable")
        if target not in ("sim", "real") or target not in (card.get("deploy") or {}).get("targets", []):
            raise PermissionError("this policy does not run there")
        end = time.monotonic() + wait_check
        while self.check_policy(card)["state"] == "running" and time.monotonic() < end:
            time.sleep(0.05)
        bad = [r for r in self.checklist(card, target, person) if r["needed"] and not r["ok"]]
        if bad:
            raise PermissionError("; ".join(f"{r['text']}: {r['why'] or 'no'}" for r in bad))
        if target == "real":
            if self.policy:
                raise PermissionError("stop the sim policy first")
            self.simbounce.stop("A real run started")  # it takes most of a core: the real loop needs the Mac
            if self.cal["status"] == "running" or self.realcal.running:
                raise PermissionError("calibration is running")
            if endless:
                self.real.start(card, endless=True)  # no time limit (fr3/dash/longest.py)
            else:
                self.real.start(card)  # the runner goes home, waits for a ball, balances, stops; at most 2 minutes
            return
        if self.real.running:
            raise PermissionError("a real run is going: the Mac is kept free for it")
        if card.get("task") == "bounce":
            if self.policy:
                self.call(lambda: self._end_policy("Replaced") if self.policy else None)
            self.simbounce.start(card)
            return
        self.simbounce.stop("Replaced")
        policy = runtime.load(card, self.policies_dir)

        def go():
            if (card.get("deploy") or {}).get("needs_ball") and self.toy is None:
                raise PermissionError("the sim has no ball")
            if self.cal["status"] == "running":
                raise PermissionError("calibration is running")
            # Again, here: the camera may have moved since the check above.
            bad = [r for r in self.checklist(card, target, person) if r["needed"] and not r["ok"]]
            if bad:
                raise PermissionError(bad[0]["text"] + ": " + (bad[0]["why"] or "no"))
            if self.policy:
                self._end_policy("Replaced")
            dep = card["deploy"]
            self.arm.mount_for(dep)  # the racket as this policy knows it; put back when it ends
            self.policy = {"id": card["id"], "name": card.get("name"), "run": Runner(policy), "t": 0.0, "next": 0.0,
                           "dt": 1.0 / float(dep["rate_hz"]), "started": time.time(), "target": target,
                           "cap": float(dep["max_joint_speed_deg_s"]), "needs_calibration": bool(dep.get("needs_calibration"))}
            self.policy["beats"] = Beats(float(dep["beat_ms"]) / 1000) if dep.get("beat_ms") else None
            self.arm.ignore_ball = bool(dep.get("needs_ball"))
            self.policy["ball"] = {"on": False, "since": 0.0, "back": 0.0, "drops": 0, "best": 0.0, "seen": deque(maxlen=BALL_LATE)} \
                if self.arm.ignore_ball else None
            self.policy["late"] = float(dep.get("sim_delay_ms") or 0) / 1000
            self.policy["slow"] = runtime.LateArm(self.policy["late"], CTL_DT, self.arm.q())
            self.lim = Limiter(self.arm, self.policy["cap"], self.arm.q())
            if self.policy["beats"]:
                self.policy["beats"].think = self.policy["run"].think
            self.policy["run"].ask("reset", self._obs())
            self.last_run = None
        self.call(go)

    def _stream_back(self):
        """After a real calibration: the picture stream again, every camera that is in."""
        try:
            self.hw.start_now()
        except ValueError:
            pass  # no camera left plugged in

    def stop_policy(self, why="Stopped by you"):
        if self.real.running:
            self.real.stop()
            return
        self.simbounce.stop(why)
        self.call(lambda: self._end_policy(why) if self.policy else None)

    def _end_policy(self, why):
        p, self.policy = self.policy, None
        p["run"].stop()
        self.arm.ignore_ball = False
        self.arm.mount_for({})
        self.last_run = {"ended": time.time(), "beats": p["beats"].state() if p["beats"] else None, "ball": self._ball_state(p),
                         "id": p["id"], "name": p["name"], "why": why, "seconds": round(p["t"], 1)}
        self.lim = Limiter(self.arm, MOVE_DEG_S, self.arm.q())  # hold exactly here
        self.cmd_goal = None

    def _obs(self):
        a, p = self.arm, self.policy
        cam = None
        if p["needs_calibration"] and self.cal.get("result"):
            cam = np.array(self.cal["result"]["camera_in_base"]["position_m"])
        seen = p["ball"]["seen"] if p["ball"] else None
        return runtime.observation(p["t"], a.q(), a.qd(), a.home, a.home_tool, cam, seen[0] if seen else None, p["late"] or None)

    # -- the ball, for the policies that play with one ------------------------------

    def ball(self, what: str):
        """Push the ball, or put it back on the paddle. Sim only: on the real arm a person does this."""
        def go():
            p = self.policy
            if not p or not p["ball"]:
                raise PermissionError("run a policy that plays with the ball first")
            if what == "push":
                if not p["ball"]["on"]:
                    raise PermissionError("the ball is not on the paddle")
                a = self.rng.uniform(0, 2 * np.pi)
                self.toy.push(self.arm.data, BALL_PUSH * np.array([np.cos(a), np.sin(a)]))
            elif what == "new":
                self._put_ball(p["ball"], p["t"])
            else:
                raise ValueError("push or new")
        self.call(go)

    def _put_ball(self, b, t):
        r, a = BALL_START * np.sqrt(self.rng.random()), self.rng.uniform(0, 2 * np.pi)
        self.toy.put(self.arm.data, [r * np.cos(a), r * np.sin(a)])
        b.update(on=True, since=t)
        b["seen"].clear()

    def _ball_step(self):
        """Put the ball on once the paddle is level, notice when it falls, and see it as a camera would."""
        a, p, b = self.arm, self.policy, self.policy["ball"]
        if not b["on"]:
            if p["t"] >= max(b["back"], 2.2) and np.abs(a.q() - a.home).max() < np.radians(1.0) and np.abs(a.qd()).max() < np.radians(2.0):
                self._put_ball(b, p["t"])
            return
        b["best"] = max(b["best"], p["t"] - b["since"])
        if not self.toy.is_on(a.data):
            b.update(on=False, drops=b["drops"] + 1, back=p["t"] + BALL_BACK_S)
            b["seen"].clear()
            return
        W = a.base_T(a.data)
        x = np.append(W[:3, :3].T @ (self.toy.at(a.data) - W[:3, 3]), 1.0)
        res = self.cal.get("result")
        if p["needs_calibration"] and res and self.truth is not None:  # where the calibration thinks that is
            T = np.eye(4)
            T[:3, :3] = calib.R.from_quat(res["camera_in_base"]["quat_xyzw"]).as_matrix()
            T[:3, 3] = res["camera_in_base"]["position_m"]
            x = T @ calib.inv(self.truth["T_bc"]) @ x
        b["seen"].append(x[:3] + self.rng.normal(0, BALL_NOISE, 3))

    def _ball_state(self, p):
        b = p["ball"]
        if not b:
            return None
        off = float(np.hypot(*self.toy.on_face(self.arm.data)[:2])) if b["on"] else None
        return {"on": b["on"], "s": round(p["t"] - b["since"], 1) if b["on"] else 0.0, "best_s": round(b["best"], 1),
                "drops": b["drops"], "off_mm": None if off is None else round(1e3 * off)}

    # -- what the page shows ---------------------------------------------------------

    def state(self) -> dict:
        a, p = self.arm, self.policy
        return {
            "session": self.session, "model": a is not None, "model_error": self.error,
            "robot": {"connected": self.robot.ok, "text": self.robot.text()}, "mode": "sim",
            "hardware": self.hw.view(),
            "calibration": {**self.cal, "settings": self.settings, "camera_moves": self.camera_moves,
                            "pass_px": calib.PASS_PX, "pass_mm": calib.PASS_MM, "noise_px": NOISE_PX},
            "real_calibration": {**self.realcal.state(), "checklist": self.real_calibration_checklist(False)},
            "policy": self.real.state() if self.real.running else self.simbounce.state() if self.simbounce.running else None if p is None else {
                "id": p["id"], "name": p["name"], "seconds": round(p["t"], 1), "target": p["target"],
                "beats": p["beats"].state() if p["beats"] else None, "ball": self._ball_state(p)},
            "last_run": max([r for r in (self.last_run, self.real.last, self.simbounce.last) if r], key=lambda r: r.get("ended", 0), default=None),
            "joints_deg": None if a is None else [round(float(x), 1) for x in np.degrees(a.q())],
            "mounts": MOUNTS, "families": list(FAMILIES), "render_fault": self.render_fault,
        }

    # -- the sim thread ------------------------------------------------------------------

    def _try_load(self):
        """Pick the scene up when it appears or changes while there is none."""
        try:
            stamp = self.scene.stat().st_mtime_ns
        except OSError:
            self.error = "sim model not built yet"
            return
        if stamp == self._tried:
            return
        self._tried = stamp
        try:
            arm = Arm(self.scene)
        except Exception as e:
            self.error = "sim model does not load yet: " + str(e).splitlines()[0][:160]
            return
        self._install(arm)

    def _install(self, arm: Arm):
        import mujoco
        g = arm.m.vis.global_
        g.offwidth, g.offheight = max(g.offwidth, 960), max(g.offheight, 720)
        for i in range(arm.m.ncam):  # a tracking camera would ignore the hidden pose: pin it where it is
            if arm.m.cam_mode[i] not in (mujoco.mjtCamLight.mjCAMLIGHT_FIXED,) and arm.m.cam_bodyid[i] == 0:
                arm.m.cam_mode[i] = mujoco.mjtCamLight.mjCAMLIGHT_FIXED
                arm.m.cam_pos[i] = arm.data.cam_xpos[i]
                mujoco.mju_mat2Quat(arm.m.cam_quat[i], arm.data.cam_xmat[i])
        for c in self.cameras():  # a better framing than the scene's own, if cameras.json asks for one
            i = arm.camera(c.get("camera", "")) if c.get("kind") == "sim" else -1
            if i >= 0 and arm.m.cam_bodyid[i] == 0 and "pos" in c and "look_at" in c:
                z = np.array(c["pos"], float) - np.array(c["look_at"], float)
                z /= np.linalg.norm(z)
                x = np.cross([0, 0, 1.0], z)
                x /= np.linalg.norm(x)
                arm.m.cam_pos[i] = c["pos"]
                mujoco.mju_mat2Quat(arm.m.cam_quat[i], np.stack([x, np.cross(z, x), z], 1).ravel())
                arm.m.cam_fovy[i] = float(c.get("fovy", arm.m.cam_fovy[i]))
        mujoco.mj_forward(arm.m, arm.data)
        self._cam_pos0, self._cam_quat0 = arm.m.cam_pos.copy(), arm.m.cam_quat.copy()
        dress(arm.m)
        try:
            self.toy = Ball(arm.m)
        except ValueError:  # a scene without one: no ball policies there
            self.toy = None
        self.arm, self.error = arm, ""
        self.lim = Limiter(arm, MOVE_DEG_S, arm.q())
        self.cmd_goal = None
        self._plan_arm = Arm(self.scene).keep_away(0.012)
        self._scratch = self._plan_arm.fresh()
        self._hide_truth(first=True)

    def _loop(self):
        last, next_load = time.monotonic(), 0.0
        while not self._stop.is_set():
            try:
                self._drain()
                now = time.monotonic()
                if self.arm is None:
                    if now > next_load:
                        self._try_load()
                        next_load = now + 2.0
                    self._wait(0.1)
                    last = time.monotonic()
                    continue
                watched = [k for k, t in list(self._watch.items()) if now - t < WATCH_S]
                if not (watched or self.policy or self.job):
                    self._wait(0.1)
                    last = time.monotonic()
                    continue
                behind = min(now - last, 0.1)  # real time; never sprint to catch up
                n = int(behind / CTL_DT)
                last = now - (behind - n * CTL_DT) if n else last
                for _ in range(n):
                    self._control()
                self._render_due(watched)
                self._wait(0.003)
            except Exception as e:  # a bad scene or policy must not kill the thread
                self.render_fault = f"{type(e).__name__}: {e}"
                if self.policy:
                    self._end_policy("Stopped: " + self.render_fault)
                if self.job:
                    self.job = None
                    self.cal.update(status="failed", why=self.render_fault)
                time.sleep(0.2)

    def _wait(self, s):
        try:
            item = self._q.get(timeout=s)
        except queue.Empty:
            return
        self._run(item)

    def _drain(self):
        while True:
            try:
                self._run(self._q.get_nowait())
            except queue.Empty:
                return

    def _run(self, item):
        fn, f = item
        try:
            f.set_result(fn())
        except BaseException as e:
            f.set_exception(e)

    def _control(self):
        a = self.arm
        if self.policy:
            p = self.policy
            run = p["run"]
            if run.error:
                return self._end_policy("Stopped: " + run.error)
            if run.busy and time.monotonic() - run.asked > WATCHDOG_S:
                return self._end_policy("Stopped: the policy took too long")
            if p["ball"]:
                self._ball_step()
            goal, beats = run.goal, p["beats"]
            if beats:  # what it answers waits for the next beat, however quick it was
                if beats.due(p["t"]) and beats.tick(p["t"], run.goal, not run.busy):
                    run.ask("act", self._obs())
                if beats.stop_why():
                    return self._end_policy("Stopped: " + beats.stop_why())
                goal = beats.goal
            elif not run.busy and p["t"] >= p["next"]:
                run.ask("act", self._obs())
                p["next"] = max(p["next"] + p["dt"], p["t"])
            cmd = self.lim.step(goal, CTL_DT) if goal is not None else self.lim.q
            if self.lim.fault:
                return self._end_policy("Stopped: " + self.lim.fault)
            p["t"] += CTL_DT
            cmd = p["slow"].step(cmd)
        else:
            if self.job is not None:
                try:
                    next(self.job)
                except StopIteration:
                    self.job = None
                except Exception as e:
                    self.job, self.cmd_goal = None, None
                    self.cal.update(status="failed", why=str(e) or type(e).__name__, step="done")
            cmd = self.lim.step(self.cmd_goal if self.cmd_goal is not None else self.lim.q, CTL_DT)
        a.advance(a.data, CTL_DT, cmd)
        if self.policy or self.job is not None:
            bad = "the arm touched something" if a.touching(a.data) else \
                "the arm came too close to the table" if a.too_low(a.data) else ""
            if bad and self.policy:
                self._end_policy("Stopped: " + bad)
            elif bad:
                self.job, self.cmd_goal, self.lim = None, None, Limiter(a, MOVE_DEG_S, a.q())
                self.cal.update(status="failed", why=bad.capitalize(), step="done")
        if not np.isfinite(a.data.qpos).all():
            a.data = a.fresh()
            self.lim = Limiter(a, MOVE_DEG_S, a.q())
            if self.policy:
                self._end_policy("Stopped: the simulation blew up")

    # -- calibration, a step at a time so the stream keeps moving -----------------------------

    def _calibration(self):
        a, cam, s, cal = self.arm, self._cal_camera(), dict(self.settings), self.cal
        size = s["size_mm"] / 1000
        K = calib.lens(*SENSOR, float(a.m.cam_fovy[cam]))
        path = yield from self._plan(K, size)  # (pose, is it a view or just on the way)
        poses = [q for q, _ in path]
        cal.update(step="look", total=sum(v for _, v in path), skipped=0)
        T_bf, px = [], []
        for q, view in path:
            yield from self._move(q)
            if not view:
                continue
            for _ in range(round(s["settle_s"] / CTL_DT)):  # let it come to rest before the picture
                yield
            T = a.flange_T(a.data)
            if self._hidden(a, a.data, T, size):  # something is in the way: no picture here, on to the next
                cal["skipped"] += 1
                continue
            T_bf.append(T)
            px.append(calib.simulate_views(K, size, self.truth["T_bc"], self.truth["T_fm"], [T], NOISE_PX, self.rng)[0])
            cal.update(views=len(px), progress=(len(px) + cal["skipped"]) / cal["total"])
        if len(px) < MIN_VIEWS:
            raise ValueError(f"the marker was hidden at {cal['skipped']} of {cal['total']} poses: too few pictures")
        cal["step"] = "solve"
        for _ in range(20):
            yield
        rest = np.zeros(len(px), bool)
        rest[np.linspace(1, len(px) - 1, min(HELD_OUT, len(px) // 3)).astype(int)] = True
        pickv = lambda seq, want: [x for x, r in zip(seq, rest) if r == want]
        sol = calib.solve(K, size, pickv(T_bf, False), pickv(px, False))
        sc = calib.score(K, size, sol, pickv(T_bf, True), pickv(px, True), self.truth)
        rot = calib.R.from_matrix(sol["T_bc"][:3, :3])
        res = {"pass": sc["pass"], "px": sc["px"], "mm": sc["mm"], "mm_worst": sc["mm_worst"],
               "fit_px": sol["fit_px"], "views_fit": int((~rest).sum()), "views_held_out": int(rest.sum()), "views_skipped": cal["skipped"],
               "camera_mm": sc["camera_mm"], "camera_deg": sc["camera_deg"],
               "marker_mm": sc["marker_mm"], "marker_deg": sc["marker_deg"],
               "camera_in_base": {"position_m": sol["T_bc"][:3, 3].tolist(), "quat_xyzw": rot.as_quat().tolist()},
               "marker_on_flange": {"position_m": sol["T_fm"][:3, 3].tolist(),
                                    "quat_xyzw": calib.R.from_matrix(sol["T_fm"][:3, :3]).as_quat().tolist()}}
        write_json(self.cal_dir / f"{self.session}.json", {
            "session": self.session, "made": time.strftime("%Y-%m-%d %H:%M:%S"), "target": "sim", "kind": "sim",
            "how": f"Corners projected through the MuJoCo camera with {NOISE_PX} px noise; no pictures were read.",
            "settings": s, "lens": {"width": SENSOR[0], "height": SENSOR[1], "f_px": K[0, 0], "cx": K[0, 2],
                                    "cy": K[1, 2], "distortion": "none", "from": "the sim, exactly"},
            "limits": {"px": calib.PASS_PX, "mm": calib.PASS_MM}, "result": res, "void": None})
        cal.update(status="passed" if sc["pass"] else "failed", result=res, step="done", progress=1.0,
                   why="" if sc["pass"] else "Too much error on the views it had not seen")
        # Home by a straight way if it is clear, else back the way it came: those moves were checked.
        for q in [*reversed(poses[:-1]), self._start, a.home]:
            if self._way_clear(self.lim.q, a.home):
                q = a.home
            q = np.clip(q, self.lim.lo, self.lim.hi)
            yield from self._move(q)
            if np.allclose(q, np.clip(a.home, self.lim.lo, self.lim.hi)):
                break

    def _plan(self, K, size):
        """Poses where the camera sees the marker square enough, the arm is clear, and the way there is too."""
        a, d, r = self._plan_arm, self._scratch, self.rng
        found = []
        self._start = self.lim.q.copy()
        span = np.radians([60, 45, 50, 80, 80, 90])
        tries = 0
        while len(found) < 120 and tries < 40000:
            tries += 1
            if tries % 60 == 0:
                yield  # keep the stream alive while thinking
            wide = 0.35 + 0.65 * (tries % 3) / 2
            q = np.clip(a.home + r.uniform(-1, 1, 6) * span * wide, a.lo + 0.05, a.hi - 0.05)
            # The wrist may need to turn right round to show the marker.
            q[3:] = np.where(r.random(3) < 0.3, r.uniform(np.maximum(a.lo[3:], -np.pi), np.minimum(a.hi[3:], np.pi)), q[3:])
            q = np.clip(q, a.lo + 0.05, a.hi - 0.05)  # inside the limiter's own margin, or it would never arrive
            T = a.fk(d, q)
            if T[2, 3] < 0.12 or not calib.visible(K, size, self.truth["T_bc"], self.truth["T_fm"], T, *SENSOR):
                continue
            if a.clear(d, q) and not self._hidden(a, d, T, size):
                found.append((q, T))
        if len(found) < MIN_VIEWS:
            raise ValueError("the camera cannot see the marker well enough: try a bigger marker or another mount")
        # Spread out: each next pose is the one least like those already taken.
        feat = np.array([np.r_[T[:3, 3] * 2, T[:3, :3].ravel() * 0.5] for _, T in found])
        take = [0]
        while len(take) < min(VIEWS + 8, len(found)):
            dist = np.min(np.linalg.norm(feat[:, None] - feat[take][None], axis=2), axis=1)
            take.append(int(dist.argmax()))
        left, path, views = [found[i][0] for i in take], [], 0
        trail = [self.lim.q.copy()]  # the way back, every step of it checked
        while left and views < VIEWS:
            at = trail[-1]
            left.sort(key=lambda q: np.abs(q - at).max())
            for i, q in enumerate(left):
                if self._way_clear(at, q):
                    trail.append(left.pop(i))
                    path.append((q, True))
                    views += 1
                    break
                yield
            else:  # a dead end: back out, and carry on from the pose before
                if views >= ENOUGH_VIEWS or len(trail) == 1:
                    break
                trail.pop()
                path.append((trail[-1], False))
            yield
        while path and not path[-1][1]:
            path.pop()
        if views < MIN_VIEWS:
            raise ValueError("the arm could not find a clear way to enough poses: clear the space around it")
        return path

    def _hidden(self, a, d, T_bf, size) -> bool:
        """Is anything between the camera and the marker (with its white edge) when the flange is at T_bf?"""
        import mujoco
        W = a.base_T(d)
        eye = (W @ self.truth["T_bc"])[:3, 3]
        M = W @ T_bf @ self.truth["T_fm"]
        h = size / 2 * 1.25
        groups, geom = np.array([1, 1, 1, 0, 0, 0], np.uint8), np.zeros(1, np.int32)  # what can be seen
        for x in (-1, -0.5, 0, 0.5, 1):
            for y in (-1, -0.5, 0, 0.5, 1):
                ray = M[:3, 3] + M[:3, 0] * x * h + M[:3, 1] * y * h - eye
                far = np.linalg.norm(ray)
                hit = mujoco.mj_ray(a.m, d, eye, ray / far, groups, 1, -1, geom)
                if 0 <= hit < far - 0.015:  # nearer than the marker's own backing
                    return True
        return False

    def _move(self, q):
        """Every joint starts and stops together, slowly and without a jerk: the straight way that was checked."""
        a0, d = self.lim.q.copy(), q - self.lim.q
        far = np.degrees(np.abs(d).max())  # the least-jerk curve peaks at 1.875 d/T and 5.774 d/T^2
        n = max(1, int(np.ceil(max(1.875 * far / CAL_DEG_S, np.sqrt(5.774 * far / CAL_DEG_S2)) / CTL_DT)))
        curve = lambda n: [a0 + d * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5) for s in np.linspace(0, 1, n + 1)]
        for _ in range(8):  # going down near the table: slower, so the floor never has to brake it with a jolt
            if self.arm.floor.free(curve(n), CTL_DT):
                break
            n = int(n * 1.3)
            yield
        for self.cmd_goal in curve(n)[1:]:
            yield
        self.cmd_goal = q
        for _ in range(200):
            if np.abs(self.lim.q - q).max() < 1e-4:
                return
            yield
        raise ValueError("the arm did not reach a pose")

    def _way_clear(self, start, goal) -> bool:
        """Nothing touched on a straight joint move, looked at every 4 degrees."""
        n = max(2, int(np.degrees(np.abs(goal - start).max()) / 4) + 1)
        return all(self._plan_arm.clear(self._scratch, start + (goal - start) * s) for s in np.linspace(1 / n, 1, n))

    # -- pictures ---------------------------------------------------------------------

    def _render_due(self, watched):
        import cv2
        import mujoco
        a, now = self.arm, time.monotonic()
        cams = {c["id"]: c for c in self.cameras() if c.get("kind") == "sim"}
        # Most overdue first, and only one per turn, so control stays on time.
        due = [(now - self._last_render.get(k, 0) - 1 / SIZES[k[1]][2], k) for k in watched if k[0] in cams]
        due = [x for x in due if x[0] >= 0]
        if not due:
            return
        key = max(due)[1]
        cam = a.camera(cams[key[0]].get("camera", ""))
        self._last_render[key] = now
        if cam < 0:
            return
        w, h, _ = SIZES[key[1]]
        if key[1] not in self._renderers:
            self._renderers[key[1]] = mujoco.Renderer(a.m, h, w)
        ren = self._renderers[key[1]]
        ren.update_scene(a.data, camera=cam)
        if self.cal["status"] in ("running", "passed", "failed") and self.truth is not None:
            self._draw_marker(ren.scene)
        img = cv2.cvtColor(ren.render(), cv2.COLOR_RGB2BGR)
        if self.cal["status"] == "running" and self.cal["step"] == "look" and key[0] == self.settings["camera"]:
            self._outline(img, cam, w, h)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if ok:
            with self._fresh:
                self._frames[key] = (self._frames.get(key, (0,))[0] + 1, buf.tobytes())
                self._fresh.notify_all()

    def _draw_marker(self, scene):
        """The marker itself: white card, dark square. Drawn, not physical."""
        import mujoco
        a = self.arm
        T = a.base_T(a.data) @ a.flange_T(a.data) @ self.truth["T_fm"]
        s = self.settings["size_mm"] / 2000
        for half, up, rgba in ((s * 1.15, 0.0, (0.98, 0.97, 0.93, 1)), (s, 0.0012, (0.08, 0.16, 0.12, 1)),
                               (s * 0.55, 0.0024, (0.98, 0.97, 0.93, 1)), (s * 0.25, 0.0036, (0.08, 0.16, 0.12, 1))):
            if scene.ngeom >= scene.maxgeom:
                return
            pos = T[:3, 3] + T[:3, 2] * up
            mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_BOX, np.array([half, half, 0.001]),
                                pos, T[:3, :3].ravel(), np.array(rgba, np.float32))
            scene.ngeom += 1

    def _outline(self, img, cam, w, h):
        import cv2
        a = self.arm
        K = calib.lens(w, h, float(a.m.cam_fovy[cam]))
        p = calib.to_camera(self.truth["T_bc"], a.flange_T(a.data), self.truth["T_fm"],
                            calib.corners(self.settings["size_mm"] / 1000))
        if (p[:, 2] < 0.05).any():
            return
        u = calib.project(K, p).round().astype(np.int32)
        cv2.polylines(img, [u.reshape(-1, 1, 2)], True, (40, 168, 233), max(1, w // 320), cv2.LINE_AA)
