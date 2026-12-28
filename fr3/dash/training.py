"""One training at a time, and the dashboard always knows which.

    from fr3.dash.training import Training
    with Training("balance-1", total=10_000_000) as t:    # refuses if another job is alive
        t.point(step, loss, score)                        # a row in the policy's curves.csv
        t.frame(rgb)                                      # what it is doing now, at most 5 a second

The policy's card must already be in fr3/policies/<id>/ with status "training"
(rule 1: publish when training starts). The claim is out/fr3/training/current.json,
with a heartbeat every few seconds; a job whose heartbeat is 60 s old is taken as
dead and may be replaced, and then its own next point() raises.

    .venv/bin/python -m fr3.dash.training --demo          a short pretend job, marked sample
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import signal
import threading
import time
import uuid

import numpy as np

from . import paths
from .paths import read_json, valid_id, write_json

STALE_S = 60.0
BEAT_S = 3.0
FRAME_FPS = 5.0


class Busy(RuntimeError):
    """Another job is training."""


class Lost(RuntimeError):
    """This job went quiet for too long and another one took over."""


def _current() -> dict | None:
    c = read_json(paths.TRAINING / "current.json")
    return c if isinstance(c, dict) and valid_id(c.get("id")) else None


def _fresh(c: dict) -> bool:
    try:
        return time.time() - float(c.get("heartbeat", 0)) < STALE_S
    except (TypeError, ValueError):
        return False


class Training:
    def __init__(self, pid: str, total: float, name: str | None = None, sample: bool = False):
        if not valid_id(pid):
            raise ValueError("the policy id must be lowercase-with-dashes")
        self.dir = paths.POLICIES / pid
        card = read_json(self.dir / "card.json")
        if not isinstance(card, dict) or card.get("status") != "training":
            raise ValueError(f"publish fr3/policies/{pid}/card.json with status training first")
        if not float(total) > 0:
            raise ValueError("total must be a number of steps")
        self.token = uuid.uuid4().hex
        self.info = {"id": pid, "pid": os.getpid(), "name": name or card.get("name") or pid, "step": 0, "total": float(total),
                     "started": time.time(), "heartbeat": time.time(), "frame": None, "sample": bool(sample or card.get("sample")),
                     "token": self.token}
        self._last_frame, self._stop, self._lock = 0.0, threading.Event(), threading.Lock()
        self.lost = False

    # -- the claim: read and written under one file lock, so two jobs cannot both win --

    def _locked(self, fn):
        paths.TRAINING.mkdir(parents=True, exist_ok=True)
        with self._lock, open(paths.TRAINING / ".lock", "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            return fn()

    def __enter__(self):
        def claim():
            c = _current()
            if c and _fresh(c):
                raise Busy(f"{c['id']} is already training (pid {c.get('pid')})")
            from .realrun import find_runners
            if find_runners():
                raise Busy("a policy is running on the real arm: training would take the Mac's time from it")
            write_json(paths.TRAINING / "current.json", self.info)
        self._locked(claim)
        self._beat = threading.Thread(target=self._heart, name="training-heartbeat", daemon=True)
        self._beat.start()
        return self

    def _save(self):
        def go():
            c = _current()
            if not c or c.get("token") != self.token:
                self.lost = True
                return
            self.info["heartbeat"] = time.time()
            write_json(paths.TRAINING / "current.json", self.info)
        self._locked(go)

    def _heart(self):
        while not self._stop.wait(BEAT_S):
            self._save()
            if self.lost:
                return

    def point(self, step: float, loss: float, score: float | None = None):
        """Append one row to curves.csv."""
        if self.lost:
            raise Lost("another job took over this one's place")
        if not (np.isfinite(step) and np.isfinite(loss)):
            raise ValueError("step and loss must be finite")
        f = self.dir / "curves.csv"
        row = f"{int(step)},{loss:.6g},{'' if score is None else f'{score:.6g}'}\n"
        with open(f, "a") as out:
            out.write(row if out.tell() else "step,loss,score\n" + row)
        self.info["step"] = float(step)

    def frame(self, image, force: bool = False):
        """The newest picture: an RGB array, or JPEG bytes."""
        now = time.time()
        if not force and now - self._last_frame < 1 / FRAME_FPS:
            return
        self._last_frame = now
        if not isinstance(image, (bytes, bytearray)):
            import cv2
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(np.asarray(image, np.uint8), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 82])
            if not ok:
                return
            image = buf.tobytes()
        name = f"{self.info['id']}.jpg"
        tmp = paths.TRAINING / f".{name}.{self.token}"
        tmp.write_bytes(image)
        os.replace(tmp, paths.TRAINING / name)
        self.info["frame"] = name

    def __exit__(self, kind, err, tb):
        self._stop.set()
        self._beat.join(timeout=5)

        def release():
            c = _current()
            if c and c.get("token") == self.token:
                write_json(paths.TRAINING / "last.json", {**self.info, "ended": time.time(), "ok": kind is None})
                (paths.TRAINING / "current.json").unlink(missing_ok=True)
            (paths.TRAINING / f"{self.info['id']}.jpg").unlink(missing_ok=True)
        self._locked(release)
        if not self.lost:
            card = read_json(self.dir / "card.json")
            if isinstance(card, dict) and card.get("status") == "training":
                write_json(self.dir / "card.json", {**card, "status": "trained" if kind is None else "retired"})
        return False


def frame_path():
    c = _current()
    if not c or not isinstance(c.get("frame"), str) or not re.fullmatch(r"[a-z0-9\-]+\.jpg", c["frame"]):
        return None
    p = paths.inside(paths.TRAINING, c["frame"])
    return p if p and p.is_file() else None


def status() -> dict | None:
    """What the Live page shows: the job in progress, or None."""
    c = _current()
    if not c:
        return None
    try:
        step, total, started, beat = (float(c[k]) for k in ("step", "total", "started", "heartbeat"))
    except (KeyError, TypeError, ValueError):
        return None
    now = time.time()
    if now - beat > 24 * 3600:
        return None  # yesterday's crash is not news
    frac = min(1.0, max(0.0, step / total)) if total > 0 else 0.0
    running = now - beat < STALE_S
    eta = (now - started) / step * (total - step) if running and step > 0 and total > step else None
    return {"id": c["id"], "name": str(c.get("name") or c["id"]), "step": step, "total": total, "done": frac, "eta_s": eta,
            "quiet_s": now - beat, "state": "running" if running else "stalled", "sample": bool(c.get("sample")),
            "frame": frame_path() is not None}


# -- a pretend job, to see the Live page work ------------------------------------------


DEMO = {
    "id": "demo-training", "name": "Demo training", "task": "demo", "robot": "fr3", "date": "2026-11-24", "status": "training",
    "parent": None, "sample": True, "one_line": "A pretend job, so you can see what training looks like here.",
    "eli5": "Nothing is learned. The line is made up and the arm just sways. It tidies itself away at the end.",
    "different": ["It is pretend"], "glossary": {},
    "inputs": [{"name": "Joint angles", "size": 6, "unit": "rad", "from": "encoders"}],
    "outputs": [{"name": "Joint targets", "size": 6, "unit": "rad", "to": "arm"}],
    "flow": {"nodes": [{"id": "enc", "label": "Encoders", "sub": "6 joints", "kind": "sense"}, {"id": "net", "label": "Pretend", "sub": "learns nothing", "kind": "think"},
                       {"id": "arm", "label": "FR3 arm", "sub": "in sim", "kind": "act"}],
             "edges": [{"from": "enc", "to": "net", "label": "angles"}, {"from": "net", "to": "arm", "label": "targets"}]},
    "network": [], "training": None, "results": [{"label": "Made-up steps", "value": 1, "unit": "M", "kind": "guess"}], "deploy": None,
}


def demo(seconds: float) -> int:
    d = paths.POLICIES / DEMO["id"]
    if d.exists():
        raise SystemExit(f"{d} already exists")
    write_json(d / "card.json", DEMO)
    signal.signal(signal.SIGTERM, lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        ren = arm = None
        try:
            import mujoco

            from .robot import Arm
            arm = Arm(paths.SCENE)
            arm.m.vis.global_.offwidth, arm.m.vis.global_.offheight = 960, 720
            ren, data, cam = mujoco.Renderer(arm.m, 720, 960), arm.fresh(), max(arm.camera("front"), 0)
        except Exception:
            pass  # no picture, the rest still works
        rng, total, t0 = np.random.default_rng(0), 1_000_000, time.time()
        with Training(DEMO["id"], total) as t:
            while (f := (time.time() - t0) / seconds) < 1:
                t.point(total * f, 0.25 * np.exp(-3 * f) + 0.03 + rng.normal(0, 0.008))
                if ren is not None:
                    q = arm.home + 0.25 * np.sin(np.array([0.9, 0.6, 0.7, 1.1, 0.8, 1.3]) * (time.time() - t0))
                    arm.fk(data, q)
                    ren.update_scene(data, camera=cam)
                    t.frame(ren.render())
                time.sleep(0.25)
    except KeyboardInterrupt:
        pass
    finally:
        shutil.rmtree(d, ignore_errors=True)  # only the folder this made
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="One training at a time.")
    p.add_argument("--demo", action="store_true", help="run a short pretend job and tidy it away")
    p.add_argument("--seconds", type=float, default=60.0)
    a = p.parse_args(argv)
    if a.demo:
        return demo(a.seconds)
    print(json.dumps(status(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
