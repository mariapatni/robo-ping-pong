"""Is the setup ready to play? Never moves the arm.

    .venv/bin/python -m fr3.setup_check

Checks the cameras, their frame rate, the exposure for this light, the ball, and the arm's network link, with the same
code the bounce policy uses. Prints one line each and how to fix what failed. Pictures: out/fr3/setup/.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from fr3.bounce import real
from fr3.cams import avcam, exposure
from fr3.dash import hardware, paths

ASK_FPS, MIN_FPS = 80.0, 79.0  # the 650- and 632-hit runs measured 79.7 and 79.4 when asked for 80
MAX_CUT = 0.01                 # share of broken frames; the bounce runner refuses more
GREY = (45.0, 200.0)           # median brightness of 255. 45: the darkest camera in good runs (46-50). 200: a guess
MAX_WRONG = 0.02               # share of pictures with a "ball" when there is none
MIN_FOUND = 0.90               # share of pictures with the ball, while it lies still
WAIT_S, LOOK_S = 60.0, 3.0     # time to place the ball; time it is watched
OUT = paths.ROOT / "out" / "fr3" / "setup"


class Report:
    def __init__(self):
        self.failed = []

    def line(self, name: str, ok: bool, text: str, fix: str = "") -> bool:
        print(f"{'OK  ' if ok else 'FAIL'}  {name:<11} {text}", flush=True)
        if not ok:
            self.failed.append(name)
            if fix:
                print(f"      fix: {fix}", flush=True)
        return ok


def fps_of(pts) -> float:
    """Frames a second, by the camera's own clock."""
    return (len(pts) - 1) / (pts[-1] - pts[0]) if len(pts) > 1 and pts[-1] > pts[0] else 0.0


def per_cam(cams, values, unit="") -> str:
    return ", ".join(f"{c.name} {v}{unit}" for c, v in zip(cams, values))


def check_frames(rep: Report, cams, seconds=5.0) -> None:
    """Every camera streaming at once: fast enough, and no picture cut off on the way."""
    start = [len(c.pts_list) for c in cams]
    time.sleep(seconds)
    fps = [fps_of(c.pts_list[k:]) for c, k in zip(cams, start)]
    rep.line("Frame rate", min(fps) >= MIN_FPS, per_cam(cams, [f"{f:.1f}" for f in fps], " fps") + f" (need {MIN_FPS:.0f})",
             "one camera per USB port on the Mac, USB 3 cables, close other apps")
    cut = real.cut_share(cams, 2.0)
    rep.line("Pictures", max(cut) <= MAX_CUT, per_cam(cams, [f"{c:.0%}" for c in cut], " broken"), "change the USB cable or port")


def check_exposure(rep: Report, cams, set_) -> None:
    """The bounce policy's own automatic exposure: the shortest that is bright enough."""
    lit = real.pick_exposure(cams, set_)
    ok = GREY[0] <= min(lit["grey"]) and max(lit["grey"]) <= GREY[1]
    rep.line("Exposure", ok, f"{lit['exposure'] * 0.0125:.2f} ms picked, brightness {per_cam(cams, lit['grey'])} (need {GREY[0]:.0f}-{GREY[1]:.0f})",
             "turn on more lights" if min(lit["grey"]) < GREY[0] else "close the blinds")


class WholeEye(real.Eye):
    """The bounce policy's ball finder for the whole picture (where the paddle is, is unknown before calibration).
    It looks only at what changed since `still`'s pictures: in the whole room the network takes the wooden chair for a ball."""

    def __init__(self, still):
        super().__init__(None)
        self.region, self.still = (np.ones((real.H, real.W), bool), (0, 0, real.W, real.H)), still

    def _look(self, F):
        pass

    def __call__(self, img):
        from fr3.cams.ball_agree import centre_by_colour
        painted = self.still(img, self.region[1])
        z = self._find(painted, None, unsure=False)
        if z is None:  # by lamp light the network can miss it: the round yellow thing that appeared
            z = self.still.ball(img, self.region[0])
            z = z and (centre_by_colour(painted, z) or z)
        self.still.refresh(img, (z,))
        return z


def watch(cams, eyes, seconds: float):
    """Look for the ball in the newest pictures -> per camera [(t, (u, v, r) or None)]."""
    seen, last = [[] for _ in cams], [None] * len(cams)
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        for k, c in enumerate(cams):
            t, img = c.latest()
            if t is not None and t != last[k]:
                last[k] = t
                seen[k].append((t, eyes[k](img)))
        time.sleep(0.002)
    return seen


def share(rows) -> float:
    return sum(z is not None for _, z in rows) / len(rows) if rows else 0.0


def check_empty(rep: Report, cams, eyes, look_s=LOOK_S) -> None:
    """No ball in view: nothing may be taken for one."""
    wrong = [share(s) for s in watch(cams, eyes, look_s)]
    rep.line("No ball", max(wrong) <= MAX_WRONG, "seen by mistake in " + per_cam(cams, [f"{w:.0%}" for w in wrong]) + " of pictures",
             "take orange, ball-sized things out of view")


def check_ball(rep: Report, cams, eyes, out: Path = OUT, wait_s=WAIT_S, look_s=LOOK_S) -> None:
    """The ball, lying still: found in both cameras, and its centre does not jitter (jitter means too dim)."""
    print("      Now put the ball on the paddle, or where it will be. Hands away.", flush=True)
    end = time.monotonic() + wait_s
    while time.monotonic() < end and min(share(s) for s in watch(cams, eyes, 1.0)) < MIN_FOUND:
        pass
    seen = watch(cams, eyes, look_s)
    found = [share(s) for s in seen]
    out.mkdir(parents=True, exist_ok=True)
    for c, s in zip(cams, seen):
        img = c.latest()[1].copy()
        z = next((z for _, z in reversed(s) if z is not None), None)
        if z is not None:
            cv2.circle(img, (round(z[0]), round(z[1])), round(z[2]) + 8, (0, 255, 0), 2)
        cv2.imwrite(str(out / f"{c.name}.jpg"), img)
    rep.line("Ball", min(found) >= MIN_FOUND, per_cam(cams, [f"{f:.0%}" for f in found]) + f" of pictures (need {MIN_FOUND:.0%})",
             "orange 40 mm ball, in view of both cameras, more light")
    now = time.monotonic()
    jit = real.rest_jitter([[(t, z[0], z[1]) for t, z in s if z is not None] for s in seen], now, look_s + 1.0)
    if all(j is not None for j in jit):
        rep.line("Steady", max(jit) <= real.JITTER_PX, per_cam(cams, [f"{j:.2f}" for j in jit], " px jitter") + f" (max {real.JITTER_PX})",
                 "keep the ball still, add light at the paddle")
    print(f"      Look: is the green circle on the ball? {out}", flush=True)


def build_uvcctl() -> None:
    """The exposure helper, rebuilt when its source is newer (avcam builds the picture helper itself)."""
    src, exe = Path(avcam.__file__).with_name("uvcctl.swift"), exposure.UVCCTL
    if not exe.exists() or exe.stat().st_mtime < src.stat().st_mtime:
        exe.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["swiftc", "-O", str(src), "-o", str(exe)], check=True, capture_output=True, timeout=300)


def check_arm(rep: Report) -> None:
    """The network only: nothing is sent to the arm."""
    dev = hardware.adapter_device(hardware._sh(["networksetup", "-listallhardwareports"]))
    ln = hardware.link(hardware._sh(["ifconfig", dev])) if dev else None
    stage, text = hardware.robot_stage(dev, ln, bool(dev) and hardware._answers(), [])
    rep.line("Arm", stage == "on", text, "README, step 4")


def check_cameras(rep: Report) -> None:
    uids = hardware.assign(hardware.usb_devices(hardware._sh(["ioreg", "-p", "IOUSB", "-l", "-a"], binary=True)))
    if not rep.line("Cameras", len(uids) == 2, f"{len(uids)} of 2 plugged in", "plug in both ELP cameras"):
        return
    held = [p for p in hardware.processes(hardware._sh(hardware.PS)) if p.get("uid") in uids.values() or p["kind"] == "stream"]
    if held:
        rep.line("Free", False, "another program is using the cameras", "stop the dashboard and its camera stream: pkill -INT -f fr3.cams.stream")
        return
    build_uvcctl()
    saved = {uid: exposure.get(uid) for uid in uids.values()}
    cams = []
    try:
        for uid in uids.values():
            real.set_exposure(uid, real.STEPS[0])
        cams = [avcam.AvCam("id:" + uid, real.W, real.H, ASK_FPS, label=lab).start() for lab, uid in uids.items()]
        end = time.monotonic() + 15
        while min(len(c.recv) for c in cams) < 20:
            if time.monotonic() > end:
                rep.line("Pictures", False, "none arrived", "System Settings > Privacy > Camera: allow your terminal app")
                return
            time.sleep(0.05)
        ids = list(uids.values())
        check_exposure(rep, cams, lambda k, e: real.set_exposure(ids[k], e))
        check_frames(rep, cams)
        input("      Take the ball out of view, step back, press Enter. ")
        eyes = [WholeEye(st) for st in real.background(cams)]
        check_empty(rep, cams, eyes)
        check_ball(rep, cams, eyes)
    finally:
        for c in cams:
            c.stop()
        for uid, s in saved.items():
            exposure.restore(uid, s)


def main() -> int:
    if sys.platform != "darwin":
        print("This check needs a Mac: the camera helpers are written for macOS.")
        return 1
    rep = Report()
    check_arm(rep)
    check_cameras(rep)
    print("\nReady." if not rep.failed else f"\nNot ready: {', '.join(rep.failed)}.")
    return 1 if rep.failed else 0


if __name__ == "__main__":
    sys.exit(main())
