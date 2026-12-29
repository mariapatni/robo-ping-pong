"""Camera exposure by unique id, through out/fr3/cams/bin/uvcctl (built from fr3/cams/uvcctl.swift).

Calibration runs on AUTO exposure: the tags are still, so smear does not matter, and auto keeps the black and white of
the tag clear in any light (manual settings had to be re-picked for every light, and a wrong one fails the solve).
Everything that follows the ball wants the SHORTEST exposure instead (less smear, a better centre), so a calibration
puts each camera back exactly as it found it when it ends, however it ends.

    with auto_for_calibration(uids, log):    # uids: {label: unique id}
        ...open the cameras, calibrate, close them...

Set exposure while the camera is closed. A replug resets the camera to auto.

The ELP's auto mode changes only the exposure time, and hardly: the gain stays wherever it was left, and the picture's
brightness follows the gain (2026-12-09 morning, Camera A on auto: gain 190 -> brightness 191 of 255 and 6% blown out,
128 -> 147, 64 -> 102, 0 -> 71). At the ball's gain of 190 a daylight calibration saw no tag at all. So once the cameras
are open, balance_gain() moves each camera's gain until its picture sits in the middle (still on auto).
"""

from __future__ import annotations

import contextlib
import json
import subprocess

from fr3.dash import paths

UVCCTL = paths.ROOT / "out" / "fr3" / "cams" / "bin" / "uvcctl"


def location(uid: str) -> str:
    """The USB location is the unique id's front: 0x124100032e45234 -> 0x01241000."""
    return "0x%08x" % int(uid[:-8], 16)


def _ctl(uid: str, *args) -> dict:
    r = subprocess.run([str(UVCCTL), location(uid), *map(str, args)], capture_output=True, text=True, timeout=10)
    if r.returncode:
        raise RuntimeError(f"uvcctl {' '.join(map(str, args))} on {uid}: {r.stderr.strip() or r.stdout.strip()}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def get(uid: str) -> dict:
    """{"ae_mode_name": "manual" | "aperture priority" | ..., "exposure_100us": n, "gain": g, ...}"""
    return _ctl(uid, "get")


def auto(uid: str) -> dict:
    return _ctl(uid, "auto")


def manual(uid: str, setting: int, gain: int) -> dict:
    return _ctl(uid, "manual", int(setting), int(gain))


def describe(s: dict) -> str:
    if s.get("ae_mode_name") == "manual":
        return f"manual {s['exposure_100us']} gain {s['gain']}"
    return f"auto ({s.get('ae_mode_name')}), gain {s['gain']}"


def restore(uid: str, saved: dict) -> dict:
    """Back to a setting read with get(): the same manual exposure and gain, or auto."""
    now = manual(uid, saved["exposure_100us"], saved["gain"])  # the gain is put back in both cases
    if saved.get("ae_mode_name") == "manual":
        return now
    return auto(uid)


TARGET = (95.0, 135.0)   # mean brightness of the picture, 0-255
BLOWN_MAX = 0.02         # share of pixels at 250 or more
GAIN_MAX = 190


def _measure(img) -> tuple[float, float]:
    import numpy as np
    g = img[::4, ::4].mean(axis=2) if img.ndim == 3 else img[::4, ::4]
    return float(g.mean()), float((g >= 250).mean())


def balance_gain(uids: dict, grab, log=print, wait_s: float = 1.2, steps: int = 7) -> dict:
    """Each camera on auto, its gain halved or raised until the picture's mean is in TARGET with under BLOWN_MAX blown.
    grab(label) -> the newest BGR picture of that camera (open and streaming). Returns {label: (gain, mean, blown)}."""
    import time
    out = {}
    for lab, uid in uids.items():
        lo, hi, g = 0, GAIN_MAX, get(uid)["gain"]
        for _ in range(steps):
            manual(uid, get(uid)["exposure_100us"], g)  # gain can only be written with the exposure...
            auto(uid)                                    # ...then back to auto, which keeps the gain
            time.sleep(wait_s)
            img = grab(lab)
            if img is None:
                break
            mean, blown = _measure(img)
            out[lab] = (g, round(mean, 1), round(blown, 4))
            if mean > TARGET[1] or blown > BLOWN_MAX:
                hi = g - 1
            elif mean < TARGET[0]:
                lo = g + 1
            else:
                break
            if lo > hi:
                break
            g = (lo + hi) // 2
        if lab in out:
            g, mean, blown = out[lab]
            log(f"exposure: {lab} auto at gain {g}: brightness {mean:.0f} of 255, {100 * blown:.1f}% blown out")
    return out


# -- the shortest exposure that still reads the tag ---------------------------------------------------------------
# What the user wants (2026-12-09): the least smear for the ball, so the shortest exposure that still works. The tag's
# black and white are a harder test than an orange ball on a red paddle only in contrast, so: start at the bottom of
# the ladder with full gain, climb a step each time a camera sees no tag at a pose, stop at the first step that reads
# it, and keep MARGIN times that (poses farther away or more tilted than the first one need more light).
LADDER = (40, 56, 80, 112, 160, 224, 320, 448, 640, 900)  # uvcctl units (~12.5 us): 0.5 ms .. 11 ms, x1.4 a step
MARGIN = 1.5
SWITCH_S = 0.12  # a new exposure shows within about 5 frames at 80 fps


class Ladder:
    """Per camera: the exposure step it is on, and whether its exposure has been chosen."""

    def __init__(self, uids: dict, gain: int = GAIN_MAX, log=print, set_=None):
        self.uids, self.gain, self.log = dict(uids), gain, log
        self._set = set_ or (lambda uid, e, g: manual(uid, e, g))
        self.step = {lab: 0 for lab in uids}
        self.chosen: dict[str, int] = {}
        for lab, uid in self.uids.items():
            self._set(uid, LADDER[0], gain)

    def settled(self, lab) -> bool:
        return lab in self.chosen

    def exposure(self, lab) -> int:
        return self.chosen.get(lab, LADDER[self.step[lab]])

    def up(self, lab) -> bool:
        """One step brighter; False at the top (then back to the bottom: maybe the tag just did not face it here)."""
        if self.step[lab] + 1 >= len(LADDER):
            self.step[lab] = 0
            self._set(self.uids[lab], LADDER[0], self.gain)
            return False
        self.step[lab] += 1
        self._set(self.uids[lab], LADDER[self.step[lab]], self.gain)
        return True

    def found(self, lab):
        """The tag was read at the current step: keep MARGIN times it."""
        e0 = LADDER[self.step[lab]]
        e = min(int(round(e0 * MARGIN)), LADDER[-1])
        self._set(self.uids[lab], e, self.gain)
        self.chosen[lab] = e
        self.log(f"exposure: {lab} reads the tag from {e0} ({e0 * 0.0125:.1f} ms); keeping {e} ({e * 0.0125:.1f} ms), gain {self.gain}")


@contextlib.contextmanager
def lowest_for_calibration(uids: dict, log=print):
    """Each camera starts at the bottom of LADDER; the calibration climbs it (Ladder). Afterwards each camera KEEPS the
    exposure chosen for it (the point: the ball is followed with it). A camera never settled goes back as it was."""
    saved = {lab: get(uid) for lab, uid in uids.items() if uid}
    for lab, s in saved.items():
        log(f"exposure: {lab} was {describe(s)}; starting at {LADDER[0]} with gain {GAIN_MAX}")
    lad = Ladder({lab: uids[lab] for lab in saved}, log=log)
    try:
        yield lad
    finally:
        for lab, s in saved.items():
            try:
                if lad.settled(lab):
                    log(f"exposure: {lab} stays at {lad.chosen[lab]} gain {lad.gain}")
                else:
                    log(f"exposure: {lab} never read a tag: back to {describe(restore(uids[lab], s))}")
            except Exception as e:  # noqa: BLE001
                log(f"exposure: {lab} could NOT be set after calibration: {e}")
        CHOSEN.parent.mkdir(parents=True, exist_ok=True)
        old = json.loads(CHOSEN.read_text()) if CHOSEN.exists() else {}
        import time
        for lab, e in lad.chosen.items():
            old[lab] = {"exposure": e, "gain": lad.gain, "ms": round(e * 0.0125, 2), "uid": uids[lab],
                        "made": time.strftime("%Y-%m-%d %H:%M:%S")}
        CHOSEN.write_text(json.dumps(old, indent=1))


CHOSEN = paths.ROOT / "out" / "fr3" / "cams" / "exposure" / "chosen.json"


@contextlib.contextmanager
def auto_for_calibration(uids: dict, log=print):
    """Every camera on auto inside the block; each put back to its own earlier setting afterwards."""
    saved = {}
    try:
        for lab, uid in uids.items():
            if not uid:
                continue
            saved[lab] = get(uid)
            auto(uid)
            log(f"exposure: {lab} auto for calibration (was {describe(saved[lab])})")
        yield saved
    finally:
        for lab, s in saved.items():
            try:
                now = restore(uids[lab], s)
                log(f"exposure: {lab} back to {describe(now)}")
            except Exception as e:  # noqa: BLE001 - say so, and try the other cameras
                log(f"exposure: {lab} could NOT be put back to {describe(s)}: {e}")
