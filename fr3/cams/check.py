"""Do the two cameras behave the way the sim and the policy assume? Run before any policy goes on the real arm.

    .venv/bin/python -m fr3.cams.check --fake                          dry run, virtual time, opens nothing
    .venv/bin/python -m fr3.cams.check --fake --fake-faults            the same, with faults put in: must fail
    .venv/bin/python -m fr3.cams.check --cams "Global Shutter Camera" "Other Name" --tests discovery,modes
    .venv/bin/python -m fr3.cams.check --cams "A" "B" --tests fps,both,latency,sync,exposure,budget
    .venv/bin/python -m fr3.cams.check --cams "A" "B" --tests soak --soak-min 10

Cameras are opened BY NAME only (devices.check_name refuses indices and anything like the iPhone).
Tests: discovery, modes, fps, both, latency, sync, exposure, soak, budget, stereo. Each writes
out/fr3/cams/<run>/<test>.json and prints one verdict line; summary.json collects them.

What you do by hand:
- latency / sync / exposure: a full-screen window flashes black and white. Point BOTH cameras at the same middle
  part of this Mac's screen, close enough that the screen fills a good part of each view; room lights as for play.
- exposure (second half) and fps / both / soak: keep the scene still, nothing moving in view, lights as for play.
- Lock exposure, gain and white balance first (e.g. uvc-util, or so101/hw/uvc_exposure.py's libusb route for the
  ELP); this tool cannot set them through ffmpeg and only checks that brightness stays put.
"""

from __future__ import annotations

import argparse
import datetime
import json
import time
from pathlib import Path

import numpy as np

from . import analyze as A
from . import devices as D
from . import marks as M
from . import avcam as AV
from .source import CvScreen, FakeCam, FakeScreen, FfmpegCam, flash_plan, record

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out" / "fr3" / "cams"
ALL = ("discovery", "modes", "fps", "both", "latency", "sync", "exposure", "soak", "budget", "stereo")
# AVFoundation wants a mode's exact rate. The ELP's, measured on the SO-101 rig (so101/hw/vision.py NamedCamera.RATES).
ELP_RATES = {10: "10.000000", 30: "30.000030", 60: "60.000240", 80: "80.000000", 120: "120.000480", 150: "150.001500", 200: "200.000000"}
FAKE_LIST = """[AVFoundation indev @ 0x1] AVFoundation video devices:
[AVFoundation indev @ 0x1] [0] Maria's iPhone Camera
[AVFoundation indev @ 0x1] [1] FaceTime HD Camera
[AVFoundation indev @ 0x1] [2] Fake A
[AVFoundation indev @ 0x1] [3] Fake B
[AVFoundation indev @ 0x1] AVFoundation audio devices:
[AVFoundation indev @ 0x1] [0] MacBook Pro Microphone"""
FAKE_MODES = "Supported modes:\n  640x480@[30.000030 120.000480]fps\n  1280x720@[80.000000 80.000000]fps\n  1280x720@[60.000240 60.000240]fps\n"


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else round(float(x), 6)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def verdict(rows: list[dict]) -> str:
    v = [r["pass"] for r in rows if r["pass"] is not None]
    if not v:
        return "skip"
    if all(x is True for x in v):
        return "pass"
    return "fail" if any(x is False for x in v) else "warn"


class Ctx:
    def __init__(self, a):
        self.a, self.fake = a, a.fake
        self.w, self.h = (int(x) for x in a.size.split("x"))
        self.names = a.cams or ["Fake A", "Fake B"]
        self.cache, self.done, self.links, self.modes = {}, {}, {}, {}
        self.dir = OUT / (a.run or datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + ("-fake" if a.fake else ""))

    # -- making cameras ---------------------------------------------------------------------------------

    def rate(self, name: str) -> str:
        r = D.pick_rate(self.modes.get(name, []), self.w, self.h, self.a.fps)
        if r:
            return r
        if name == "Global Shutter Camera" and int(self.a.fps) in ELP_RATES:
            return ELP_RATES[int(self.a.fps)]
        return f"{self.a.fps:.6f}"

    def cams(self, which=None, both=True):
        names = which or self.names
        if self.fake:
            bad = self.a.fake_faults
            spec = {"Fake A": dict(name="Fake A", fps=self.a.fps, latency=0.015, exposure=0.002, drop=0.0005, seed=1,
                                    stalls=((20.0, 0.25),) if bad else ()),
                    "Fake B": dict(name="Fake B", fps=self.a.fps, clock=1.0003, phase=0.003, latency=0.070 if bad else 0.018,
                                   exposure=0.012 if bad else 0.002, drop=0.03 if bad else 0.0005, drift=0.30 if bad else 0.0, seed=2)}
            out = []
            for n in names:
                s = dict(spec[n])
                if both and len(names) > 1 and bad:  # contention when both run: the second camera slows down
                    s["fps"] = s["fps"] * (0.8 if n == "Fake B" else 1.0)
                out.append(FakeCam(**s))
            return out
        return [AV.AvCam(n, self.w, self.h, self.rate(n), self.a.pix) if AV.is_id(n) else FfmpegCam(n, self.w, self.h, self.rate(n), self.a.pix)
                for n in names]

    def screen(self):
        return FakeScreen(display_lag=0.012) if self.fake else CvScreen()

    def save_recordings(self, tag, recs):
        for r in recs:
            r.save(self.dir / f"{tag}-{r.name.replace(' ', '_')}.npz")


# -- the tests -------------------------------------------------------------------------------------------


def present_now(names: list[str]) -> list[str]:
    """What is plugged in, in the form the names were given: unique ids ("id:...") through avcap, else names."""
    if any(AV.is_id(n) for n in names):
        return [AV.PREFIX + d["id"] for d in AV.list_cameras()]
    return D.list_names()


def t_discovery(c: Ctx) -> dict:
    """Both named cameras are there exactly once; which USB link each is on."""
    text = FAKE_LIST if c.fake else None
    present = D.parse_list(text) if c.fake else present_now(c.names)
    res = D.resolve(c.names, present)
    links = {n: {"speed": "super_speed", "bus": "fake bus", "location": None, "matched": True} for n in c.names} if c.fake \
        else (D.usb_links(D.usb_profile(), c.names) if not c.a.no_usb else {})
    c.links = links
    raw = D.bandwidth(c.w, c.h, c.a.fps, c.a.pix)
    rows = []
    for n in c.names:
        rows.append(M.Mark(f"{n}: found exactly once by name", 1, "device", "rule: open by name").row(res["cams"][n]["found"], res["cams"][n]["ok"]))
        sp = links.get(n, {}).get("speed")
        need3 = raw > D.LINK["high_speed"]["per_camera_MBps"]
        ok = None if sp is None else (sp.startswith("super") if need3 else True)
        rows.append(M.Mark(f"{n}: USB link fast enough for {c.w}x{c.h} {c.a.pix} at {c.a.fps:g} fps ({raw:.0f} MB/s)",
                           D.LINK["high_speed"]["per_camera_MBps"], "MB/s on USB 2.0", "USB 2.0 isochronous limit").row(raw, ok))
    return {"rows": rows, "present": present, "resolve": res, "links": links,
            "note": "Names only; indices are never used. Devices like the iPhone are listed but can never be opened."}


def t_modes(c: Ctx) -> dict:
    """The requested size and rate exist, and a short capture delivers them."""
    rows, out = [], {}
    for n in c.names:
        modes = D.parse_modes(FAKE_MODES) if c.fake else (AV.list_modes(n) if AV.is_id(n) else D.list_modes(n))
        c.modes[n] = modes
        rate = D.pick_rate(modes, c.w, c.h, c.a.fps)
        rows.append(M.Mark(f"{n}: has a {c.w}x{c.h} mode at {c.a.fps:g} fps", 1, "mode", "--size/--fps").row(int(rate is not None), rate is not None))
        out[n] = {"modes": modes, "rate": rate}
    for cam in c.cams(both=False):
        (rec,), _ = record([cam], 5.0)
        iv = A.intervals(rec)
        ok = iv["fps"] >= 0.95 * c.a.fps
        rows.append(M.Mark(f"{rec.name}: delivers the asked rate in 5 s", round(0.95 * c.a.fps, 2), "fps", "--fps").row(iv["fps"], ok))
        rows.append(M.Mark(f"{rec.name}: frames at {c.w}x{c.h}", 1, "ok", "ffmpeg rawvideo size").row(int(rec.n > 0), rec.n > 0))
        out[rec.name]["delivered"] = iv
        out[rec.name]["events"] = rec.events
    return {"rows": rows, "cams": out}


def _fps_rows(c, rec, iv, rep, tag=""):
    T = 1.0 / c.a.fps
    return [M.Mark(f"{rec.name}{tag}: delivered rate", round(0.95 * c.a.fps, 2), "fps (>=)", "--fps; RULES.md:63 card says 80").row(iv["fps"], iv["fps"] >= 0.95 * c.a.fps),
            M.Mark(f"{rec.name}{tag}: frames lost", 0.01, "share (<=)", M.SRC["miss"]).row(iv["drop_rate"], iv["drop_rate"] <= 0.01),
            M.Mark(f"{rec.name}{tag}: interval p99", round(1.5 * T * 1e3, 2), "ms (<=)", "1.5 frame periods").row(iv["interval_ms"]["p99"], iv["interval_ms"]["p99"] <= 1.5 * T * 1e3),
            M.Mark(f"{rec.name}{tag}: beats with no new frame (50 ms)", M.MISS_TRAIN, "share (<=)", M.SRC["miss"]).row(rep["missed_looks"], rep["missed_looks"] <= M.MISS_TRAIN),
            _gap_mark(rec.name + tag, iv["longest_gap_ms"])]


def _gap_mark(name, gap_ms):
    lim = M.MISS_STOP * M.BEATS_S[0] * 1e3
    return M.Mark(f"{name}: longest time without a frame", lim, "ms (<)", M.SRC["stop"]).row(gap_ms, gap_ms < lim)


def t_fps(c: Ctx) -> dict:
    """Each camera alone: rate, interval jitter, lost frames, and what the 50 ms beat would see."""
    rows, out = [], {}
    for cam in c.cams(both=False):
        (rec,), _ = record([cam], c.a.seconds)
        c.save_recordings("fps", [rec])
        iv, rep = A.intervals(rec), A.beat_replay([rec], M.BEATS_S[0])
        rows += _fps_rows(c, rec, iv, rep)
        out[rec.name] = {"intervals": iv, "beat_50ms": rep, "clock": A.pts_clock(rec), "events": rec.events}
    c.cache["solo"] = out
    return {"rows": rows, "cams": out}


def t_both(c: Ctx) -> dict:
    """Both at once: nothing gets worse than alone, and the USB links can carry both."""
    recs, _ = record(c.cams(both=True), c.a.seconds)
    c.save_recordings("both", recs)
    c.cache["both_recs"] = recs
    rows, out = [], {}
    solo = c.cache.get("solo", {})
    for rec in recs:
        iv, rep = A.intervals(rec), A.beat_replay([rec], M.BEATS_S[0])
        rows += _fps_rows(c, rec, iv, rep, " (both running)")
        if rec.name in solo:
            s = solo[rec.name]["intervals"]
            rows.append(M.Mark(f"{rec.name}: rate with both vs alone", 0.97, "ratio (>=)", "must not degrade").row(iv["fps"] / s["fps"], iv["fps"] >= 0.97 * s["fps"]))
        out[rec.name] = {"intervals": iv, "clock": A.pts_clock(rec), "events": rec.events}
    reps = {f"{int(b * 1e3)}ms": A.beat_replay(recs, b) for b in M.BEATS_S}
    rows.append(M.Mark("Beats where either camera has no new frame (50 ms)", M.MISS_TRAIN, "share (<=)", M.SRC["miss"]).row(reps["50ms"]["missed_looks"], reps["50ms"]["missed_looks"] <= M.MISS_TRAIN))
    bw = D.bandwidth_verdict([{"name": r.name, "w": c.w, "h": c.h, "fps": A.intervals(r)["fps"], "pixel_format": c.a.pix} for r in recs], c.links)
    for b, v in bw["buses"].items():
        rows.append(M.Mark(f"USB bus {b}: both cameras fit", v["MBps"], "MB/s", "USB 3 Gen 1 ~360 MB/s periodic").row(v["MBps"], v["fits"]))
    return {"rows": rows, "cams": out, "beats": reps, "bandwidth": bw}


def _flash(c: Ctx):
    """One flash recording serves latency, sync and exposure."""
    if "flash" not in c.cache:
        plan = flash_plan(c.a.flash_seconds)
        if not c.fake:
            print(f"  flashing the screen for {c.a.flash_seconds:g} s: both cameras on the screen, please", flush=True)
        recs, cmd = record(c.cams(both=True), c.a.flash_seconds, c.screen(), plan)
        c.save_recordings("flash", recs)
        np.save(c.dir / "flash-cmd.npy", cmd)
        c.cache["flash"] = (recs, cmd)
    return c.cache["flash"]


def t_latency(c: Ctx) -> dict:
    """Photon -> Python, per camera, by flashing the screen. Picture age at a beat is that plus up to a frame."""
    recs, cmd = _flash(c)
    rows, out, L = [], {}, {}
    for rec in recs:
        T = A.intervals(rec)["period_ms"] / 1e3
        lat = A.latency(rec, cmd, T)
        out[rec.name] = {**lat, "period_ms": T * 1e3}
        if not lat["ok"]:
            rows.append(M.Mark(f"{rec.name}: flashes seen", 5, "flashes", "screen in view").row(lat["found"], False))
            continue
        L[rec.name] = lat["L_ms"] / 1e3
        # The wait from a flash to the next exposure is uniform over one frame, exactly like the wait from a beat
        # back to the newest frame, so edge_to_recv has the picture age's distribution: no model needed.
        age99 = lat["edge_to_recv_ms"]["p99"]
        lo, hi = M.CAM_AGE_TRAIN[1] * 1e3, M.CAM_AGE_TEST[1] * 1e3
        rows.append(M.Mark(f"{rec.name}: picture age p99 (flash to frame in Python)", lo, "ms (<=, warn to 80)", M.SRC["age_train"] + "; " + M.SRC["age_test"])
                    .row(age99, True if age99 <= lo else (None if age99 <= hi else False)))
        out[rec.name]["picture_age_p99_ms"] = round(age99, 3)
        out[rec.name]["picture_age_p99_model_ms"] = round(lat["L_p99_ms"] + T * 1e3, 3)
        out[rec.name]["below_sim_floor"] = lat["L_ms"] < M.CAM_AGE_TRAIN[0] * 1e3
    c.cache["L"] = L
    return {"rows": rows, "cams": out, "flashes": int(len(cmd)),
            "note": "Measured from the screen command: display refresh and response are inside L, so it is an upper bound."}


def t_sync(c: Ctx) -> dict:
    """Camera-to-camera time offset (same flash in both) and what frame pairing does to a moving ball."""
    recs, cmd = _flash(c)
    if len(recs) < 2:
        return {"rows": [], "why": "needs two cameras"}
    if "L" not in c.cache:
        t_latency(c)
    a, b = recs[:2]
    Ta, Tb = (A.intervals(r)["period_ms"] / 1e3 for r in (a, b))
    off = A.offset(a, b, cmd, Ta, Tb)
    rows = []
    if not off["ok"] or a.name not in c.cache["L"] or b.name not in c.cache["L"]:
        return {"rows": [M.Mark("Flashes seen by both", 5, "flashes", "screen in view").row(0, False)], "offset": off}
    pair = A.pairing(a, b, c.cache["L"][a.name], c.cache["L"][b.name], off["stderr_ms"] / 1e3)
    noise_mm = M.NOISE_M * 1e3
    near = pair["nearest_error_mm"]["balance_p99"]
    rows.append(M.Mark(f"Offset known well enough: stderr x {M.V_BALANCE} m/s", noise_mm, "mm (<=)", M.SRC["noise"]).row(pair["offset_unknown_mm"]["balance"], pair["offset_unknown_mm"]["balance"] <= noise_mm))
    rows.append(M.Mark(f"Nearest-frame pairing error p99 at {M.V_BALANCE} m/s", noise_mm, "mm (<=, else interpolate)", M.SRC["noise"]).row(near, True if near <= noise_mm else None))
    rows.append(M.Mark("Interpolated pairing error p99 (ball on a 6 deg tilt)", noise_mm, "mm (<=)", M.SRC["noise"]).row(pair["interp_error_mm_p99"], pair["interp_error_mm_p99"] <= noise_mm))
    c.cache["pair"] = pair
    return {"rows": rows, "offset": off, "pairing": pair,
            "note": "The sim has no camera-to-camera time offset; if nearest pairing misses 1 mm, triangulate B interpolated to A's moment (costs interp_wait)."}


def t_exposure(c: Ctx) -> dict:
    """Shutter time from the flashes (upper bound), blur at ball speeds, and a still scene that should not drift."""
    recs, cmd = _flash(c)
    rows, out = [], {}
    for rec in recs:
        lat = A.latency(rec, cmd, A.intervals(rec)["period_ms"] / 1e3)
        if lat["ok"]:
            bl = A.blur(lat["exposure_upper_ms"] / 1e3)
            rows.append(M.Mark(f"{rec.name}: blur at {M.V_BALANCE} m/s vs 40 mm ball", 0.25, "share (<=)", "ball still findable").row(bl["balance_share_of_ball"], bl["balance_share_of_ball"] <= 0.25))
            out[rec.name] = {"blur": bl}
    if not c.fake:
        print(f"  still scene for {c.a.seconds:g} s: nothing moving in view, please", flush=True)
    still, _ = record(c.cams(both=True), c.a.seconds)
    c.save_recordings("still", still)
    for rec in still:
        br = A.brightness(rec)
        out.setdefault(rec.name, {})["brightness"] = br
        if br["ok"]:
            rows.append(M.Mark(f"{rec.name}: brightness drift over the run", 0.05, "share (<=)", "locked exposure, gain, white balance").row(abs(br["drift"]), abs(br["drift"]) <= 0.05))
            rows.append(M.Mark(f"{rec.name}: frame-to-frame brightness wobble", 0.03, "share (<=)", "no lamp flicker / hunting").row(br["fast_wobble"], br["fast_wobble"] <= 0.03))
    return {"rows": rows, "cams": out,
            "note": "Exposure is an upper bound: display response and rolling-shutter readout also make half-lit frames."}


def t_soak(c: Ctx) -> dict:
    """Both cameras for minutes: no stalls, no slow fade in rate, no queue building up, no ffmpeg exits."""
    secs = c.a.soak_min * 60
    if not c.fake:
        print(f"  soak for {c.a.soak_min:g} min", flush=True)
    recs, _ = record(c.cams(both=True), secs)
    c.save_recordings("soak", recs)
    rows, out = [], {}
    for rec in recs:
        s = A.soak(rec)
        out[rec.name] = s
        rows.append(M.Mark(f"{rec.name}: slowest 10 s window vs median", 0.95, "ratio (>=)", "no fade").row(s["fps_min"] / s["fps_median"], s["fps_min"] >= 0.95 * s["fps_median"]))
        rows.append(_gap_mark(rec.name, s["longest_gap_ms"]))
        rows.append(M.Mark(f"{rec.name}: ffmpeg errors or exits", 0, "count", "no USB resets").row(len(s["events"]), not s["events"]))
        g = s["clock"].get("growth_ms")
        rows.append(M.Mark(f"{rec.name}: recv - stamp growth over the run", 5, "ms (<=)", "no queue building up").row(g, None if g is None else abs(g) <= 5))
    rep = A.beat_replay(recs, M.BEATS_S[0])
    rows.append(M.Mark("Beats where either camera has no new frame (50 ms)", M.MISS_TRAIN, "share (<=)", M.SRC["miss"]).row(rep["missed_looks"], rep["missed_looks"] <= M.MISS_TRAIN))
    return {"rows": rows, "cams": out, "beat_50ms": rep}


def find_ball(img: np.ndarray, size=(320, 180)):
    """A stand-in ball finder (orange threshold + centroid on a shrunk frame) for timing only. The learned one in
    fr3/eye times 0.06 ms near the last ball, 0.4-1.7 ms whole frame (fr3-ball-net-speed)."""
    import cv2
    s = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(s, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (5, 120, 120), (25, 255, 255))
    mo = cv2.moments(m, binaryImage=True)
    return None if mo["m00"] == 0 else (mo["m10"] / mo["m00"] * img.shape[1] / size[0], mo["m01"] / mo["m00"] * img.shape[0] / size[1])


def t_budget(c: Ctx) -> dict:
    """End to end against each beat: picture age (latency + wait for the newest frame) must sit inside the sim's
    range, and finding the ball in both pictures + triangulating + thinking must fit in one beat."""
    import cv2
    cv2.setNumThreads(1)
    if "L" not in c.cache:
        t_latency(c)
    recs = c.cache.get("both_recs") or record(c.cams(both=True), c.a.seconds)[0]
    imgs = [r.last_image if r.last_image is not None else FakeCam().image(0.1, 0.05) for r in recs]
    P = [np.hstack([np.eye(3) * 1000, np.array([[x], [0], [0]])]) for x in (0.0, -300.0)]
    took = []
    for i in range(300):
        t = time.perf_counter()
        uv = [find_ball(im) or (640.0, 360.0) for im in imgs]
        if len(uv) > 1:
            A.triangulate(P, uv[:2])
        took.append(time.perf_counter() - t)
    took = np.array(took[20:])
    work99 = float(np.percentile(took, 99))
    rows, beats = [], {}
    for b in M.BEATS_S:
        rep = A.beat_replay(recs, b, c.cache["L"])
        beats[f"{int(b * 1e3)}ms"] = rep
        spare = b - work99 - M.POLICY_THINK_WORST_S
        rows.append(M.Mark(f"{int(b * 1e3)} ms beat: ball finding x{len(recs)} + triangulate p99 + slowest policy answer", round(b * 1e3, 1), "ms (<=)", M.SRC["beat"] + "; " + M.SRC["think"])
                    .row((work99 + M.POLICY_THINK_WORST_S) * 1e3, spare > 0))
        if rep.get("picture_age_ms"):
            age = rep["picture_age_ms"]["p99"]
            lo, hi = M.CAM_AGE_TRAIN[1] * 1e3, M.CAM_AGE_TEST[1] * 1e3
            rows.append(M.Mark(f"{int(b * 1e3)} ms beat: picture age p99 (worse camera)", lo, "ms (<=, warn to 80)", M.SRC["age_train"]).row(age, True if age <= lo else (None if age <= hi else False)))
    return {"rows": rows, "work_ms": A._st(took), "beats": beats,
            "note": "Ball finding here is an orange threshold stand-in; the learned finder is similar or faster (fr3-ball-net-speed)."}


def t_stereo(c: Ctx) -> dict:
    """Ball placed in 3D from both cameras vs where the arm says it is: needs a stereo calibration first.
    With --fake, the math is exercised on synthetic cameras so the analysis is proven before the rig is."""
    if not c.fake and not c.a.stereo_cal:
        return {"rows": [M.Mark("Stereo calibration available", 1, "file", M.SRC["cal"]).row(None, None)],
                "plan": ["Calibrate both cameras (intrinsics + pose to the arm base) with the fr3/calibration flow; pass under 2 px / 5 mm held out.",
                         "Ball on the paddle at 9+ arm poses spread over the play space; arm rests settle_s before each.",
                         "At each pose record 2 s from both cameras; truth = paddle centre from the arm's forward kinematics + ball radius.",
                         "Triangulate (B interpolated to A's moment); bias per spot <= 5 mm (env.py:33), spread per look <= 1 mm (env.py:34)."],
                "why": "skipped: pass --stereo-cal <json with P_a, P_b and spots> once the calibration exists"}
    rng = np.random.default_rng(0)
    K = np.array([[1040.0, 0, 640], [0, 1040, 360], [0, 0, 1]])
    def cam(pos, look):
        z = (look - pos) / np.linalg.norm(look - pos)
        x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
        R = np.vstack([x, np.cross(z, x), z])
        return K @ np.hstack([R, (-R @ pos)[:, None]])
    Ps = [cam(np.array([1.0, -0.6, 0.6]), np.zeros(3)), cam(np.array([1.0, 0.6, 0.6]), np.zeros(3))]
    truth = rng.uniform(-0.08, 0.08, (9, 3)) + [0, 0, 0.4]
    seen = np.array([[A.triangulate(Ps, [A.project(P, X) + rng.normal(0, 0.3, 2) for P in Ps]) for _ in range(50)] for X in truth])
    acc = A.stereo_accuracy(truth, seen)
    rows = [M.Mark("Constant error per spot (bias) p99", M.OFFSET_M * 1e3, "mm (<=)", M.SRC["offset"]).row(acc["bias_p99_mm"], acc["bias_p99_mm"] <= M.OFFSET_M * 1e3),
            M.Mark("Spread per look, worst axis", M.NOISE_M * 1e3, "mm (<=)", M.SRC["noise"]).row(acc["noise_worst_mm"], acc["noise_worst_mm"] <= M.NOISE_M * 1e3)]
    return {"rows": rows, "accuracy": acc, "synthetic": True,
            "note": "Synthetic cameras with 0.3 px detection noise: proves the math only, not the rig."}


TESTS = {"discovery": t_discovery, "modes": t_modes, "fps": t_fps, "both": t_both, "latency": t_latency, "sync": t_sync,
         "exposure": t_exposure, "soak": t_soak, "budget": t_budget, "stereo": t_stereo}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cams", nargs="+", help="AVFoundation names, e.g. \"Global Shutter Camera\". Never indices.")
    p.add_argument("--fake", action="store_true", help="fake cameras in virtual time; opens nothing")
    p.add_argument("--fake-faults", action="store_true", help="with --fake: drops, a stall, a slow camera, drift")
    p.add_argument("--tests", default=",".join(ALL))
    p.add_argument("--size", default="1280x720")
    p.add_argument("--fps", type=float, default=M.CARD_FPS)
    p.add_argument("--pix", default="nv12", help="camera pixel format (the ELP needs nv12 or uyvy422)")
    p.add_argument("--seconds", type=float, default=30.0, help="fps / both / still-scene length")
    p.add_argument("--flash-seconds", type=float, default=60.0, help="about two flashes a second; p99 needs 100+")
    p.add_argument("--soak-min", type=float, default=10.0)
    p.add_argument("--stereo-cal", help="json with projection matrices, once calibrated")
    p.add_argument("--no-usb", action="store_true", help="skip the system_profiler USB lookup")
    p.add_argument("--run", help="output folder name under out/fr3/cams/")
    a = p.parse_args(argv)
    if not a.fake and not a.cams:
        p.error("give --cams \"Name A\" \"Name B\" (AVFoundation names) or --fake")
    if a.fake_faults and not a.fake:
        p.error("--fake-faults needs --fake")
    for n in a.cams or []:
        D.check_name(n)
    want = [t.strip() for t in a.tests.split(",") if t.strip()]
    for t in want:
        if t not in TESTS:
            p.error(f"unknown test {t!r}; choose from {', '.join(ALL)}")
    c = Ctx(a)
    c.dir.mkdir(parents=True, exist_ok=True)
    if not a.fake and "discovery" not in want:  # never open a name that is missing or shared
        res = D.resolve(c.names, present_now(c.names))
        if not res["ok"]:
            print("cameras not usable:", json.dumps(res["cams"]))
            return 2
    summary = {"run": c.dir.name, "fake": a.fake, "faults": a.fake_faults, "cams": c.names, "size": a.size, "fps": a.fps,
               "pix": a.pix, "date": datetime.datetime.now().isoformat(timespec="seconds"), "tests": {}}
    print(f"camera checks -> {c.dir.relative_to(ROOT)}{'  (FAKE cameras)' if a.fake else ''}")
    for t in want:
        try:
            r = TESTS[t](c)
        except Exception as e:  # noqa: BLE001 - one broken test must not hide the others
            r = {"rows": [], "error": repr(e)}
        v = "error" if "error" in r else verdict(r.get("rows", []))
        r = {"test": t, "verdict": v, "doc": TESTS[t].__doc__.strip().splitlines()[0], **r}
        (c.dir / f"{t}.json").write_text(json.dumps(jsonable(r), indent=1))
        summary["tests"][t] = v
        bad = [x for x in r.get("rows", []) if x["pass"] is not True]
        print(f"{v.upper():5s} {t:10s} {r['doc']}")
        for x in bad[:6]:
            print(f"        {'warn' if x['pass'] is None else 'FAIL'}: {x['what']}: {x['value']} vs {x['limit']} {x['unit']}  [{x['source']}]")
        if "error" in r:
            print("       ", r["error"])
        if r.get("why"):
            print("       ", r["why"])
        if "discovery" == t and v != "pass" and not a.fake:
            print("stopping: fix discovery first")
            break
    (c.dir / "summary.json").write_text(json.dumps(jsonable(summary), indent=1))
    return 0 if all(v in ("pass", "skip", "warn") for v in summary["tests"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
