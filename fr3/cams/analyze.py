"""Turning recorded frame times and brightness into the numbers the sim cares about. Pure functions on
Recording objects (or arrays), so tests can feed them fakes with known faults.

Time words used here:
- photon time: the middle of a frame's exposure, the moment the picture shows;
- L: photon time -> the frame is in Python (recv). What the sim calls picture age is L plus however long the
  newest frame has been waiting when the beat starts (beat_replay).
"""

from __future__ import annotations

import numpy as np

from . import marks as M


def _st(x, scale=1e3) -> dict | None:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return None
    r = lambda v: round(float(v) * scale, 3)
    return {"n": int(len(x)), "mean": r(x.mean()), "std": r(x.std()), "p50": r(np.median(x)),
            "p99": r(np.percentile(x, 99)), "max": r(x.max()), "min": r(x.min())}


# -- frame rate, jitter, drops ----------------------------------------------------------------------------


def intervals(rec, beat: float = M.BEATS_S[0]) -> dict:
    """Delivered rate and the spacing of frames, on the host clock (what the policy sees) and the camera's."""
    t = rec.recv
    if len(t) < 3:
        return {"n": int(len(t)), "fps": 0.0, "ok": False, "why": "fewer than 3 frames"}
    dt = np.diff(t)
    span = t[-1] - t[0]
    use_pts = np.isfinite(rec.pts).sum() > 0.9 * len(t)
    cam_dt = np.diff(rec.pts[np.isfinite(rec.pts)]) if use_pts else dt
    T = float(np.median(cam_dt))
    k = np.round(cam_dt / T)
    missing = int(np.clip(k - 1, 0, None)[cam_dt > 1.5 * T].sum())
    return {"n": int(len(t)), "seconds": round(float(span), 3), "fps": round((len(t) - 1) / span, 3),
            "period_ms": round(T * 1e3, 3), "interval_ms": _st(dt), "camera_interval_ms": _st(cam_dt) if use_pts else None,
            "missing_frames": missing, "drop_rate": round(missing / (len(t) + missing), 5),
            "gaps_over_beat": int((dt > beat).sum()), "longest_gap_ms": round(float(dt.max()) * 1e3, 3),
            "interval_from": "pts" if use_pts else "recv"}


def pts_clock(rec) -> dict:
    """Is AVFoundation's stamp on the host clock? If so recv - pts is the time inside ffmpeg and the pipe, and
    if it grows over a run, frames are queueing somewhere."""
    ok = np.isfinite(rec.pts)
    if ok.sum() < 10:
        return {"clock": "none"}
    d = rec.recv[ok] - rec.pts[ok]
    host = 0.0 <= float(np.median(d)) < 0.5 and float(np.percentile(d, 99) - np.percentile(d, 1)) < 0.1
    out = {"clock": "host" if host else "other"}
    if host:
        t = rec.recv[ok] - rec.recv[ok][0]
        slope = np.polyfit(t, d, 1)[0] if t[-1] > 1 else 0.0
        out.update({"recv_minus_pts_ms": _st(d), "growth_ms": round(float(slope * t[-1]) * 1e3, 3)})
    return out


def beat_replay(recs: list, beat: float, latency: dict | None = None) -> dict:
    """Replay the policy's beat over the recording. At each beat the newest frame of every camera is taken.
    age = beat - recv (+ L if known). A look is missed when some camera has nothing new since the last beat."""
    lo = max(r.recv[0] for r in recs) + beat
    hi = min(r.recv[-1] for r in recs)
    beats = np.arange(lo, hi, beat)
    if len(beats) < 2:
        return {"beats": 0}
    ages, fresh = [], []
    for r in recs:
        i = np.searchsorted(r.recv, beats, side="right") - 1
        a = beats - r.recv[i]
        if latency and latency.get(r.name) is not None:
            a = a + latency[r.name]
        ages.append(a)
        fresh.append(np.r_[True, np.diff(i) > 0])
    worst = np.max(ages, axis=0)
    missed = ~np.all(fresh, axis=0)
    return {"beat_ms": round(beat * 1e3, 1), "beats": int(len(beats)), "picture_age_ms": _st(worst),
            "per_camera_age_ms": {r.name: _st(a) for r, a in zip(recs, ages)},
            "missed_looks": round(float(missed[1:].mean()), 5), "includes_latency": bool(latency)}


# -- flashes: latency, exposure, camera-to-camera offset ----------------------------------------------------


def flash_signal(rec) -> tuple[np.ndarray, list]:
    """The brightness of the grid cells that change most with the flash, scaled 0 (dark) .. 1 (lit)."""
    lum = rec.lum.reshape(len(rec.lum), -1)
    c = np.percentile(lum, 95, axis=0) - np.percentile(lum, 5, axis=0)
    cells = np.where((c >= 0.5 * c.max()) & (c >= 20))[0]
    if not len(cells):
        return np.full(len(lum), np.nan), []
    s = lum[:, cells].mean(axis=1)
    lo, hi = np.percentile(s, 5), np.percentile(s, 95)
    return (s - lo) / max(hi - lo, 1e-6), [int(x) for x in cells]


def flash_edges(rec, cmd: np.ndarray, window: float = 0.25) -> dict:
    """For each toggle of the screen: time from the command to the first frame on the new side (edge_to_recv),
    and how many frames caught it half way (they were exposing while the light changed)."""
    s, cells = flash_signal(rec)
    e2r, partial = np.full(len(cmd), np.nan), 0
    if not cells:
        return {"edge_to_recv": e2r, "partial": 0, "cells": [], "found": 0}
    for j, c in enumerate(cmd):
        rising = j % 2 == 0  # the screen starts black
        i0 = np.searchsorted(rec.recv, c, side="right")
        i1 = np.searchsorted(rec.recv, c + window, side="right")
        v = s[i0:i1] if rising else 1 - s[i0:i1]
        hit = np.where(v >= 0.5)[0]
        if not len(hit):
            continue
        k = i0 + hit[0]
        e2r[j] = rec.recv[k] - c
        for q in (k - 1, k):
            x = s[q] if rising else 1 - s[q]
            partial += bool(0.15 < x < 0.85)
    return {"edge_to_recv": e2r, "partial": partial, "cells": cells, "found": int(np.isfinite(e2r).sum())}


MIN_LATENCY_S = 0.002  # below this a measured camera latency is not physical


def latency(rec, cmd: np.ndarray, period: float) -> dict:
    """L, photon -> recv. A frame showing the change arrives edge_to_recv = (wait for the next exposure, uniform
    over one frame) + L after the light changes, so mean(L) = mean(edge_to_recv) - T/2 and the spread of L is
    what is left after taking out the uniform wait. Measured from the screen command, so the screen's own lag is
    in it: an upper bound."""
    f = flash_edges(rec, cmd)
    e = f["edge_to_recv"][np.isfinite(f["edge_to_recv"])]
    if len(e) < 5:
        return {"ok": False, "why": f"only {len(e)} flashes seen; is the screen in view?", "found": len(e), "cells": f["cells"]}
    L = float(e.mean() - period / 2)
    # A USB camera cannot hand over a picture faster than it can send it, so an L of a millisecond or two means the
    # "flashes" were something else changing in view (2026-12-04: 0.3 ms with the camera facing the room).
    if L < MIN_LATENCY_S or len(e) < 0.5 * len(cmd):
        return {"ok": False, "why": f"not credible: L {L*1e3:.1f} ms, {len(e)} of {len(cmd)} flashes; is the screen in view?",
                "found": int(len(e)), "cells": f["cells"]}
    sd = float(np.sqrt(max(e.var() - period ** 2 / 12, 0.0)))
    exp = min(f["partial"] / len(e) / 0.7, 1.0) * period  # partial frames per edge = exposure / period; 0.7 = the 0.15..0.85 band
    return {"ok": True, "flashes": int(len(cmd)), "found": int(len(e)), "cells": f["cells"],
            "edge_to_recv_ms": _st(e), "L_ms": round(L * 1e3, 3), "L_sd_ms": round(sd * 1e3, 3),
            "L_p99_ms": round((L + 2.33 * sd) * 1e3, 3), "L_stderr_ms": round(float(e.std() / np.sqrt(len(e))) * 1e3, 3),
            "exposure_upper_ms": round(exp * 1e3, 3), "is_upper_bound": True}


def offset(rec_a, rec_b, cmd: np.ndarray, Ta: float, Tb: float) -> dict:
    """How much later camera B delivers the same moment than camera A: mean over flashes of the difference in
    edge_to_recv, less the half-frame waits (which differ if their rates differ). Each flash alone is noisy by
    about a frame; the mean is good to its standard error."""
    a, b = flash_edges(rec_a, cmd)["edge_to_recv"], flash_edges(rec_b, cmd)["edge_to_recv"]
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5:
        return {"ok": False, "why": "too few flashes seen by both cameras"}
    d = b[ok] - a[ok]
    off = float(d.mean() - (Tb - Ta) / 2)
    return {"ok": True, "flashes": int(ok.sum()), "b_minus_a_ms": round(off * 1e3, 3),
            "per_flash_sd_ms": round(float(d.std()) * 1e3, 3), "stderr_ms": round(float(d.std() / np.sqrt(ok.sum())) * 1e3, 3)}


def photon_times(rec, L: float) -> np.ndarray:
    """Best estimate of each frame's photon time: the camera's stamp (steadier) moved onto L, or recv - L."""
    clk = pts_clock(rec)
    if clk["clock"] == "host":
        ok = np.isfinite(rec.pts)
        c = float(np.median(rec.pts[ok] - (rec.recv[ok] - L)))
        p = rec.pts - c
        return np.where(ok, p, rec.recv - L)
    return rec.recv - L


def pairing(rec_a, rec_b, La: float, Lb: float, offset_stderr: float = 0.0) -> dict:
    """The two cameras are not synced. Pair each A frame with B: nearest frame (time error up to half a frame) or
    B interpolated to A's moment (error only from the ball's acceleration, but it waits for B's next frame).
    Turned into position error at the balance speed and, for later, a bounce."""
    pa, pb = photon_times(rec_a, La), photon_times(rec_b, Lb)
    pa = pa[(pa > pb[0]) & (pa < pb[-1])]
    if len(pa) < 10 or len(pb) < 10:
        return {"ok": False, "why": "too little overlap"}
    j = np.searchsorted(pb, pa)
    before, after = pa - pb[j - 1], pb[j] - pa
    near = np.minimum(before, after)
    interp = 0.5 * M.TILT_ACC * before * after  # m: linear interpolation error under constant acceleration
    p99 = float(np.percentile(near, 99))
    mm = lambda dt, v: round(float(dt * v) * 1e3, 3)
    return {"ok": True, "frames": int(len(pa)),
            "nearest_ms": _st(near), "interp_wait_ms": _st(after),
            "nearest_error_mm": {"balance_p99": mm(p99, M.V_BALANCE), "keepup_p99": mm(p99, M.V_KEEPUP)},
            "interp_error_mm_p99": round(float(np.percentile(interp, 99)) * 1e3, 5),
            "offset_unknown_mm": {"balance": mm(offset_stderr, M.V_BALANCE), "keepup": mm(offset_stderr, M.V_KEEPUP)},
            "b_faster_than_a_ppm": round(float((np.median(np.diff(pa)) / np.median(np.diff(pb)) - 1) * 1e6), 1)}


# -- brightness and blur ----------------------------------------------------------------------------------


def brightness(rec, cells: list | None = None) -> dict:
    """Is the picture steady? With exposure, gain and white balance locked and the room unchanged, the mean
    brightness should not wander. A slow drift is auto exposure or daylight; a fast wobble is lamp flicker."""
    lum = rec.lum.reshape(len(rec.lum), -1)
    keep = np.setdiff1d(np.arange(lum.shape[1]), cells or [])
    s = lum[:, keep].mean(axis=1)
    if len(s) < 10:
        return {"ok": False, "why": "too few frames"}
    t = rec.recv - rec.recv[0]
    slope = np.polyfit(t, s, 1)[0] if t[-1] > 1 else 0.0
    m = float(s.mean())
    one_s = max(int(len(s) / max(t[-1], 1e-9)), 1)  # frames in one second
    if len(s) > 2 * one_s:
        smooth = np.convolve(s, np.ones(one_s) / one_s, mode="same")
        core = slice(one_s, len(s) - one_s)  # away from the ends, where the average is cut short
        swing, wobble = np.ptp(smooth[core]), np.std((s - smooth)[core])
    else:
        swing, wobble = np.ptp(s), np.std(s)
    return {"ok": True, "mean": round(m, 2), "cv": round(float(s.std() / max(m, 1e-6)), 5),
            "drift": round(float(slope * t[-1] / max(m, 1e-6)), 5),
            "swing_1s": round(float(swing / max(m, 1e-6)), 5), "fast_wobble": round(float(wobble / max(m, 1e-6)), 5)}


def blur(exposure: float) -> dict:
    """How far the ball moves while the shutter is open, against its 40 mm size."""
    b, k = exposure * M.V_BALANCE, exposure * M.V_KEEPUP
    return {"exposure_ms": round(exposure * 1e3, 3), "balance_mm": round(b * 1e3, 3), "keepup_mm": round(k * 1e3, 3),
            "balance_share_of_ball": round(b / M.BALL_D_M, 4), "keepup_share_of_ball": round(k / M.BALL_D_M, 4)}


# -- long runs ----------------------------------------------------------------------------------------------


def soak(rec, window: float = 10.0, beat: float = M.BEATS_S[0]) -> dict:
    t = rec.recv
    if len(t) < 10:
        return {"ok": False, "why": "too few frames"}
    edges = np.arange(t[0], t[-1], window)
    counts = np.histogram(t, bins=np.r_[edges, t[-1]])[0][:-1] if len(edges) > 1 else np.array([len(t)])
    fps = counts / window
    dt = np.diff(t)
    stall = dt > beat
    return {"ok": True, "minutes": round(float((t[-1] - t[0]) / 60), 2), "windows": int(len(fps)),
            "fps_median": round(float(np.median(fps)), 2), "fps_min": round(float(fps.min()), 2) if len(fps) else None,
            "fps_trend_per_10min": round(float(np.polyfit(np.arange(len(fps)) * window, fps, 1)[0] * 600), 3) if len(fps) > 2 else 0.0,
            "stalls_over_beat": int(stall.sum()), "stall_time_s": round(float(dt[stall].sum()), 3),
            "longest_gap_ms": round(float(dt.max()) * 1e3, 2), "events": rec.events, "clock": pts_clock(rec)}


# -- stereo (needs calibration) ----------------------------------------------------------------------------


def triangulate(Ps: list, uvs: list) -> np.ndarray:
    """Linear (DLT) triangulation of one point seen by several cameras. Ps: 3x4 projection matrices, uvs: pixels."""
    A = []
    for P, (u, v) in zip(Ps, uvs):
        A += [u * P[2] - P[0], v * P[2] - P[1]]
    X = np.linalg.svd(np.asarray(A))[2][-1]
    return X[:3] / X[3]


def project(P, X) -> np.ndarray:
    x = P @ np.r_[X, 1.0]
    return x[:2] / x[2]


def stereo_accuracy(truth: np.ndarray, seen: np.ndarray) -> dict:
    """truth: (n_spots, 3) where the ball really was (e.g. from the arm's pose); seen: (n_spots, n_looks, 3)
    triangulated, ball held still. Bias is the sim's constant offset, the spread its per-look noise."""
    mean = seen.mean(axis=1)
    bias = np.linalg.norm(mean - truth, axis=1)
    sd = seen.std(axis=1).max(axis=1)
    return {"spots": int(len(truth)), "bias_mm": _st(bias), "noise_sd_mm": _st(sd),
            "bias_p99_mm": round(float(np.percentile(bias, 99)) * 1e3, 3), "noise_worst_mm": round(float(sd.max()) * 1e3, 3)}
