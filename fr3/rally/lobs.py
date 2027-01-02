"""Record your real lobs with both cameras, and measure them, to replace the guessed person in fr3/rally/sim.py.

    .venv/bin/python -m fr3.rally.lobs --lobs 30                         record (tmux; it never moves the arm)
    .venv/bin/python -m fr3.rally.lobs --measure out/fr3/rally/lobs/<run>   measure a recording again
    .venv/bin/python -m fr3.rally.lobs --test                            drawn pictures, no camera

This file sends nothing to the arm: it only reads the joint angles, and only if the controller answers.

How it goes: the dashboard's picture stream stops (one program per camera) and starts again at the end. Each camera gets
the shortest exposure that is bright enough. Then it says "go"; lob the ball from the couch to where the paddle waits, and
it says the number of every lob it caught. It ends after --lobs, after --seconds, or on Ctrl-C.

  sightings.jsonl   every picture of each camera: when it was taken, and every ball-like thing in it (u, v, size, sure)
  elp-a.bin, .jsonl the pictures around each lob, and one in 16 of the rest (a private home: they stay in out/)
  lobs.json         each lob: where it left you, its speed, height, side angle, where it came down, how well the path fits
  person.json       the numbers that replace the guesses in fr3.rally.sim.Person, each with how many lobs are behind it
  lobs.png          the lobs from the side

A lob is a stretch of two-camera sightings that falls the way a ball falls (gravity and drag) and goes towards the robot.
"""

from __future__ import annotations

import argparse
import json
import queue
import shutil
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from fr3.dash import paths

from . import core as C

OUT = paths.ROOT / "out" / "fr3" / "rally" / "lobs"
LIVE = paths.ROOT / "out" / "fr3" / "cams" / "live"
CAMS = ("elp-a", "elp-b")
W, H = 1280, 720
GAP = 0.030  # m: how far apart the two lines of sight may pass and still be one ball
ROOM = np.array([[-0.6, -2.2, -0.1], [1.5, 0.6, 2.0]])  # m, robot base: where a ball counts
STILL_S = 1.0  # s around a moment: a spot filled for most of it holds no flying ball (a lamp, the poster, a ball lying down)
NEAR = 0.030  # m a sighting may be off the path and still belong to it
LIGHT = 35.0  # mean brightness wanted (0-255); the finder brightens a dark picture up to 6 times
LADDER = (160, 224, 320, 448, 640, 900)  # exposure steps, 12.5 us each: 2 to 11 ms
STUCK_S = 1.5  # s without a picture from a camera: the recording ends, and says so
MAX_BYTES, MIN_FREE = 3_000_000_000, 5_000_000_000


# -- the path of a thrown ball -----------------------------------------------------------------------------------------
def path(p, v, ts, extra=None):
    """Places at times ts (s from p, v; may be negative), with gravity, drag and a constant extra pull."""
    ts, h = np.asarray(ts, float), 0.005
    out = np.empty((len(ts), 3))
    for sign in (1, -1):
        m = ts >= 0 if sign > 0 else ts < 0
        if not m.any():
            continue
        n = int(np.ceil(np.abs(ts[m]).max() / h)) + 1
        P, x, u = [np.asarray(p, float)], np.asarray(p, float), np.asarray(v, float)
        for _ in range(n):
            acc = lambda s: -C.DRAG * float(np.sqrt(s @ s)) * s - np.array([0, 0, C.G]) + (0 if extra is None else extra)
            w = u + 0.5 * sign * h * acc(u)
            x, u = x + sign * h * w, u + sign * h * acc(w)
            P.append(x)
        P, g = np.array(P), np.arange(n + 1) * h
        out[m] = np.c_[[np.interp(np.abs(ts[m]), g, P[:, i]) for i in range(3)]].T
    return out


def fit(t, X, t0, rounds=3):
    """The thrown-ball path through places X at times t -> (p, v at t0, distance of each place from it)."""
    s, curve = t - t0, np.zeros_like(X)
    A = np.c_[np.ones(len(s)), s]
    curve[:, 2] = -0.5 * C.G * s ** 2
    for _ in range(rounds):
        p, v = np.linalg.lstsq(A, X - curve, rcond=None)[0]
        Q = path(p, v, s)
        curve = Q - (p + s[:, None] * v)
    return p, v, np.linalg.norm(X - Q, axis=1)


# -- from two cameras' sightings to lobs -------------------------------------------------------------------------------
def moving(rows, fps=80.0):
    """Take out what sits in one spot: a 6 px cell with something in it in most pictures of the STILL_S around this one.
    (Counted over the whole recording, the top of every lob became such a spot: 30 lobs pass it slowly.)"""
    n = {}
    cell = lambda z: (int(z[0] // 6), int(z[1] // 6))
    for t, zs in rows:
        for c in {cell(z) for z in zs}:
            n.setdefault(c, []).append(t)
    n = {c: np.array(ts) for c, ts in n.items() if len(ts) > 0.5 * STILL_S * fps}

    def still(t, z):
        ts = n.get(cell(z))
        return ts is not None and np.diff(np.searchsorted(ts, [t - STILL_S / 2, t + STILL_S / 2]))[0] > 0.5 * STILL_S * fps
    return [(t, [z for z in zs if not still(t, z)]) for t, zs in rows]


def points(a, b, cams):
    """Sightings of both cameras -> (t, x, y, z, gap) wherever the two lines of sight meet. B's ball is carried to the
    moment of A's picture between its two neighbours in time. rows: [(t, [(u, v, r, sure), ...])], undistorted pixels."""
    tb, out = np.array([r[0] for r in b]), []
    for t, zs in a:
        if not zs or len(tb) < 2:
            continue
        j = int(np.searchsorted(tb, t))
        if j == 0 or j == len(tb) or tb[j] - tb[j - 1] > 0.030:
            continue
        f = (t - tb[j - 1]) / max(tb[j] - tb[j - 1], 1e-6)
        both = [(1 - f) * np.array(p[:2]) + f * np.array(q[:2]) for p in b[j - 1][1] for q in b[j][1]
                if np.hypot(p[0] - q[0], p[1] - q[1]) < 110]
        for z in zs:
            o1, d1 = np.asarray(cams[0].p), cams[0].ray(z[0], z[1])
            for w in both:
                o2, d2 = np.asarray(cams[1].p), cams[1].ray(w[0], w[1])
                k = np.linalg.lstsq(np.c_[d1, -d2], o2 - o1, rcond=None)[0]
                p, q = o1 + k[0] * d1, o2 + k[1] * d2
                x, gap = (p + q) / 2, float(np.linalg.norm(p - q))
                if gap < GAP and (x > ROOM[0]).all() and (x < ROOM[1]).all():
                    out.append((t, *x, gap))
    return np.array(out, float).reshape(-1, 5)


def flights(P):
    """Stretches of points that fall the way a ball falls: [(indices, p, v at the first one)]."""
    out, i, n = [], 0, len(P)
    t, X = P[:, 0], P[:, 1:4]
    while i < n:
        k = np.arange(i, np.searchsorted(t, t[i] + 0.16))
        if len(np.unique(t[k])) < 7:
            i += 1
            continue
        for _ in range(3):  # drop what does not belong, at most a third
            p, v, e = fit(t[k], X[k], t[i], 2)
            good = e < max(0.012, 1.5 * np.median(e))
            if good.all():
                break
            k = k[good]
            if len(np.unique(t[k])) < 6:
                break
        if len(np.unique(t[k])) < 6 or np.median(e) > 0.010 or np.linalg.norm(v) < 0.8:
            i += 1
            continue
        for way in (1, -1):  # follow it on, then back, until it leaves the path
            while True:
                edge = t[k[-1]] if way > 0 else t[k[0]]
                m = np.flatnonzero((t > edge) & (t <= edge + 0.09)) if way > 0 else np.flatnonzero((t < edge) & (t >= edge - 0.09))
                m = m[m >= (out[-1][0][-1] + 1 if out else 0)]
                if not len(m):
                    break
                near = k[np.abs(t[k] - edge) < 0.20]  # the last bit of it, so a spinning ball's bend is followed
                p, v, _ = fit(t[near], X[near], t[k[0]], 2)
                m = m[np.linalg.norm(X[m] - path(p, v, t[m] - t[k[0]]), axis=1) < NEAR]
                if not len(m):
                    break
                k = np.sort(np.r_[k, m])
        i = k[-1] + 1
        if out and t[k[0]] - t[out[-1][0][-1]] < 0.20:  # unseen for a moment in mid-flight: one path through both parts?
            both = np.r_[out[-1][0], k]
            if fit(t[both], X[both], t[both[0]])[2].max() < 1.5 * NEAR:
                k = both
                out.pop()
        p, v, _ = fit(t[k], X[k], t[k[0]])
        out.append((k, p, v))
    return out


def is_lob(P, k, p, v):
    return P[k[-1], 0] - P[k[0], 0] >= 0.20 and v[1] > 0.4 and p[1] < -0.35


def polish(a, b, cams, t0, t1, p, v):
    """The path that best explains the pixels themselves, each at its own time -> p, v, pixel error, extra pull."""
    from scipy.optimize import least_squares
    T, Z, K = [], [], []
    for ci, rows in enumerate((a, b)):
        for t, zs in rows:
            if t0 - 1e-6 <= t <= t1 + 1e-6 and zs:
                q = cams[ci].project(path(p, v, [t - t0])[0])[:2]
                z = min(zs, key=lambda z: np.hypot(z[0] - q[0], z[1] - q[1]))
                if np.hypot(z[0] - q[0], z[1] - q[1]) < 25:
                    T.append(t - t0), Z.append(z[:2]), K.append(ci)
    T, Z, K = np.array(T), np.array(Z), np.array(K)

    def err(x):
        X = path(x[:3], x[3:6], T, x[6:9] if len(x) > 6 else None)
        e = np.empty((len(T), 2))
        for c in (0, 1):
            d = (X[K == c] - cams[c].p) @ cams[c].R
            e[K == c] = np.c_[cams[c].f * d[:, 0] / d[:, 2] + cams[c].cx, cams[c].f * d[:, 1] / d[:, 2] + cams[c].cy] - Z[K == c]
        return e.ravel()
    x = least_squares(err, np.r_[p, v], loss="soft_l1", f_scale=1.5, diff_step=1e-4).x
    y = least_squares(err, np.r_[x, 0, 0, 0], loss="soft_l1", f_scale=1.5, diff_step=1e-4, x_scale=np.r_[[1] * 6, [0.3] * 3]).x
    return x[:3], x[3:], float(np.sqrt(np.median(np.square(err(x).reshape(-1, 2)).sum(1)))), y[6:9], len(T)


def measure(a, b, cams, ready):
    """Every lob in a recording, as dicts. ready: where the robot's paddle waits (x, y, z)."""
    a, b = moving(a), moving(b)
    P = points(a, b, cams)
    out = []
    for k, p, v in flights(P):
        if not is_lob(P, k, p, v):
            continue
        t0, t1 = P[k[0], 0], P[k[-1], 0]
        p, v, px, pull, n = polish(a, b, cams, t0, t1, p, v)
        tl, land, vl = C.down_to(p[None], v[None], np.array([ready[2] + C.BALL_R]))
        side = np.array([v[1], -v[0]]) / max(np.hypot(v[0], v[1]), 1e-6)
        D = p[:2] - ready[:2]
        out.append({"t0": round(t0, 4), "t1": round(t1, 4), "sightings": n, "from_m": p.round(4).tolist(), "v_m_s": v.round(4).tolist(),
                    "up_m": round(max(v[2], 0) ** 2 / (2 * C.G), 3), "side_deg": round(float(np.degrees(np.arctan2(D[0], -D[1]))), 1),
                    "dist_m": round(float(np.hypot(*D)), 3), "flight_s": None if np.isnan(tl[0]) else round(float(tl[0]), 3),
                    "lands_m": None if np.isnan(tl[0]) else land[0, :2].round(4).tolist(),
                    "seen_share": None if np.isnan(tl[0]) else round(min((t1 - t0) / float(tl[0]), 1.0), 2),
                    "px_error": round(px, 2), "gap_mm": round(1e3 * float(np.median(P[k, 4])), 1),
                    "bend_m_s2": round(float(pull[:2] @ side), 2), "gravity_off_m_s2": round(float(pull[2]), 2)})
    return out


def person(lobs, ready, target=None):
    """The numbers Person needs, from the lobs. Spread is about your own average, so a wrong idea of the target only
    shows in aim_off_m."""
    L = [x for x in lobs if x["lands_m"] and x["seen_share"] >= 0.5]
    out = {"lobs": len(lobs), "used": len(L), "kind": "real", "enough": len(L) >= 20,
           "not_measured": ["spin (the bend is only a hint)", "how far you can reach", "how you hit a ball that comes back"]}
    if len(L) < 5:
        return out
    land, frm = np.array([x["lands_m"] for x in L]), np.array([x["from_m"] for x in L])
    r = np.random.default_rng(0)
    sd = lambda Q: float(np.sqrt(Q.var(0, ddof=1).mean()))
    boot = [sd(land[r.integers(0, len(L), len(L))]) for _ in range(500)]
    mid = lambda k: [round(float(q), 3) for q in np.percentile([x[k] for x in L], [5, 95])]
    aim = np.asarray(target if target is not None else ready)[:2]
    out["person"] = {"aim_sd": [round(float(q), 3) for q in np.percentile(boot, [5, 95])], "apex": mid("up_m"),
                     "place_sd": round(sd(frm[:, :2]), 3)}
    out.update(aim_sd_m=round(sd(land), 3), aim_off_m=(land.mean(0) - aim).round(3).tolist(),
               over_20cm=round(float((np.linalg.norm(land - land.mean(0), axis=1) > 0.20).mean()), 2),
               you_m=frm.mean(0).round(3).tolist(), from_z_m=[round(float(q), 3) for q in np.percentile(frm[:, 2], [5, 95])],
               side_deg=mid("side_deg"), dist_m=mid("dist_m"), flight_s=mid("flight_s"),
               check={"gravity_off_m_s2": round(float(np.median([x["gravity_off_m_s2"] for x in L])), 2),
                      "gap_mm": round(float(np.median([x["gap_mm"] for x in L])), 1),
                      "px_error": round(float(np.median([x["px_error"] for x in L])), 2)})
    return out


# -- the recorder --------------------------------------------------------------------------------------------------------
def finder():
    """(picture) -> every ball-like thing in it: [(u, v, r, sure)], at most three."""
    from fr3.cams.ball_agree import brighten, centre_by_colour
    from fr3.cams.flight import NetFinder
    f = NetFinder()

    def find(img):
        y = f.heat(brighten(img))
        p, s, out = y[0].copy(), 1280 / f.IW * f.STRIDE, []
        for _ in range(3):
            i, j = np.unravel_index(int(p.argmax()), p.shape)
            if p[i, j] < 0.25:
                break
            z = ((j + 0.5 + float(y[1, i, j])) * s, (i + 0.5 + float(y[2, i, j])) * s, float(np.exp(y[3, i, j])) * 1280 / f.IW)
            zr = centre_by_colour(img, z)
            if zr is not None and np.hypot(zr[0] - z[0], zr[1] - z[1]) < 12:
                z = zr
            out.append((*(float(q) for q in z), float(p[i, j])))
            p[max(i - 2, 0):i + 3, max(j - 2, 0):j + 3] = 0
        return out
    return find


class Eyes:
    """One thread per camera finds the ball in every picture; another packs the pictures."""

    def __init__(self, cams, lenses, finds, dater):
        self.cams, self.lenses, self.finds = cams, lenses, finds
        self.rows, self.ring = [[], []], [deque(), deque()]  # sightings (undistorted); (t, jpg) not yet kept or let go
        self.raw = [[], []]  # (t, sightings in picture pixels), for the file
        self.n, self.lost, self.ms, self.shown = [0, 0], [0, 0], [[], []], [None, None]
        self.off, self.jobs = threading.Event(), [queue.Queue(40), queue.Queue(40)]
        self.th = [threading.Thread(target=f, args=(k,), daemon=True) for k in (0, 1) for f in (self._see, self._pack)]
        self.dater = dater
        for x in self.th:
            x.start()

    def _see(self, k):
        last, when = None, self.dater(self.cams[k])
        while not self.off.is_set():
            ta, img = self.cams[k].latest()
            if ta is None or ta == last:
                time.sleep(0.001)
                continue
            last, t, c = ta, when(ta), time.perf_counter()
            zs = self.finds[k](img)
            un = [(*self.lenses[k].to_controller(z[:3]), z[3]) for z in zs]
            self.rows[k].append((t, un))
            self.raw[k].append((t, zs))
            self.n[k] += 1
            self.shown[k] = (img, zs)
            self.ms[k].append((time.perf_counter() - c) * 1e3)
            try:
                self.jobs[k].put_nowait((t, img, self.n[k]))
            except queue.Full:
                self.lost[k] += 1

    def _pack(self, k):
        while True:
            it = self.jobs[k].get()
            if it is None:
                return
            jpg = cv2.imencode(".jpg", it[1], [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
            self.ring[k].append((it[0], jpg, it[2]))

    def stop(self):
        self.off.set()
        for q in self.jobs:
            q.put(None)
        for x in self.th:
            x.join(timeout=3)


class Keep:
    """Two files per camera: the pictures end to end, and where each one starts (many small files slow the Mac)."""

    def __init__(self, folder):
        self.f = [open(folder / f"{c}.bin", "wb") for c in CAMS]
        self.x = [open(folder / f"{c}.jsonl", "w") for c in CAMS]
        self.bytes, self.n = 0, [0, 0]

    def sweep(self, ring, before, windows):
        for k in (0, 1):
            while ring[k] and ring[k][0][0] < before:
                t, jpg, i = ring[k].popleft()
                if self.bytes < MAX_BYTES and (i % 16 == 0 or any(a <= t <= b for a, b in windows)):
                    self.x[k].write(json.dumps({"t": round(t, 4), "at": self.f[k].tell(), "size": len(jpg)}) + "\n")
                    self.f[k].write(jpg)
                    self.bytes += len(jpg)
                    self.n[k] += 1

    def close(self):
        for f in self.f + self.x:
            f.close()


def say(words):
    try:
        subprocess.Popen(["say", words], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        pass


def show(eyes, n):
    """The dashboard's camera pictures, with the ball ringed and the count."""
    LIVE.mkdir(parents=True, exist_ok=True)
    for k, got in enumerate(eyes.shown):
        if got is None:
            continue
        img = cv2.rotate(got[0], cv2.ROTATE_90_CLOCKWISE)
        for z in got[1]:
            cv2.circle(img, (int(H - 1 - z[1]), int(z[0])), int(z[2]) + 6, (60, 200, 60), 3)
        cv2.rectangle(img, (0, 0), (img.shape[1], 44), (50, 67, 27), -1)
        cv2.putText(img, f"RECORDING LOBS  {n}", (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (233, 242, 246), 2)
        part = LIVE / f"{CAMS[k]}.part.jpg"
        cv2.imwrite(str(part), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        part.replace(LIVE / f"{CAMS[k]}.jpg")


def record(eyes, folder, cams, lobs=30, seconds=300.0, speak=say, pictures=True):
    """Until enough lobs, the time, or Ctrl-C -> how it ended. Writes the sightings and the pictures as it goes."""
    keep, windows, count, done, shown, why = Keep(folder), [], 0, -1e9, 0.0, "time"
    t0 = time.monotonic()
    speak("Go")
    try:
        while time.monotonic() - t0 < seconds:
            time.sleep(0.3)
            now = time.monotonic()
            stuck = [k for k in (0, 1) if now - (eyes.rows[k][-1][0] if eyes.rows[k] else t0) > STUCK_S]
            if stuck:  # Camera B froze 3.5 minutes into a stream, and nothing said so (2026-12-19)
                why = " and ".join(f"Camera {'AB'[k]}" for k in stuck) + " stopped sending pictures"
                speak(why)
                break
            a, b = ([r for r in eyes.rows[k][-400:] if r[0] > max(now - 3.5, done)] for k in (0, 1))
            P = points(a, b, cams)
            for k, p, v in flights(P) if len(P) > 6 else []:
                if is_lob(P, k, p, v) and P[k[-1], 0] < now - 0.25:
                    count += 1
                    done = P[k[-1], 0]
                    windows.append((P[k[0], 0] - 0.5, done + 0.4))
                    speak(str(count))
                    print(f"lob {count}: up {max(v[2], 0) ** 2 / 2 / C.G * 100:.0f} cm, seen {P[k[-1], 0] - P[k[0], 0]:.2f} s", flush=True)
            keep.sweep(eyes.ring, now - 4.5, windows)
            if pictures and now - shown > 0.5:
                shown = now
                show(eyes, count)
            if count >= lobs:
                why = "enough lobs"
                time.sleep(0.5)
                break
    except KeyboardInterrupt:
        why = "stopped by you"
    eyes.stop()
    keep.sweep(eyes.ring, np.inf, windows)
    keep.close()
    with open(folder / "sightings.jsonl", "w") as f:
        for k in (0, 1):
            for t, zs in eyes.raw[k]:
                f.write(json.dumps({"cam": CAMS[k], "t": round(t, 5), "seen": [[round(q, 2) for q in z] for z in zs]}) + "\n")
    secs = time.monotonic() - t0
    return {"why": why, "seconds": round(secs, 1), "counted_live": count, "pictures": eyes.n, "fps": [round(n / secs, 1) for n in eyes.n],
            "found": [round(float(np.mean([bool(z) for _, z in r])) if r else 0.0, 3) for r in eyes.raw], "kept": keep.n, "not_packed": eyes.lost,
            "mb": round(keep.bytes / 1e6), "find_ms": [round(float(np.median(m)), 1) if m else None for m in eyes.ms]}


def ready_place():
    from fr3.bounce.sim import geometry
    g = C.Geo(geometry(C.HOME_DEG))
    f = paths.POLICIES / "fr3-rally1" / "weights.npz"
    k = C.knobs(np.load(f)["x"] if f.exists() else C.START)
    return np.clip(g.fk(g.home[None])[0][0] + [k["rx"], k["ry"], k["rz"]], *C.BOX)


def finish(folder, info=None):
    """Measure a recording: lobs.json, person.json, lobs.png, summary.json."""
    from fr3.bounce.real import Lens
    folder = Path(folder)
    setup = json.loads((folder / "setup.json").read_text())
    lenses = [Lens(c, setup["calibration"][c]) for c in CAMS]
    rows = [[], []]
    for line in (folder / "sightings.jsonl").read_text().splitlines():
        d = json.loads(line)
        k = CAMS.index(d["cam"])
        rows[k].append((d["t"], [(*lenses[k].to_controller(z[:3]), z[3]) for z in d["seen"]]))
    ready = np.array(setup["ready_m"])
    L = measure(*rows, [x.pinhole() for x in lenses], ready)
    q = person(L, ready, setup.get("paddle_m"))
    (folder / "lobs.json").write_text(json.dumps(L, indent=1))
    (folder / "person.json").write_text(json.dumps(q, indent=1))
    old = json.loads((folder / "summary.json").read_text()) if (folder / "summary.json").exists() else {}
    (folder / "summary.json").write_text(json.dumps({**old, **(info or {}), "measured": len(L)}, indent=1))
    if L:
        from fr3.bench.plot import COLORS, Chart
        c = Chart(f"{len(L)} lobs, from the side", "you on the left, the robot on the right; dots: where each came down", "towards the robot (cm)",
                  "height above the table (cm)", x=(-150, 30), y=(0, 140))
        for x in L:
            X = 100 * path(x["from_m"], x["v_m_s"], np.linspace(0, x["flight_s"] or x["t1"] - x["t0"], 30))
            c.plot(X[:, 1], X[:, 2], COLORS[0])
            if x["lands_m"]:
                c.dot(100 * x["lands_m"][1], 100 * (ready[2] + C.BALL_R), COLORS[1])
        c.save(folder / "lobs.png")
    return L, q


# -- with the real cameras -------------------------------------------------------------------------------------------------
def brightness(cam, wait=0.35):
    time.sleep(wait)
    _, img = cam.latest()
    return 0.0 if img is None else float(img.mean())


def light(cams, uids, set_=None):
    """Each camera: the shortest exposure step that is bright enough -> {label: (step, brightness)}."""
    from fr3.cams.exposure import GAIN_MAX, manual
    set_ = set_ or (lambda uid, e: manual(uid, e, GAIN_MAX))
    out = {}
    for lab, cam in zip(CAMS, cams):
        for e in LADDER:
            set_(uids[lab], e)
            m = brightness(cam)
            out[lab] = (e, round(m, 1))
            if m >= LIGHT:
                break
    return out


def paddle_now():
    """Where the paddle is, if the robot is on: read only. None when it is off."""
    from fr3.dash.hardware import _answers
    if not _answers():
        return None
    try:
        from fr3.bounce.real import HOST, PORTS
        from fr3.bounce.sim import geometry
        from fr3.comms.jog_in import read
        return geometry(C.HOME_DEG).face_T(np.radians(read(HOST, PORTS)["actual_joint_pos"]))[:3, 3].round(4).tolist()
    except Exception as e:  # noqa: BLE001 - the lobs count without it
        print("could not read the arm:", e)
        return None


def live(a):
    from fr3.bounce.real import Dater, Lens, newest_pair
    from fr3.cams import exposure
    from fr3.cams.avcam import AvCam
    from fr3.cams.stereo_calib import present_uids
    from fr3.dash.realrun import RealRun, find_runners
    if find_runners():
        raise SystemExit("a real run is going: stop it first")
    if shutil.disk_usage(paths.ROOT).free < MIN_FREE:
        raise SystemExit("under 5 GB free on the disk: make room first")
    session, recs = newest_pair()
    uids = present_uids()
    if not set(CAMS) <= set(uids):
        raise SystemExit("both cameras must be plugged in")
    paddle, ready = paddle_now(), ready_place()
    was = RealRun._stop_stream()
    cams, saved, eyes, folder = [], {}, None, None
    try:
        saved = {c: exposure.get(uids[c]) for c in CAMS}
        for c in CAMS:
            exposure.manual(uids[c], LADDER[2], exposure.GAIN_MAX)
        cams = [AvCam("id:" + uids[c], W, H, 80.0, label=c).start() for c in CAMS]
        end = time.monotonic() + 15
        while min(len(c.recv) for c in cams) < 20:
            if time.monotonic() > end:
                raise SystemExit("a camera sent no pictures: run this in tmux (it has the camera permission)")
            time.sleep(0.05)
        lit = light(cams, uids)
        print("exposure (x 12.5 us) and brightness:", lit, flush=True)
        dark = [c for c in CAMS if lit[c][1] < LIGHT]
        if dark and not a.dark:
            say("Too dark")
            raise SystemExit(f"too dark for {' and '.join(dark)} even at 11 ms: turn the lights on (or --dark to try anyway)")
        if a.check:
            finds = [finder(), finder()]
            for c, f in zip(cams, finds):
                print(c.name, "ball-like things in one picture:", [[round(q, 2) for q in z] for z in f(c.latest()[1])])
            return
        folder = OUT / time.strftime("%Y%m%d-%H%M%S")
        folder.mkdir(parents=True)
        (folder / "setup.json").write_text(json.dumps({"session": session, "uids": uids, "exposure": lit, "ready_m": ready.tolist(),
                                                       "paddle_m": paddle, "note": a.note, "calibration": recs}, indent=1))
        lenses = [Lens(c, recs[c]) for c in CAMS]
        eyes = Eyes(cams, lenses, [finder(), finder()], Dater)
        info = record(eyes, folder, [x.pinhole() for x in lenses], a.lobs, a.seconds)
    finally:
        if eyes is not None:
            eyes.off.set()
        for c in cams:
            c.stop()
        for c, s in saved.items():
            try:
                if s.get("gain", -1) >= 0:  # a frozen camera answers -1: nothing to put back
                    exposure.restore(uids[c], s)
            except Exception as e:  # noqa: BLE001 - say so, and do the other one
                print(f"{c}: exposure not put back: {e}")
        if was:
            RealRun._start_stream(was)
    say("Done. Thank you")
    report(folder, info)


def report(folder, info=None):
    L, q = finish(folder, info)
    print(json.dumps(json.loads((Path(folder) / "summary.json").read_text())))
    for i, x in enumerate(L):
        print(f"{i + 1:3d}  up {100 * x['up_m']:3.0f} cm  from {x['side_deg']:+5.1f} deg, {100 * x['dist_m']:3.0f} cm  lands {x['lands_m']}  "
              f"error {x['px_error']:.1f} px, rays {x['gap_mm']:.0f} mm apart")
    print(json.dumps(q, indent=1))
    ck = q.get("check", {})
    if abs(ck.get("gravity_off_m_s2", 0)) > 0.6 or ck.get("gap_mm", 0) > 12:
        print("WARNING: the cameras do not agree with gravity or each other: calibrate them again before using these numbers")
    print("in", folder)


# -- drawn pictures ----------------------------------------------------------------------------------------------------------
class DrawnCam:
    """A camera that draws known lobs, 82 pictures a second, through the real lens."""

    def __init__(self, lens, lobs, start, shift=0.0):
        self.lens, self.lobs, self.t0, self.shift, self.k = lens, lobs, start, shift, -1
        self.back = np.full((H, W, 3), 110, np.uint8)
        self.img, self.last_pts, self.name = None, None, lens.label

    def latest(self):
        k = int((time.monotonic() - self.t0 - self.shift) * 82)
        if k < 0:
            return None, None
        if k != self.k:
            t, self.k, img = self.t0 + self.shift + k / 82, k, self.back.copy()
            for s, p, v, T in self.lobs:
                if 0 <= t - s <= T:
                    from fr3.cams.flight import BALL_BGR
                    x = path(p, v, [t - s])[0]
                    u, w = self.lens.project(x)[0]
                    z = float((self.lens.T_cb @ np.r_[x, 1])[2])
                    if 0 < u < W and 0 < w < H:
                        cv2.circle(img, (round(u * 16), round(w * 16)), round(self.lens.lens[0] * C.BALL_R / z * 16), BALL_BGR, -1, cv2.LINE_AA, 4)
            self.img, self.ta = img, t + 0.024
        return self.ta, self.img


def drawn(n=4, folder=None, net=False, freeze=None):
    """Draw n known lobs, record them as if real, and compare -> (true lobs, measured lobs, summary)."""
    from fr3.bounce.real import Dater, Lens
    from fr3.cams.ball_agree import newest_stereo
    from fr3.cams.flight import BrightFinder
    session, recs = newest_stereo(anyones=True)
    folder = Path(folder or OUT / ("drawn-" + time.strftime("%Y%m%d-%H%M%S")))
    folder.mkdir(parents=True, exist_ok=True)
    r, ready = np.random.default_rng(1), ready_place()
    t0, lobs = time.monotonic() + 0.5, []
    for i in range(n):
        p = C.YOU + [0.05 * r.normal(), 0.05 * r.normal(), 0]
        v = C.throw(p[None], np.r_[ready[:2] + 0.06 * r.normal(size=2), ready[2] + C.BALL_R][None], r.uniform(0.3, 0.5, 1))[0]
        T = float(C.down_to(p[None], v[None], np.array([ready[2] + C.BALL_R]))[0][0])
        lobs.append((t0 + 0.6 + 1.6 * i, p, v, T))
    lenses = [Lens(c, recs[c]) for c in CAMS]
    (folder / "setup.json").write_text(json.dumps({"session": session, "ready_m": ready.tolist(), "paddle_m": None, "calibration": recs}))
    f = BrightFinder()
    plain = lambda img: [(*z, 1.0)] if (z := f.search(img)) else []
    finds = [finder(), finder()] if net else [plain, plain]
    eyes = Eyes([DrawnCam(lenses[0], lobs, t0), DrawnCam(lenses[1], lobs, t0, 0.005)], lenses, finds, Dater)
    if freeze:  # Camera B stops this many seconds in
        cam, see = eyes.cams[1], eyes.cams[1].latest
        cam.latest = lambda: see() if time.monotonic() - t0 < freeze else (cam.ta, cam.img)
    info = record(eyes, folder, [x.pinhole() for x in lenses], n, 1.6 * n + 4, speak=lambda w: None, pictures=False)
    return lobs, *finish(folder, info), json.loads((folder / "summary.json").read_text()), folder


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lobs", type=int, default=30)
    ap.add_argument("--seconds", type=float, default=300.0)
    ap.add_argument("--note", default="", help="anything worth remembering, e.g. 'with a paddle, from the long couch'")
    ap.add_argument("--dark", action="store_true", help="record even when a camera is too dark")
    ap.add_argument("--check", action="store_true", help="only the light and what each camera sees, then stop")
    ap.add_argument("--measure", help="measure this recording again")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--net", action="store_true", help="--test with the ball network, to time it")
    a = ap.parse_args(argv)
    if a.measure:
        report(a.measure)
    elif a.test:
        true, L, q, info, folder = drawn(net=a.net)
        print(json.dumps(info))
        for (s, p, v, T), x in zip(true, L):
            print("place off", (1e3 * (path(x["from_m"], x["v_m_s"], [s - x["t0"]])[0] - p)).round(1), "mm; px", x["px_error"], "gap", x["gap_mm"], x)
    else:
        live(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
