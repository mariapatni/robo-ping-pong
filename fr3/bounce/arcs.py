"""The end of a run as numbers to draw: for every hit, the flight the policy expected and the one the ball took.

arcs(run_dir) -> {"hits": [{t, x, y, lean, seen: [[t, x, y, z]..], said: [[t, x, y, z]..], miss}], ...}, mm about the
paddle's usual place, for the Longest bounce page. "Said" starts where the ball met the paddle, with the velocity the
policy's own filter gave it before it had seen the new flight (contacts.jsonl). Runs before 2026-12-20 12:00 did not log
that: there it is a plain bounce off the paddle as the joints had it, plus the run's usual extra push ("rebuilt").
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

G, DRAG, E, BLADE_MM = 9.81, 0.13, 0.77, 78.5
LAST_S, STEP, FLOOR_MM = 120.0, 0.012, -350.0


def tail(f: Path, n: int) -> list[dict]:
    """The whole lines in the last n bytes."""
    if not f.exists():
        return []
    with open(f, "rb") as h:
        h.seek(0, 2)
        size = h.tell()
        h.seek(max(0, size - n))
        b = h.read()
    lines = b.split(b"\n")[0 if size <= n else 1:]
    out = []
    for x in lines:
        try:
            out.append(json.loads(x))
        except ValueError:
            pass  # cut short
    return out


def fly(p, v, secs) -> np.ndarray:
    """[[s, x, y, z]..] m: free flight with the air's drag."""
    p, v, out, t = np.array(p, float), np.array(v, float), [], 0.0
    while t <= secs + 1e-9:
        out.append([t, *p])
        for _ in range(4):
            v = v + (np.array([0, 0, -G]) - DRAG * np.linalg.norm(v) * v) * STEP / 4
            p = p + v * STEP / 4
        t += STEP
    return np.array(out)


def _speed(t, B, a, b):
    m = (t > a) & (t < b)
    if m.sum() < 5:
        return None
    s = t[m] - t[m].mean()
    return np.array([np.polyfit(s, B[m, 0], 1)[0], np.polyfit(s, B[m, 1], 1)[0], np.polyfit(s, B[m, 2] + G / 2 * s * s, 1)[0]]), t[m].mean()


def arcs(run: Path, last_s: float = LAST_S) -> dict:
    run = Path(run)
    F = sorted(tail(run / "frames.jsonl", int(40_000 * last_s)), key=lambda f: f["t"])
    T = tail(run / "ticks.jsonl", int(40_000 * last_s))
    over = next((x["t"] for x in T if x["phase"] == "soft"), T[-1]["t"] if T else 0.0)
    F = [f for f in F if f["mode"] == "fly" and over - last_s < f["t"] < over + 1.0 and f["seen"] is not None]
    if len(F) < 20:
        return {"hits": [], "rebuilt": False}
    t, i = np.unique([f["t"] for f in F], return_index=True)
    B = np.array([F[j]["ball_mm"] for j in i]) / 1e3
    tt = np.array([x["t"] for x in T])
    pad = np.array([x["paddle_mm"] for x in T]) / 1e3
    rows = [c for c in tail(run / "contacts.jsonl", int(1_500 * last_s)) if t[0] < c["t"] < over + 0.1]
    rebuilt = not rows
    if rebuilt:
        rows = _rebuild(run, t, B, T, tt, pad)
    c0 = np.median(pad, 0)
    level = float(np.median([r["p"][2] for r in rows])) if rows else 0.0
    out = []
    for j, r in enumerate(rows):
        end = rows[j + 1]["t"] if j + 1 < len(rows) else over + 1.0
        m = (t > r["t"]) & (t < end)
        p, o = np.array(r["p"]), np.array([c0[0], c0[1], level])
        seen = np.c_[t[m], (B[m] - o) * 1e3]
        if j + 1 == len(rows) and (low := np.where(seen[:, 3] < FLOOR_MM)[0]).size:
            seen = seen[:low[0]]
        secs = min(end - r["t"], 0.6) if j + 1 < len(rows) else 2 * max(r["v"][2], 0.5) / G
        said = fly(p, r["v"], secs)
        said = np.c_[said[:, 0] + r["t"], (said[:, 1:] - o) * 1e3]
        miss = None
        if j + 1 < len(rows):
            q = np.array(rows[j + 1]["p"])
            miss = round(float(np.hypot(*(said[-1, 1:3] - (q - o)[:2] * 1e3))), 1)
        f = [np.interp(r["t"], tt, pad[:, k]) for k in (0, 1)]
        out.append({"t": round(r["t"], 3), "x": round((p[0] - f[0]) * 1e3, 1), "y": round((p[1] - f[1]) * 1e3, 1), "lean": [round(v, 4) for v in r["n"]],
                    "seen": np.round(np.r_[[[r["t"], *((p - o) * 1e3)]], seen[::2]], 3).tolist(), "said": np.round(said[::2], 3).tolist(), "miss": miss})
    return {"hits": out, "rebuilt": rebuilt, "blade_mm": BLADE_MM, "over": round(over, 2)}


def _rebuild(run, t, B, T, tt, pad) -> list[dict]:
    from scipy.signal import find_peaks

    from .real import load_policy
    pid = json.loads((run / "summary.json").read_text()).get("policy", "fr3-bounce11") if (run / "summary.json").exists() else "fr3-bounce11"
    geo = load_policy(pid)[3]
    Q = np.radians([x["q_deg"] for x in T])
    grid = np.arange(t[0], t[-1], 0.004)
    z = np.interp(grid, t, B[:, 2]) - np.interp(grid, tt, pad[:, 2])
    at = [grid[k] for k in find_peaks(-np.convolve(z, np.ones(5) / 5, "same"), prominence=0.02)[0]]
    face = lambda s: geo.face_T(np.array([np.interp(s, tt, Q[:, k]) for k in range(6)]))
    rows, extra = [], []
    for a, c, b in zip([t[0] - 0.05, *at], at, [*at[1:], t[-1]]):
        M = face(c)
        rel = np.array([np.interp(c, t, B[:, k]) for k in range(3)]) - M[:3, 3]
        if np.hypot(*rel[:2]) > 0.09 or abs(rel[2]) > 0.08:
            continue
        u, w = _speed(t, B, a + 0.05, c - 0.02), _speed(t, B, c + 0.05, b - 0.02)
        if u is None:
            continue
        n, vp = M[:3, 2], (face(c + 0.01)[:3, 3] - face(c - 0.01)[:3, 3]) / 0.02
        vi = u[0] - np.array([0, 0, G * (c - u[1])])
        v = vi - (1 + E) * ((vi - vp) @ n) * n
        if w is not None:
            extra.append(w[0] + np.array([0, 0, G * (w[1] - c)]) - v)
        rows.append({"t": float(c), "p": (M[:3, 3] + rel).tolist(), "v": v, "n": n[:2].tolist()})
    if extra:
        k = np.median(extra, 0)
        for r in rows:
            r["v"] = r["v"] + k
    return rows
