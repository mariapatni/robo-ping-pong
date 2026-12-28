"""You and the robot, many tries at once: your shots, the ball, the arm as measured, the two cameras as calibrated.

Measured on the real rig (fr3/bounce/measured.py, HANDOFF.md): bounciness, arm delay and smoothing, camera timing,
pixel noise, misses, how far hits leave from the model. GUESSED, nothing recorded yet: everything about you (Person).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import core as C
from .core import BALL_R, BLADE_R, G, TICK, YOU  # noqa: F401  YOU: Rally 1 and 2's seat, the default

SUB = 5  # ball steps per 10 ms tick


@dataclass(frozen=True)
class Person:
    """A guess at you: how straight your lobs are, how high, how much spin, how far you can reach."""
    aim_sd: tuple = (0.05, 0.11)  # m, one sigma of where your shot comes down (drawn per try)
    apex: tuple = (0.30, 0.55)  # m above your paddle
    spin_sd: float = 12.0  # rad/s
    place_sd: float = 0.04  # m: you do not always hit from the same place
    easy: float = 0.22  # m: you always reach a ball this far from your favourite place ...
    far: float = 0.42  # ... and never one this far; in between, a chance
    slip: float = 0.01  # you miss an easy ball this often
    side_deg: float = 0.0  # above 0: practice shots come from anywhere this far round the robot, each from a new place
    dist: tuple = (0.70, 1.15)  # m from the robot's waiting paddle, when side_deg is above 0
    z: tuple = (0.25, 0.55)  # m: how high you hit it, when side_deg is above 0
    stretch: float = 0.5  # reaching makes your next shot this much (per easy distance) less straight
    seat: tuple = tuple(YOU)  # m: where your paddle meets the ball (Rally 3 on: measured from past real runs)


@dataclass(frozen=True)
class World:
    e: tuple = (0.70, 0.78)
    mu: tuple = (0.25, 0.60)
    drag: tuple = (0.11, 0.16)
    magnus: tuple = (0.0, 0.006)
    delay: tuple = (0.054, 0.072)
    tau: tuple = (0.042, 0.051)
    track_deg: float = 0.1  # joints off by this much for a whole try, one sigma
    face_deg: float = 1.5
    push_sd: float = 0.08  # m/s each hit leaves off the model, every axis, new each hit
    push_try: float = 0.08  # m/s the same for a whole try
    fps: tuple = (81.0, 84.0)
    lat: tuple = (0.028, 0.034)
    late_p: float = 0.04
    px: tuple = (0.5, 1.5)
    miss: tuple = (0.02, 0.12)
    cal_mm: float = 5.0
    cal_deg: float = 0.2
    stamp_ms: float = 2.5
    vmax: float = 120.0
    amax: float = 1500.0
    shots: int = 40  # a rally stops here


def setup():
    from fr3.bounce import sim as S
    return C.Geo(S.geometry(C.HOME_DEG)), S.real_cameras()


class Sim:
    def __init__(s, geo, cams, B, seed, x=None, world=World(), person=Person(), trace=False, player=None, practice=False):
        s.practice = practice  # every lost ball is served again: many shots, for tuning
        s.lost = {}
        s.g, s.cams, s.B, s.W, s.H, s.r = geo, cams, B, world, person, np.random.default_rng(seed)
        r, W = s.r, world
        u = lambda a: r.uniform(*a, B)
        s.e, s.mu, s.drag, s.mag, s.tau = u(W.e), u(W.mu), u(W.drag), u(W.magnus), u(W.tau)
        s.nd = np.round(u(W.delay) / 0.002).astype(int)  # in 2 ms steps
        s.bias = np.radians(W.track_deg) * r.normal(size=(B, 6))
        s.face = np.radians(W.face_deg) * np.c_[r.normal(size=(B, 2)) / 2 ** 0.5, np.zeros(B)]
        s.ptry = W.push_try * r.normal(size=(B, 3))
        s.aim_sd, s.apex = u(person.aim_sd), person.apex
        s.fdt, s.lat, s.px, s.miss = 1 / u(W.fps), u(W.lat), u(W.px), u(W.miss)
        s.nxt = r.uniform(0, 0.012, (B, 2))
        ang = np.radians(W.cal_deg) * r.normal(size=(B, 2, 3)) / 3 ** 0.5
        s.cam_dp, s.cam_dr = W.cal_mm * 1e-3 * r.normal(size=(B, 2, 3)) / 3 ** 0.5, ang
        s.stamp = W.stamp_ms * 1e-3 * r.normal(size=(B, 2))
        s.K = 14
        s.qt, s.qa, s.qz = np.full((2, B, s.K), np.inf), np.full((2, B, s.K), np.inf), np.full((2, B, s.K, 2), np.nan)
        s.you = np.array(person.seat, float)
        s.bot = (player or C.Player)(geo, cams, B, x, W.vmax, W.amax, you=s.you)
        s.t, s.n, s.dips, s.ticks = 0.0, 0, 0, 0
        q = s.bot.q.copy()
        s.hist = np.repeat(q[None], 50, 0)  # commands at 2 ms, newest last
        s.smooth, s.last = q.copy(), q.copy()
        s.c, s.nm = s.pose(q)
        s.meta, s.missed = np.zeros((B, 3)), []  # this shot's side angle (deg), height it goes up (m), spin (rad/s)
        s.p = s.stand(B)
        s.v, s.w = np.zeros((B, 3)), np.zeros((B, 3))
        s.side = np.ones(B, int)  # 1: coming to the robot, 0: going to you
        s.alive, s.hits, s.why = np.ones(B, bool), np.zeros(B, int), np.full(B, "", object)
        s.log = []  # (try, where it lands for you dx dy, apex, off middle, ...)
        s.shot_to = np.zeros((B, 2))
        s.bot.serve(0.0, s.p)
        s.your_shot(np.arange(B), np.zeros(B))
        s.trace = [] if trace else None
        s.peak = np.zeros(B)
        s.last_hit = np.full(B, -9.0)

    def pose(s, q):
        p, n = s.g.fk(q + s.bias)
        n = n + np.cross(s.face, n)
        return p, n / np.linalg.norm(n, axis=1, keepdims=True)

    def stand(s, n):
        """Where you hit from: the couch seat, or (side_deg above 0) anywhere in a fan around the robot."""
        H, r = s.H, s.r
        if not H.side_deg:
            return s.you + np.c_[H.place_sd * r.normal(size=(n, 2)), np.zeros(n)]
        a, d = np.radians(r.uniform(-H.side_deg, H.side_deg, n)), r.uniform(*H.dist, n)
        c = s.bot.ready[:2]
        return np.c_[c[0] + d * np.sin(a), c[1] - d * np.cos(a), r.uniform(*H.z, n)]

    def again(s, m):
        """Practice: a fresh ball from a fresh place."""
        s.p[m] = s.stand(len(m))
        s.bot.f.start(m, s.t, s.p[m], np.zeros((len(m), 3)), 0.05, 3.0)
        for c in (0, 1):
            s.qa[c][m] = np.inf
        s.your_shot(m, np.zeros(len(m)))

    def your_shot(s, m, reach):
        """You lob it towards where the robot waits."""
        r, H = s.r, s.H
        sd = s.aim_sd[m] * (1 + H.stretch * reach / H.easy)
        to = np.tile(s.bot.ready[:3] + [0, 0, 0.02], (len(m), 1))
        to[:, :2] += sd[:, None] * r.normal(size=(len(m), 2))
        s.shot_to[m] = to[:, :2] - s.bot.ready[:2]
        s.v[m] = C.throw(s.p[m], to, r.uniform(*s.apex, len(m)))
        s.w[m] = H.spin_sd * r.normal(size=(len(m), 3))
        D = s.p[m, :2] - s.bot.ready[:2]
        s.meta[m] = np.c_[np.degrees(np.arctan2(D[:, 0], -D[:, 1])), s.v[m, 2] ** 2 / (2 * G), np.linalg.norm(s.w[m], axis=1)]
        s.side[m] = 1

    def end(s, m, why):
        m = m[s.alive[m]]
        if s.practice:
            if why == "still going" or not len(m):
                return
            s.lost[why] = s.lost.get(why, 0) + len(m)
            if why == "robot missed it":
                s.missed.extend(s.meta[m].tolist())
            s.again(m)
            return
        s.alive[m] = False
        s.why[m] = why

    def tick(s):
        B, r, bot, t = s.B, s.r, s.bot, s.t
        # pictures that have arrived
        for _ in range(2):
            for ci in (0, 1):
                j = s.qa[ci].argmin(1)
                m = np.flatnonzero(s.qa[ci][np.arange(B), j] <= t)
                if len(m):
                    bot.frame(m, ci, s.qt[ci][m, j[m]], s.qz[ci][m, j[m]])
                    s.qa[ci][m, j[m]] = np.inf
        cmd = bot.tick(t)
        # the clamper's floor, 10 in: a command that could not stop above it would be changed (fr3/bounce/clamp.py)
        st = cmd + bot.v * np.abs(bot.v) / (2 * bot.am)
        s.dips += (s.alive & (s.g.fk(st)[0][:, 2] < 0.322)).sum()
        s.ticks += s.alive.sum()
        # the arm: delay, then smoothing, in 2 ms steps
        f = np.arange(1, SUB + 1)[:, None, None] / SUB
        s.hist = np.concatenate([s.hist[SUB:], s.last + f * (cmd - s.last)])
        s.last = cmd
        h = 0.002
        for i in range(SUB):
            s.smooth = s.smooth + (h / (s.tau + h))[:, None] * (s.hist[50 - SUB + i - s.nd, np.arange(B)] - s.smooth)
        c1, n1 = s.pose(s.smooth)
        vc, vn = (c1 - s.c) / TICK, (n1 - s.nm) / TICK
        for i in range(SUB):
            s.ball_step(s.c + vc * h * (i + 1), s.nm + vn * h * (i + 1), vc, vn, t + h * (i + 1), h)
            s.shoot(t + h * (i + 1), h)
        s.c, s.nm = c1, n1
        s.n += 1
        s.t = s.n * TICK
        if s.trace is not None:
            s.trace.append((s.t, s.smooth.copy(), s.p.copy(), s.c.copy(), s.nm.copy(), bot.f.x[:, :3].copy(), s.hits.copy(), s.alive.copy()))

    def ball_step(s, c, n, vc, vn, t, h):
        a = -s.drag[:, None] * np.linalg.norm(s.v, axis=1, keepdims=True) * s.v + s.mag[:, None] * np.cross(s.w, s.v)
        a[:, 2] -= G
        z0 = s.p[:, 2].copy()
        s.v = s.v + h * a
        s.v[~s.alive] = 0.0  # a finished try stands still
        s.p = s.p + h * s.v
        s.peak = np.maximum(s.peak, s.p[:, 2])
        rel = s.p - c
        d = (rel * n).sum(1)
        off = np.linalg.norm(rel - d[:, None] * n, axis=1)
        vf = vc + np.cross(np.cross(n, vn), rel)
        m = np.flatnonzero(s.alive & (d < BALL_R) & (d > -0.02) & (off < BLADE_R) & (((s.v - vf) * n).sum(1) < 0) & (t > s.last_hit + 0.05))
        if len(m):
            e = s.e[m] - 0.18 * np.clip((off[m] - 0.045) / 0.015, 0, 1)
            v, w = C.impact(s.v[m], s.w[m], n[m], vf[m], e, s.mu[m])
            s.v[m] = v + s.ptry[m] + s.W.push_sd * s.r.normal(size=(len(m), 3))
            s.w[m], s.side[m], s.last_hit[m] = w, 0, t
            s.peak[m] = s.p[m, 2]
            s.p[m] += (BALL_R - d[m])[:, None] * n[m]
            for j, k in enumerate(m):
                s.log.append([k, off[k], np.nan, np.nan, *s.shot_to[k], 0.0, t, *s.meta[k]])
            s.lastlog = getattr(s, "lastlog", np.zeros(s.B, int))
            s.lastlog[m] = np.arange(len(s.log) - len(m), len(s.log))
        # your side
        m = np.flatnonzero(s.alive & (s.side == 0) & (z0 > s.you[2]) & (s.p[:, 2] <= s.you[2]) & (s.v[:, 2] < 0))
        if len(m):
            D = s.p[m, :2] - s.you[:2]
            dist, H = np.linalg.norm(D, axis=1), s.H
            for j, k in enumerate(m):
                L = s.log[s.lastlog[k]]
                L[2], L[3], L[6] = D[j, 0], D[j, 1], s.peak[k] - s.you[2]
            ok = s.r.random(len(m)) < (1 - H.slip) * np.clip((H.far - dist) / (H.far - H.easy), 0, 1)
            ok &= (s.p[m, 1] < C.LINE_Y) & (s.peak[m] - s.you[2] > 0.10)
            s.end(m[~ok], "robot sent it where you cannot reach")
            g = m[ok]
            s.hits[g] += 1
            s.end(g[s.hits[g] >= s.W.shots], "still going")
            if len(g) and s.practice and s.H.side_deg:
                s.again(g)
            elif len(g):
                s.your_shot(g, dist[ok])
        low = np.flatnonzero(s.alive & (s.p[:, 2] < 0.15))
        if len(low):
            reach = np.linalg.norm(s.shot_to[low], axis=1)
            s.end(low[(s.side[low] == 1) & (reach > 0.20)], "your shot was over 20 cm off")
            s.end(low[(s.side[low] == 1) & (reach <= 0.20)], "robot missed it")
            s.end(low[s.side[low] == 0], "robot hit it too low")

    def shoot(s, t, h):
        for ci, cam in enumerate(s.cams):
            m = np.flatnonzero(s.nxt[:, ci] <= t)
            if not len(m):
                continue
            s.nxt[m, ci] += s.fdt[m]
            c = (s.p[m] - cam.p - s.cam_dp[m, ci]) @ cam.R
            c = c + np.cross(c, s.cam_dr[m, ci])
            uv = np.c_[cam.f * c[:, 0] / c[:, 2] + cam.cx, cam.f * c[:, 1] / c[:, 2] + cam.cy]
            see = (c[:, 2] > 0.2) & (uv[:, 0] > 0) & (uv[:, 0] < cam.w) & (uv[:, 1] > 0) & (uv[:, 1] < cam.h) & (s.r.random(len(m)) > s.miss[m])
            uv += s.px[m][:, None] * s.r.normal(size=uv.shape)
            late = np.where(s.r.random(len(m)) < s.W.late_p, s.r.uniform(0.04, 0.13, len(m)), 0.004 * s.r.random(len(m)))
            j = s.qa[ci][m].argmax(1)
            s.qa[ci][m, j] = np.where(see, t + s.lat[m] + late, np.inf)
            s.qt[ci][m, j], s.qz[ci][m, j] = t + s.stamp[m, ci], uv

    def run(s, seconds=40.0):
        while s.alive.any() and s.t < seconds:
            s.tick()
        s.end(np.arange(s.B), "still going")
        return s


def score(s):
    """Practice: the share of your fair shots that come back where you can play them (by chance of reaching, not luck)."""
    L = np.array(s.log, float).reshape(-1, 11)
    L = L[(np.hypot(L[:, 4], L[:, 5]) <= 0.20)]
    d = np.hypot(L[:, 2], L[:, 3])
    ok = np.clip((s.H.far - d) / (s.H.far - s.H.easy), 0, 1) * (L[:, 6] > 0.12)
    n = len(L) + s.lost.get("robot missed it", 0)
    return float(np.nansum(ok) / max(n, 1)) - 2.0 * s.dips / max(s.ticks, 1), n, float(np.nanmedian(d))


def report(s, name=""):
    h, L = s.hits, np.array(s.log, float).reshape(-1, 11)
    why = {w: f"{np.mean(s.why == w):.0%}" for w in sorted(set(s.why))}
    land = np.hypot(L[:, 2], L[:, 3])
    tried = len(L) + int(np.sum(s.why == "robot missed it"))
    print(f"{name:22s} returns in a row: mean {h.mean():.1f} median {np.median(h):.0f} | >=1 {np.mean(h>=1):.0%} >=5 {np.mean(h>=5):.0%} >=10 {np.mean(h>=10):.0%}"
          f" >=20 {np.mean(h>=20):.0%} | touched {len(L)/max(tried,1):.1%}, off middle {np.nanmedian(L[:,1])*1e3:.0f} mm, lands {np.nanmedian(land)*100:.0f} cm from you, {np.nanmedian(L[:,6])*100:.0f} cm high\n   {why}", flush=True)
    return h
