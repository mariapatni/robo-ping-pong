"""The clamper: what stands between a policy's joint targets and the arm, for the next bounce policy (user 2026-12-13).

Every 10 ms it takes the policy's six joint targets and passes on the nearest thing that obeys, in this order:
  1. the base (j1) stays at home: the whole arm never twists (it is the joint that shook, real runs 2026-12-12);
  2. joint speed at most VMAX_DEG and joint acceleration at most AMAX_DEG, braking in time to stop at the target;
  4. (self) no two arm parts closer than SELF_M, checked where the ARM will really be, not where it is told to go:
     the arm runs ARM_DELAY behind the command and smooths it (ARM_TAU), so at speed it cuts corners. Each tick the
     clamper predicts the arm's path through the commands already sent, this one, and a full brake after it.
  3. the paddle and wrist stay at least 10 in (25.4 cm) above the table top, the forearm at least FOREARM_M,
     including where the arm would come to rest if it braked now (so it can always stop short).
The keep-out guard (fr3/comms/guard.py: the arm never into itself or the table) still checks what comes out.

Numbers (sim and real, 2026-12-13; dashboard "Next policy", fr3/dash/static/proposals/fr3-bounce7.json):
  - a steady rally 15-30 cm high needs the paddle at only 0.15-0.3 m/s at contact; the toss from rest needs it to brake
    a little harder than gravity (> 9.8 m/s2), which is ~1000-1300 deg/s2 on joints 2 and 4;
  - the real toss today: joints 2/4 measured ~2000 deg/s2 (asked for 3500-5300) and 150-170 deg/s, paddle 2-2.6 g.
"""

from __future__ import annotations

import math

import numpy as np

VMAX_DEG = 120.0  # deg/s, every joint (the arm's own limit is 180)
AMAX_DEG = 1500.0  # deg/s2, every joint (toss needs ~1000-1300; the real arm did ~2000 measured)
WALL_ACC_DEG = 400.0  # deg/s2: the soft walls brake this gently (10 deg from a wall: at most 89 deg/s outward, 2 deg: 40)
LOCK = 0  # joint index held at home: the base
TABLE_IN = 10.0
FLOORS = {"paddle": TABLE_IN * 0.0254, "wrist3_link": TABLE_IN * 0.0254, "wrist2_link": TABLE_IN * 0.0254,
          "wrist1_link": 0.15, "forearm_link": 0.15}  # m above the table top; shoulder and upper arm sit by the base
TICK = 0.010
NEAR_M = 0.012  # m: parts one or two links apart (wrist 1 - wrist 3, base - upper arm)
SEE_M = 0.080  # m: pairs closer than this are looked at (35 mm saw a fast fold too late to stop at 20)
LIP = 1.1  # m: no point of the arm and paddle is further than this from any joint axis (reach 0.9 m + paddle)
SELF_M = 0.020  # m: the clamper keeps arm parts this far apart (the guard's hard line is 10 mm), on the predicted ARM path
ARM_DELAY, ARM_TAU = 0.075, 0.160  # s: worst seen: 75 ms delay (fast strokes, train.REAL); 160 ms smoothing (fit, low-point tour 12-13 at 20 deg/s)


class Clamp:
    def __init__(self, home, vmax_deg=VMAX_DEG, amax_deg=AMAX_DEG, lock=LOCK, floors=None, dt=TICK, self_m=SELF_M,
                 walls=None, wall_acc_deg=WALL_ACC_DEG):
        import mujoco

        from fr3.comms.guard import shared

        g = shared().fork()
        # its own look-out for the self rule: the shared guard only reports pairs within 15 mm
        from fr3.comms.guard import Guard
        sg = self.g = Guard(margin=SEE_M)
        self.guard_m = g.margin
        self.self_m = self_m
        par = sg.m.body_parentid

        def depth(b):
            n = 0
            while b > 0:
                b, n = int(par[b]), n + 1
            return n
        home_deg = np.degrees(np.asarray(home, float))
        # parts 1-2 links apart move relative to each other through one or two joints only: NEAR_M; the rest self_m.
        # A pair home already brings inside that keeps what home gives it less 2 mm, never under the guard's 10 mm.
        self.allow = {}
        self._depth = depth
        d_home = sg.pairs(home_deg)
        self._home_pairs = d_home
        self.fl, m = g.arm.floor, g.m
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[i])) for i in self.fl.g]
        floors = FLOORS if floors is None else floors
        self.floor = np.array([floors.get(n, -np.inf) for n in names])
        self.names = names
        self.home = np.asarray(home, float)
        self.vmax, self.lock, self.dt = math.radians(vmax_deg), lock, dt
        self.amax = np.radians(np.asarray(amax_deg, float))  # one number, or one per joint (2026-12-14: the wrist may get more)
        # soft walls (user 2026-12-13, "energy function"): (minus, plus) deg about home per joint. Moving OUT toward a
        # wall, the speed allowed is what a gentle wall_acc brake can stop in the room left, 0 at the wall; moving in is
        # never slowed. None: no walls.
        self.walls = None if walls is None else (np.asarray(self.home) - np.radians(walls[0]), np.asarray(self.home) + np.radians(walls[1]))
        self.wall_acc = math.radians(wall_acc_deg)
        self.reset(self.home)

    def reset(self, q):
        self.q, self.v = np.array(q, float), np.zeros(6)
        self.n = {"ticks": 0, "speed": 0, "wall": 0, "table": 0, "table_hard": 0, "lock": 0, "self": 0, "self_hard": 0}
        self.low = np.full(len(self.floor), np.inf)
        self.nd = max(1, round(ARM_DELAY / self.dt))
        self.sent = [self.q.copy() for _ in range(self.nd)]  # the commands the arm has not acted on yet
        self.qa = self.q.copy()  # where the arm is predicted to be now
        self.closest = np.inf
        self.track_closest = True
        if not hasattr(self, "_lever"):
            import mujoco
            self._mj = mujoco
            self._levers()
            self._gp_setup()

    def slack(self, q) -> float:
        """Least (distance - allowed) over arm pairs at q (rad); pairs a home pose already brings close keep the
        guard's own allowance."""
        prs = self.g.pairs(np.degrees(q))
        return min((d - self._allowed(p) for p, d in prs.items()), default=np.inf)

    def _allowed(self, p) -> float:
        a = self.allow.get(p)
        if a is None:
            root = self.g.root
            base = self.g.arm.base if hasattr(self.g.arm, 'base') else -1
            near = all(b in root or b == base for b in p) and abs(self._depth(p[0]) - self._depth(p[1])) <= 2
            a = NEAR_M if near else self.self_m
            if p in self._home_pairs:
                a = max(self.guard_m, min(a, self._home_pairs[p] - 0.002))
            self.allow[p] = a
        return a

    def slack_low(self, q) -> float:
        """A lower bound on slack(q): pairs past what the look-out sees have at least (reach - self_m) to spare."""
        return min(self.slack(q), SEE_M + 0.005 - self.self_m)

    def _pair(self, p):
        """(joint indices that move pair p's parts relative to each other, lever m): only joints between the two parts
        in the chain change their distance, each by at most its angle x the far part's furthest point from it."""
        info = self._pinfo.get(p)
        if info is None:
            jb = self._jbody  # body each joint turns
            b1, b2 = p
            anc1, anc2 = self._ancestors(b1), self._ancestors(b2)
            # a joint moves the pair apart/together if it is an ancestor of exactly one of the two bodies
            js = np.array([j for j in range(6) if (jb[j] in anc1) != (jb[j] in anc2)], int)
            far = [b for b in p if b in self.g.root]
            lev = max((self._lever[j, b] for j in js for b in far if (j, b) in self._lever_ok), default=LIP)
            info = self._pinfo[p] = (js, min(LIP, lev * 1.15 + 0.01) if len(js) else 0.0)
        return info

    def _ancestors(self, b):
        out, par = {b}, self.g.m.body_parentid
        while b > 0:
            b = int(par[b])
            out.add(b)
        return out

    def _levers(self):
        """Furthest point of each arm body from each joint that moves it, over many random poses."""
        import mujoco
        m, g = self.g.m, self.g
        d = mujoco.MjData(m)
        jb = self._jbody = [int(m.jnt_bodyid[j]) for j in g.arm.joints]
        bodies = sorted(g.root)
        geoms = {b: [i for i in range(m.ngeom) if int(m.geom_bodyid[i]) == b and (m.geom_contype[i] or m.geom_conaffinity[i])] for b in bodies}
        lever, ok = np.zeros((6, m.nbody)), set()
        rng = np.random.default_rng(0)
        lo, hi = np.radians(g.lo), np.radians(g.hi)
        for _ in range(300):
            d.qpos[g.arm.qadr] = rng.uniform(lo, hi)
            mujoco.mj_kinematics(m, d)
            for j, jid in enumerate(g.arm.joints):
                ax, at = d.xaxis[jid], d.xanchor[jid]
                for b in bodies:
                    if jb[j] not in self._ancestors(b):
                        continue
                    ok.add((j, b))
                    for i in geoms[b]:
                        v = d.geom_xpos[i] - at
                        lever[j, b] = max(lever[j, b], np.linalg.norm(v - (v @ ax) * ax) + m.geom_rbound[i])
        self._lever, self._lever_ok, self._pinfo = lever, ok, {}

    def _gp_setup(self):
        g = self.g
        gp = g._gp
        keys = [(int(b1), int(b2)) for b1, b2 in gp[:, 2:]]
        uniq = sorted(set(keys))
        self._bp = uniq
        self._row = np.array([uniq.index(k) for k in keys], int)
        self._allow_bp = np.array([self._allowed(k) for k in uniq])
        self._bp_geoms = [np.nonzero(self._row == r)[0] for r in range(len(uniq))]
        info = [self._pair(k) for k in uniq]
        self._bp_js = np.zeros((len(uniq), 6))
        for r, (js, lev) in enumerate(info):
            self._bp_js[r, js] = lev  # lever per joint that moves the pair (0 for the rest)

    def spare(self, q, need) -> np.ndarray:
        """Per body pair, a lower bound on (distance - allowed - need): bounding spheres for every pair at once, measured
        exactly (mj_geomDistance) only where the spheres come within 10 mm of the line."""
        g, m = self.g, self.g.m
        g._pose(np.degrees(q))
        x, gp, rb = g.d.geom_xpos, g._gp, g._rb
        lb = np.linalg.norm(x[gp[:, 0]] - x[gp[:, 1]], axis=1) - rb[gp[:, 0]] - rb[gp[:, 1]]
        sp = lb - self._allow_bp[self._row] - need
        for k in np.nonzero(sp < 0.010)[0]:
            dist = self._mj.mj_geomDistance(m, g.d, int(gp[k, 0]), int(gp[k, 1]), 1.0, g._ft)
            sp[k] = dist - self._allow_bp[self._row[k]] - need
        out = np.full(len(self._bp), np.inf)
        np.minimum.at(out, self._row, sp)
        return out

    def _closest_of(self, r) -> float:
        """Exact least (distance - allowed) of body pair r, the arm model standing at the pose: its shape pairs are
        measured nearest bounding spheres first, until no sphere bound left is under the least found."""
        g = self.g
        ks = self._bp_geoms[r]
        gp, x, rb = g._gp[ks], g.d.geom_xpos, g._rb
        dx = x[gp[:, 0]] - x[gp[:, 1]]
        lb = np.sqrt((dx * dx).sum(1)) - rb[gp[:, 0]] - rb[gp[:, 1]]
        best = np.inf
        for k in np.argsort(lb).tolist():
            if lb[k] >= best:
                break
            best = min(best, self._mj.mj_geomDistance(g.m, g.d, int(gp[k, 0]), int(gp[k, 1]), 1.0, g._ft))
        return best - self._allow_bp[r]

    def path_ok(self, path, need) -> bool:
        """Does every pose on the path keep each pair at least `need` over its line? Measured only where it could fail:
        a pair's distance changes by at most (its lever) x (the summed motion of the joints between its two parts), so
        a measured pair is left alone until it could have used up its spare, and then only that pair is measured again.
        (Measuring all 44 near pairs each time cost 2-4 ms a step in a swing, where the forearm and the wrist pass 2 mm
        over their line; late ticks then had to catch up, and the first live tosses stalled, 2026-12-16.) The answers are
        path_ok_slow's."""
        P = np.asarray(path)
        n = len(P)
        C = np.vstack([np.zeros(6), np.cumsum(np.abs(np.diff(P, axis=0)), axis=0)])  # joint travel so far
        M = C @ self._bp_js.T  # how far each pair could have closed by each pose (only grows)
        g = self.g
        sp = self._cache.get("first")
        if sp is None:
            g._pose(np.degrees(P[0]))
            x, gp, rb = g.d.geom_xpos, g._gp, g._rb
            dx = x[gp[:, 0]] - x[gp[:, 1]]
            sp = np.full(len(self._bp), np.inf)
            np.minimum.at(sp, self._row, np.sqrt((dx * dx).sum(1)) - rb[gp[:, 0]] - rb[gp[:, 1]])
            sp -= self._allow_bp  # sphere bounds: a pair is measured when its own runs out
            if self._ncache > 0:
                self._cache["first"] = sp
        nxt = (M <= sp - need).sum(0)  # the first pose each pair is not known to be clear at
        posed = -1
        while True:
            i = int(nxt.min())
            if i >= n:
                return True
            for r in np.nonzero(nxt == i)[0].tolist():
                d = self._cache.get((i, r)) if i < self._ncache else None
                if d is None:
                    if posed != i:
                        g._pose(np.degrees(P[i]))
                        posed = i
                    d = self._closest_of(r)
                    if i < self._ncache:
                        self._cache[(i, r)] = d
                if d - need < 0:
                    return False
                nxt[r] = max(i + 1, int((M[:, r] <= M[i, r] + d - need).sum()))

    def path_ok_slow(self, path, need) -> bool:
        """Does every pose on the path keep each pair at least `need` over its line? Measured only where it could fail:
        a pair's distance changes by at most (its lever) x (the summed motion of the joints between its two parts), so
        after a measured pose the next poses are skipped until some pair could have used up its spare."""
        P = np.asarray(path)
        n = len(P)
        C = np.vstack([np.zeros(6), np.cumsum(np.abs(np.diff(P, axis=0)), axis=0)])  # joint travel so far
        i = 0
        while i < n:
            sp = self._cache.get((i, need, 0)) if i < self._ncache else None
            if sp is None:
                sp = self.spare(P[i], need)
                if i < self._ncache:
                    self._cache[(i, need, 0)] = sp
            if (sp < 0).any():
                return False
            move = (C[i:] - C[i]) @ self._bp_js.T  # how far each pair could have closed by each later pose
            bad = (move > sp).any(1)
            k = int(np.argmax(bad)) if bad.any() else n - i
            i += max(k, 1)
        return True

    def path_ok_old(self, path, need) -> bool:
        """Does every pose on the path keep slack >= need? Measured only where it could fail: a pair's distance changes
        by at most (its lever) x (the summed motion of the joints between its two parts), and pairs the look-out does
        not see are at least (SEE_M + 5 mm - self_m) above their line and close by at most LIP x all joints' motion.
        So after a measured pose, the next poses are skipped until some pair could have used up its spare."""
        P = np.asarray(path)
        n = len(P)
        C = np.vstack([np.zeros(6), np.cumsum(np.abs(np.diff(P, axis=0)), axis=0)])  # joint travel so far
        i = 0
        while i < n:
            prs = self._cache.get(i) if i < self._ncache else None
            if prs is None:
                prs = self.g.pairs(np.degrees(P[i]))
                if i < self._ncache:
                    self._cache[i] = prs
            nxt = n
            for pr, dist in prs.items():
                spare = dist - self._allowed(pr) - need
                if spare < 0:
                    return False
                js, lev = self._pair(pr)
                if lev <= 0:
                    continue
                t = (C[:, js].sum(1) - C[i, js].sum()) * lev
                k = int(np.searchsorted(t, spare, side="right"))
                nxt = min(nxt, max(k, i + 1))
            t = (C.sum(1) - C[i].sum()) * LIP
            k = int(np.searchsorted(t, SEE_M + 0.005 - self.self_m - need, side="right"))
            nxt = min(nxt, max(k, i + 1))
            i = nxt
        return True

    def path_min(self, path) -> float:
        """Least spare along the path, every pose (exact where it matters, sphere bounds elsewhere)."""
        return min(float(self.spare(x, 0.0).min()) for x in path)

    def arm_path(self, q1, v1, every=1):
        """Predicted arm poses: the queued commands, then q1, then a full brake from v1, the arm following
        ARM_DELAY late with an ARM_TAU smoothing (worst measured), until it settles."""
        cmds = list(self.sent[1:]) + [q1]
        q, v = q1.copy(), v1.copy()
        while np.abs(v).max() > 1e-9:
            v = np.sign(v) * np.maximum(np.abs(v) - self.amax * self.dt, 0)
            q = q + v * self.dt
            cmds.append(q.copy())
        cmds += [q] * int(4 * ARM_TAU / self.dt + 1)
        k, qa, out = self.dt / (ARM_TAU + self.dt), self.qa.copy(), []
        for i, c in enumerate(cmds):
            qa = qa + k * (c - qa)
            if i % every == 0 or i == len(cmds) - 1:
                out.append(qa.copy())
        return out

    def _h(self, q):
        return self.fl.heights(q)

    def _bad(self, q, h_now) -> bool:
        """Below its floor, and lower than it is now (what is already low may only rise)."""
        h = self._h(q)
        # no slack: 1e-6 m let a pose resting on its floor creep down a micron a tick, 1.4 mm in 15 s (lowtour 12-13)
        return bool(((h < self.floor) & (h < h_now - 1e-9)).any())

    def stop_pose(self, q, v):
        return q + v * np.abs(v) / (2 * self.amax)

    def __call__(self, target, check_self: bool = True) -> np.ndarray:
        """The joint target (rad) the arm may have this tick. check_self=False: a tick that is only stepped through and
        never sent (a late loop catching up): speed, acceleration, walls and table as always, the self check left to the
        next call, whose predicted path starts from the commands queued here (2026-12-18: the check ran once per missed
        tick, 2-4 ms each, and a late tick made the next one later)."""
        tgt = np.array(target, float)
        self.n["ticks"] += 1
        if self.lock is not None:
            if abs(tgt[self.lock] - self.home[self.lock]) > 1e-9:
                self.n["lock"] += 1
            tgt[self.lock] = self.home[self.lock]
        if not np.isfinite(tgt).all():
            tgt = self.q.copy()
        q, v, a, dt = self.q, self.v, self.amax, self.dt
        # speed and acceleration: the fastest that can still stop at the target (the streamer's rule, fr3.bounce.sim.Arm)
        d = tgt - q
        s = np.sqrt((a * dt / 2) ** 2 + 2 * a * np.abs(d)) - a * dt / 2
        want = np.copysign(np.minimum(np.minimum(s, self.vmax), np.abs(d) / dt), d)
        if self.walls is not None:
            lo, hi = self.walls
            room = np.where(want > 0, hi - q, q - lo)  # room left in the direction it wants to go
            cap = np.sqrt(2 * self.wall_acc * np.maximum(room, 0.0))
            slow = np.abs(want) > cap
            if slow.any():
                self.n["wall"] += 1
                want = np.where(slow, np.copysign(cap, want), want)
        v1 = v + np.clip(want - v, -a * dt, a * dt)
        if np.abs(want - v1).max() > 1e-9 or np.abs(want).max() < np.abs(d / dt).max() - 1e-9:
            self.n["speed"] += 1
        # the table: this step and where braking from it would end must both be clear
        h_now = self._h(q)
        brake = v + np.clip(-v, -a * dt, a * dt)  # the hardest slow-down allowed
        ok = lambda vv: not self._bad(q + vv * dt, h_now) and not self._bad(self.stop_pose(q + vv * dt, vv), h_now)
        if not ok(v1):
            self.n["table"] += 1
            if ok(brake):
                lo, hi = 0.0, 1.0  # the most of the wanted step that stays clear
                for _ in range(10):
                    mid = (lo + hi) / 2
                    lo, hi = (mid, hi) if ok(brake + mid * (v1 - brake)) else (lo, mid)
                v1 = brake + lo * (v1 - brake)
            else:  # cannot brake in time within the acceleration limit: the table wins, hold still
                self.n["table_hard"] += 1
                v1 = np.zeros(6)
        # self: the arm's predicted path from here, braking after this step, keeps parts SELF_M apart. Compared with
        # braking now (the arm lags, so it may already be committed closer): never worse than that, and never inside.
        # the first poses of every candidate path are the same (they come from commands already sent): measured once
        self._cache, self._ncache = {}, len(self.sent) - 1
        path = lambda vv: self.arm_path(q + vv * dt, vv)
        if check_self and not self.path_ok(path(v1), 0.0):
            self.n["self"] += 1
            need = 0.0
            if not self.path_ok(path(brake), 0.0):
                # the lagging arm is already committed closer than the line: any move no worse than braking now is
                # allowed (backing away included; holding still for ever is not safe either)
                self.n["self_hard"] += 1
                need = self.path_min(path(brake)) - 1e-9
            lo, hi = 0.0, 1.0
            for _ in range(6):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if self.path_ok(path(brake + mid * (v1 - brake)), need) else (lo, mid)
            v1 = brake + lo * (v1 - brake)
        self.v, self.q = v1, q + v1 * dt
        self.sent = self.sent[1:] + [self.q.copy()]
        self.qa = self.qa + (dt / (ARM_TAU + dt)) * (self.sent[0] - self.qa)
        if self.track_closest:  # least spare over the allowed distance, predicted arm (a report only; costs a check)
            self.closest = min(self.closest, float(self.spare(self.qa, 0.0).min()))
        self.low = np.minimum(self.low, self._h(self.q))
        return self.q.copy()

    def report(self) -> dict:
        return {**self.n, "self_spare_mm_predicted": round(self.closest * 1e3, 1), "lowest_cm": {n: round(float(x) * 100, 1) for n, x in zip(self.names, self.low)
                                        if np.isfinite(self.floor[self.names.index(n)])}}
