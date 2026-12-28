# The self-tossing bouncer (Bounce 8; 9: knows the toss's spin, learns the push, plans two hits ahead; 10: keeps the height, joints 2-4 limited together; 11: no self check on missed ticks): the arm centres the ball, tosses it and meets every descent by itself. No network.
#
# This file is not imported as it stands: `python -m fr3.bounce.selftoss_pack` freezes core.py + this file into
# fr3/policies/fr3-bounce8/deploy.py (with `core` = everything above it), and everything (sim, tests, gate, real arm)
# runs that frozen copy. Worked out in out/fr3/bounce/overnight/full_final.py on 2026-12-15; the maths is unchanged.
#
#   CENTER  Balance 3 rolls the ball to the middle; a slow sum learns what "level" really is (TRIM)
#   BOB     one solved stroke = toss + first hit; after the release its pace follows the ball the cameras see (pace),
#           because real tosses leave ~0.3 m/s faster than the sim's; then every hit is planned afresh (bob_)
#   SOFT    ease to the level home pose and stay: the test is over, the hits asked for are done, or the ball is lost
#
# Limits are not this file's job: the clamper (leadclamp.py) and the client's guard come after it.

import types as _types

G, TK = 9.81, core.TICK
BOB, SOFT = "bob", "soft"
REL = 50  # tick of the stroke at which the command lets go of the ball
VM, AM = math.radians(118), math.radians(1480)  # just inside the clamper's 120 / 1500
TRIM = 0.5  # rad/s of lean per metre the resting ball sits off the middle
EXTRA = 0.25  # m/s a real toss leaves faster than the paddle's own path says (15 Dec 2026, 3 of 3 clean runs)
LOST_S = 0.4  # s without the ball while bouncing: stop swinging
EASE_S = 0.8  # s to ease from a swing to level home
SOFT_AFTER = 14  # ticks after REL: a toss-only test follows the stroke this far, then eases to level
ROOM5 = (20.0, (22.0, 35.0), 35.0, 35.0, 30.0, 25.0)
CLAMP = {"kind": "lead", "vmax_deg_s": 120.0, "amax_deg_s2": 1500.0}
# par: st stroke, sw ticks after the first hit before the planner takes over, T flight time s, ad paddle braking at
# impact m/s2, zh hit height m, KD pull to the middle, KV carry-over of the ball's sideways speed, eg bounciness assumed
# before learning, lag trim s, KX follow the ball along x, KI drift sum, trust m of landing doubt that halves the
# correction, amax m/s2 of effort before it hits higher instead, KE share of the height error corrected per hit,
# vmx fastest push m/s, xm most it follows along x m


def quint(p, v, a, p1, v1, a1, T):
    """Coefficients of the smoothest path from (p, v, a) to (p1, v1, a1) in T."""
    d = p1 - (p + v * T + 0.5 * a * T * T)
    e = (v1 - (v + a * T)) * T
    f = (a1 - a) * T * T
    return np.array([p, v, a / 2, (10 * d - 4 * e + 0.5 * f) / T ** 3, (-15 * d + 7 * e - f) / T ** 4, (6 * d - 3 * e + 0.5 * f) / T ** 5])


_U = np.linspace(0, 1, 13)
_A = np.array([[0, 0, 2, 6 * u, 12 * u * u, 20 * u ** 3] for u in _U])
_J = np.array([[0, 0, 0, 6, 24 * u, 60 * u * u] for u in _U])


def effort(p, v, a, p1, v1, a1, T):
    """Hardest push the COMMAND needs along the path (m/s2), the arm's 45 ms smoothing undone."""
    c = quint(p, v, a, p1, v1, a1, T) * T ** np.arange(6)
    return float(np.abs(_A @ c / T ** 2 + 0.045 * (_J @ c) / T ** 3)[1:].max())


def qval(c, t):
    b = t ** np.arange(6)
    d = np.r_[0, np.arange(1, 6) * t ** np.arange(5)]
    dd = np.r_[0, 0, 2, 6 * t, 12 * t * t, 20 * t ** 3]
    return c.T @ b, c.T @ d, c.T @ dd


_w = np.load(Path(__file__).with_name("weights.npz"))
PAR, STR, KH, HZ = _w["par"], _w["C"], _w["K"], _w["hz"]
NS = STR.shape[1]
SETTINGS = ("PUSH0", "PUSH_G", "PUSH_A", "WX", "XF", "AIM", "HOLD", "SPIN0", "GS", "LOOK", "TUP", "TSD", "EL", "LOOKV", "WL", "LMIN", "RMIN", "TGTF", "WX2", "SELF_SKIP",
            "PUSH_LO", "PUSH_N", "PUSH_C", "KDY", "KVY", "WUP", "WIDE", "KW", "FIRST", "FADE")  # tuned with par, frozen in weights.npz


class SelfToss(core.Bouncer):
    PUSH0 = (0.17, 0.0)  # m/s each hit sends the ball away from the robot beyond the model (10 real hits, 2026-12-16)
    PUSH_A = 0.35  # share of each hit's surprise the push learns
    PUSH_N = 0.0  # hits after which the push learns half as fast, and slower still from there (0: always PUSH_A, as Bounce 11)
    PUSH_LO = 0.05  # the slowest it learns
    PUSH_C = 0.4  # m/s: a hit's surprise counts for at most this
    KDY, KVY = 1.0, 1.0  # times KD, KV for the side-to-side lean
    FIRST = (0.0, 0.0)  # KD, KV for the first hit after the toss (0, 0: par's, as Bounce 12)
    FADE = 0.0  # hits over which the return eases from FIRST's KD, KV to par's (the toss leaves the ball well off: 2026-12-21)
    KW = 0.0  # share of the ball's rolling speed (its spin) the lean cancels, beside KV of its sideways speed. A ball that grips
    # leaves with ~0.6 of its speed + 0.4 of its spin's; the spin remembers the last hits: left out, the ball swung with a
    # period of 7 hits (six real runs, 2026-12-21)
    WUP, WIDE = 0.0, 0.045  # s of flight added for a ball landing wide, and the m that gives half of it
    PUSH_G = 1.0  # share of the push the paddle leans against
    HOLD = 14  # tick of the stroke after which the resting ball's place is not trusted (it hops: 11 mm, 2026-12-16)
    SPIN0 = (0.0, 0.0)  # rad/s the toss leaves the ball with (world x, y): it rolls on the face as it is thrown
    GS = 0.0  # share of the lean that held the ball still that is gravity's (the base is not level), not the face's
    LOOK = 0.0  # share of the lean for the hit after next that is planned before the next hit has happened
    TUP = 0.0  # s of flight added (so height) while the ball is well under control
    TSD = 0.05  # m of expected miss that halves TUP: off the middle it bounces lower, then climbs again
    EL = 1.0  # share of the learnt change in bounciness the push uses
    LOOKV = 0.0  # share of the push for the hit after next that is planned from the height the ball will have
    LMIN = 0.04  # s the lean is always given to change: late news moves it gently
    RMIN = 0.045  # s before a hit after which its plan is left alone
    TGTF = 1.0  # share of a new plan (lean) taken per tick; under 1 it averages the cameras' noise
    WX2 = 0.15  # what a m/s of wrong front-back speed costs (see WL)
    SELF_SKIP = 0.0  # 1: ticks the loop missed are clamped without the self check (Bounce 11; 0 gives Bounce 10)
    WL = 0.0  # joints 2-4 limited together: what a rad/s of wrong lean costs against a m/s of wrong height (0: each on its own)
    AIMX = True
    AIM = (0.0, 0.0)  # rad of steady lean during the pumps
    XF = 0.0  # share of the first hit's front-back miss the paddle slides after
    WX = 0.0  # share of the first hit's front-back correction that is used
    par = PAR
    clamp = None  # the clamper, set by whoever runs this: told when the target is a moving path (clamp.lead)
    max_hits = None  # None: keep going. n: ease to level after n hits (0: toss only)
    min_wait = 2.5  # s the ball must have been on the paddle before a toss (the real runner asks for longer: hands)
    max_ease = 3.0  # how far "centred and still" may loosen while it waits

    @staticmethod
    def make_clamp(geo):
        from fr3.bounce.leadclamp import make as _make
        return _make(geo, CLAMP, ROOM5)

    def reset(s, q=None, t=0.0):
        super().reset(q, t)
        s.est.e_hat = 0.77
        s.est.push = np.array(s.PUSH0, float)
        s.est.qa = 0.15  # the ball flies straighter than the old filter assumed
        s.est.Rm[0, 0] = s.est.Rm[1, 1] = 4.0  # (2 px)^2: what the recordings show
        s.zm, s.zl, s.cen, s.bq = [], [], [], []
        s.trim, s.off, s.tin, s.tosses = np.zeros(2), np.zeros(6), t, 0
        s.hit_log, s._nb_seen, s._rel_t, s.over = [], len(s.est.bounces), 1e9, ""
        s.soft_t = None
        s.tilt_map()

    # -- the phases --
    def finish(s, why):
        """Stop swinging: ease to level and stay there."""
        if s.phase != SOFT:
            s.over, s.phase, s.soft_t = why, SOFT, s.t
            # one smooth path, all joints in step: told to go straight home, the joints race each other, the paddle's edge
            # dips on the way and the clamper holds it at the floor for good (sim 2026-12-15)
            s.soft_path = quint(s.q, s.v, np.zeros(6), s.geo.home + s.off, np.zeros(6), np.zeros(6), EASE_S)

    def soft(s):
        """On the way to level home (the balancer's level), then there. Held up by the clamper on the way (a tilted paddle
        at the floor): straight up first, its tilt kept, then home."""
        home, zero = s.geo.home + s.off, np.zeros(6)
        u = s.t - s.soft_t
        if u < EASE_S:
            return qval(s.soft_path, u)[0]
        if s.clamp is None:
            return home
        s.clamp.lead = False
        if u > EASE_S + 0.5 and np.abs(s.clamp.q - home).max() > 0.02 and np.abs(s.clamp.v).max() < 0.01:
            s.soft_t, q0 = s.t, s.clamp.q.copy()
            s.lifts = getattr(s, "lifts", 0) + 1
            if s.lifts % 2:
                T = s.geo.face_T(q0)
                T[2, 3] += 0.06
                s.soft_path = quint(q0, zero, zero, s.geo.ik(T, q0, iters=8), zero, zero, EASE_S)
            else:
                s.soft_path = quint(q0, zero, zero, home, zero, zero, EASE_S)
            return q0
        return home if not getattr(s, "lifts", 0) % 2 else s.clamp.q.copy()

    def tick(s, t, q):
        s.t = t
        if s.phase == SOFT:
            s.joints(t, q)
            return s.soft()
        if s.phase in (core.SETTLE, core.CENTER):
            return s.centre(t, q)
        s.joints(t, q)
        if s.clamp is not None:
            s.clamp.lead = True
        n = int(np.clip(round((t - s.tb) / TK), 1, 6))
        s.tb += n * TK  # ticks the loop missed are stepped through, so the stroke keeps real time
        for i in range(n - 1, 0, -1):
            o = s.bob(t - i * TK)
            if s.phase != BOB:
                return o
            if s.clamp is not None:  # stepped through, never sent: the self check is left to this tick's own call
                s.clamp(o, check_self=s.SELF_SKIP < 0.5)
        s.learn(t, q)
        out = s.bob(t)
        s.count(t)
        if s.phase == BOB:
            if s.max_hits == 0 and s.k >= REL + SOFT_AFTER:
                s.finish("toss done")
            elif s.max_hits and s.n_bounce >= s.max_hits and s.hit_log and t - s.hit_log[-1] > 0.06:
                s.finish(f"{s.max_hits} hits done")
            elif s.flown and t - s.est.last_seen > LOST_S:
                s.finish("ball lost")
        return s.soft() if s.phase == SOFT else out

    def count(s, t):
        """Hits of this toss: real landings (not grazes) after the release."""
        B = s.est.bounces
        for b in B[s._nb_seen:] if len(B) >= s._nb_seen else []:
            if b[0] > s._rel_t + 0.12 and (not s.hit_log or b[0] - s.hit_log[-1] > 0.15):
                s.hit_log.append(b[0])
        s._nb_seen = len(B)
        s.n_bounce = len(s.hit_log)

    def centre(s, t, q):
        if s.clamp is not None:
            s.clamp.lead = False
        e = s.est
        if e.xy is None or t - e.last_seen > 0.5:  # nothing on the paddle: the wait starts when the ball does
            s.tin, s.cen = t, []
        else:
            s.cen = (s.cen + [(t, *e.xy, *e.vxy)])[-60:]
        if not getattr(s, "_wrapped", False):  # the balancer works relative to the level learnt so far
            b = s._balancer()
            if not hasattr(b, "_raw"):
                b._raw = b.act
            b.act = lambda ob: b._raw({**ob, "q": np.asarray(ob["q"], float) - s.M @ s.trim})
            s._wrapped = True
        if s.phase == core.CENTER and e.xy is not None and t - e.last_seen < 0.2:
            s.trim = s.trim - TRIM * np.clip(e.xy, -0.03, 0.03) * TK
            s.trim *= min(1.0, 0.07 / max(np.linalg.norm(s.trim), 1e-9))  # at most 4 deg
        out = super().tick(t, q) + s.M @ s.trim
        s.wants_decision = False
        s.bq = (s.bq + [out.copy()])[-200:]
        if s.phase == core.LAUNCH:
            a = np.array(s.cen)
            wait = t - s.tin
            ease = min(s.max_ease, 1 + max(0.0, wait - 6.0) / 4.0)  # after 6 s it slowly settles for less
            if (wait < s.min_wait or len(a) < 50 or np.linalg.norm(a[:, 1:3].mean(0)) > 0.009 * ease
                    or np.ptp(a[:, 1:3], axis=0).max() > 0.010 * ease or np.linalg.norm(a[-15:, 3:5].mean(0)) > 0.015 * ease):
                s.phase, s.decided_for, s._bal_on = core.CENTER, None, True
        if s.phase != core.LAUNCH:
            return out
        # centred and still: the balancer's average tilt is what "level" really is here
        s.off = np.mean(s.bq, 0) - s.geo.home
        s.off[[0, 1, 2, 4]] = 0
        s.dl, s.dv, s.w_ = np.zeros(2), np.zeros(2), np.zeros(2)
        e.g = -G * s.GS * s.geo.face_T(s.geo.home + s.off)[:2, 2]
        s.gp, s.gd = 1.5, 0.9
        s.k, s.q0, s.q, s.v, s.ik, s.pn = -12, out.copy(), out.copy(), np.zeros(6), None, None
        s.rate, s.took, s.tosses = 1.0, False, s.tosses + 1
        s.phase, s.flown, s.t_free, s.tin = BOB, False, 1e9, t
        s.tb, s.zl, s.lag, s.I = t - TK, [], 0.062, np.zeros(2)
        s.nb, s.ed, s.last_lag = len(e.bounces), False, t
        s.hit_log, s._rel_t, s._nb_seen, s.n_bounce = [], 1e9, len(e.bounces), 0
        # this very tick goes on as the stroke's first
        s.joints(t, q)
        if s.clamp is not None:
            s.clamp.lead = True
        s.tb += TK
        s.learn(t, q)
        return s.bob(t)

    def learn(s, t, q):
        """This run's own arm lag (commanded against measured paddle height), the ball's bounciness, the steady drift."""
        s.zm = (s.zm + [(t, s.geo.face_T(q)[2, 3])])[-70:]
        if t - s.last_lag > 0.1 and len(s.zl) > 45 and len(s.zm) > 35:
            s.last_lag = t
            a, m = np.array(s.zl[-90:]), np.array(s.zm)
            m = m[m[:, 0] > a[0, 0] + 0.1]
            if len(m) > 25 and np.ptp(m[:, 1]) > 0.012:
                G_, z, c = np.arange(0.034, 0.080, 0.003), m[:, 1] - m[:, 1].mean(), []
                for L in G_:
                    y = np.interp(m[:, 0] - L, a[:, 0], a[:, 1])
                    y = y - y.mean()
                    k = float(y @ z) / max(1e-12, float(y @ y))
                    c.append(float(np.sum((z - k * y) ** 2)))
                i = int(np.argmin(c))
                L = G_[i]
                if 0 < i < len(G_) - 1:
                    d = c[i - 1] - 2 * c[i] + c[i + 1]
                    L += 0.003 * 0.5 * (c[i - 1] - c[i + 1]) / d if d > 0 else 0
                s.lag += 0.5 * (L - s.lag)
        B = s.est.bounces
        if len(B) != s.nb:
            s.nb, s.ed = len(B), False
        if B and not s.ed and s.est.mode == "fly" and t - B[-1][0] > 0.10 and s.flown:
            s.ed = True
            tb, p, vi, vm = B[-1]
            x, n = s.est.now(t), s.est.face_at(tb)[:3, 2]
            vp = s.est.pad_vel(tb, p - core.BALL_R * n)
            vo = x[3:6] + np.array([0, 0, G]) * (t - tb) + core.DRAG * np.linalg.norm(x[3:6]) * x[3:6] * (t - tb)
            s.est.learn_bounce(float((vi - vp) @ n), float((vo - vp) @ n))
            s.est.e_hat = float(np.clip(s.est.e_hat, 0.68, 0.86))
            rate = s.PUSH_A if not s.PUSH_N else max(s.PUSH_LO, s.PUSH_A / (1 + len(s.hit_log) / s.PUSH_N))
            s.est.push = np.clip(s.est.push + rate * np.clip(vo[:2] - vm[:2], -s.PUSH_C, s.PUSH_C), -0.45, 0.45)
            s.I = np.clip(s.I + (p[:2] - s.geo.c_home[:2]), -0.15, 0.15)

    def tilt_map(s):
        """Joint 4 and 6 turns for a unit lean of the face along x and y."""
        if not hasattr(s, "M"):
            h = s.geo.home
            N0, J = s.geo.face_T(h)[:2, 2], np.zeros((2, 2))
            for i_, j_ in enumerate((3, 5)):
                d_ = h.copy()
                d_[j_] += 1e-4
                J[:, i_] = (s.geo.face_T(d_)[:2, 2] - N0) / 1e-4
            s.M = np.zeros((6, 2))
            s.M[[3, 5]] = np.linalg.inv(J)

    def face_x(s, c, hit):
        """Where the solved stroke has the paddle's middle, front to back, when it meets the ball."""
        if not hasattr(s, "_fx0"):
            s._fx0 = float(s.geo.face_T(c[min(hit, NS - 1)])[0, 3])
        return s._fx0

    def slide(s):
        """Joint turns (2, 3, 4) that move the face along x by one metre, height and lean kept."""
        if not hasattr(s, "_sl"):
            T = s.geo.face_T(s.geo.home)
            T[0, 3] += 0.01
            s._sl = (s.geo.ik(T, s.geo.home, iters=8) - s.geo.home) / 0.01
            s._sl[[0, 4, 5]] = 0
        return s._sl

    @staticmethod
    def roll(w):
        """The sideways speed at which a ball with spin w would roll along a level face without slipping (m/s, x and y)."""
        return core.BALL_R * np.array([w[1], -w[0]])

    def after(s, p, v, tgt, vp, T1, KD, KV, eg, push):
        """The next hit as planned, played out: lean for the hit after it, time between the two, how far along x it lands."""
        N = np.array([tgt[2], tgt[3], 1.0])
        N /= np.linalg.norm(N)
        vo, wo = core.impact(v, s.est.w, N, np.array([0.0, 0.0, vp]), s.est.e_hat, s.est.mu)
        vo = vo + np.r_[s.est.push, 0.0]
        gap = float(np.clip(2 * vo[2] / G, 0.18, max(0.5, T1 + 0.15)))
        v2 = vo[:2] + s.est.g * gap
        d = p[:2] + 0.5 * (vo[:2] + v2) * gap - s.geo.c_home[:2]
        KY = np.array([1.0, s.kdy]), np.array([1.0, s.kvy])
        vin = max(0.5, G * gap / 2)
        n = (-(KD * KY[0] * d) / T1 - s.PUSH_G * s.est.push - KV * KY[1] * v2 - s.KW * s.roll(wo)) / ((1 + eg) * (push(vin) + vin))
        return np.clip(n, -0.08, 0.08), gap, float(d[0])

    def together(s, want):
        """Joints 2-4 share the height and the front-back lean: the speeds within the limits that spoil the lean least,
        then the height, then the place front to back."""
        lo, hi = np.maximum(s.v[1:4] - AM * TK, -VM), np.minimum(s.v[1:4] + AM * TK, VM)
        if np.all(want >= lo) and np.all(want <= hi):
            return want
        T, J = s.geo.face_T(s.q), np.zeros((3, 3))
        for i in range(3):
            d = s.q.copy()
            d[1 + i] += 1e-4
            A = s.geo.face_T(d)
            J[:, i] = s.WX2 * (A[0, 3] - T[0, 3]) / 1e-4, (A[2, 3] - T[2, 3]) / 1e-4, s.WL * (A[0, 2] - T[0, 2]) / 1e-4
        H = J.T @ J + 1e-5 * np.eye(3)
        v = np.clip(want, lo, hi)
        for _ in range(25):
            for i in range(3):
                v[i] = min(hi[i], max(lo[i], v[i] - H[i] @ (v - want) / H[i, i]))
        return v

    def pace(s, t, ticks, hz, lt):
        """After the release the stroke runs slower or faster so its hit meets the ball where the cameras say it will be."""
        if not s.flown or s.est.mode != "fly":
            want = 1.0
        else:
            l = s.est.landing(t, s.geo.c_home[2] + hz)
            left = None if l is None else l[0] - t - s.lag - lt
            want = s.rate if left is None or left < 0.03 else ticks * TK / left
        s.rate += float(np.clip(np.clip(want, 0.6, 1.25) - s.rate, -0.06, 0.06))

    def bob(s, t):
        o = s.bob_(t)
        if s.phase == BOB:
            z = s.geo.face_T(s.q)[2, 3]
            s.zf = z if not s.zl else s.zf + TK / (0.045 + TK) * (z - s.zf)
            s.zl.append((t, s.zf))  # height the arm should reach one lag later
        return o

    def bob_(s, t):
        st, sw, T1, ad, zh, KD, KV, eg, lt, KX, KI, trust, amax, KE, vmx, xm = s.par
        g, e, k, c = s.geo, s.est, s.k, STR[int(st)]
        s.kdy, s.kvy = s.KDY, s.KVY
        if s.FADE and (m := 1 - len(s.hit_log) / s.FADE) > 0:
            kd, kv = KD + (s.FIRST[0] - KD) * m, KV + (s.FIRST[1] - KV) * m
            s.kdy = (KD * s.KDY + (s.FIRST[0] - KD * s.KDY) * m) / kd
            s.kvy = (KV * s.KVY + (s.FIRST[1] - KV * s.KVY) * m) / kv
            KD, KV = kd, kv
        hit = REL + int(KH[int(st)])
        SW, home, KF = hit + int(sw), g.home + s.off, TK / (0.045 + TK)
        if REL + 6 <= k < hit:
            s.pace(t, hit - k, HZ[int(st)], lt)
        s.k = k + s.rate
        new = k >= SW and not s.took
        s.took = s.took or new
        if k < 0:  # from the balancer's pose to the stroke's start
            f = (k + 13) / 12
            f = f * f * (3 - 2 * f)
            n = s.q0 + (home - s.q0) * f
            s.v = (n - s.q) / TK
            s.q = n
            s.qf = n.copy()
            return s.q.copy()
        if k == REL:
            s.t_free = t + s.lag + 0.035
        if not s.flown and t >= s.t_free:
            s.flown, s._rel_t = True, t
            T = e.face_at(t)
            xy = e.xy if e.xy is not None else np.zeros(2)
            z = np.array([y[1] for y in s.zl[-40:]])
            vz = float(np.max((z[3:] - z[:-3]) / (3 * TK))) + EXTRA
            e.launched(t - 0.005, np.r_[T[:3, 3][:2] + xy, T[2, 3] + core.BALL_R + 0.01], np.array([0, 0, vz - 0.35]), 0.015, 0.12)
            e.w = np.array([s.SPIN0[0], s.SPIN0[1], 0.0])
        if k < SW:  # the solved stroke, with a small lean so the ball stays over the middle
            w = np.zeros(2)
            if k < REL - 6:
                if k < s.HOLD and e.xy is not None:
                    s.wh = -np.clip(s.gp * e.xy + s.gd * e.vxy, -0.035, 0.035)
                w = getattr(s, "wh", w) * (1.0 if k < s.HOLD else max(0.0, 1 - (k - s.HOLD) / 15)) + np.array([0.0, s.AIM[1]])
                if s.AIMX:
                    w = np.array([s.AIM[0], w[1]])
            elif s.flown and e.mode == "fly" and k < hit - 2:
                l = e.landing(t, g.c_home[2] + HZ[int(st)])
                if l is not None:
                    wt = trust ** 2 / (trust ** 2 + float(l[3] @ l[3]) / 2)
                    kd, kv = s.FIRST if s.FIRST[0] else (KD, KV)
                    w = np.clip(wt * (-kd * (l[1][:2] - g.c_home[:2]) / T1 - s.PUSH_G * e.push - kv * l[2][:2]) / (1.77 * 1.9), -0.06, 0.06)
            elif k >= hit - 2:
                w = s.w_
            w = np.array([s.WX * w[0] if s.flown else (w[0] if k < REL - 6 and s.AIMX else 0.0), w[1]])
            s.w_ = w
            dv = np.clip((w - s.dl) / 0.05, -0.9, 0.9)
            s.dv = s.dv + np.clip(dv - s.dv, -0.10, 0.10)
            s.dl = s.dl + s.dv * TK
            i0, i1 = min(int(k), NS - 1), min(int(k) + 1, NS - 1)
            gx = 0.0
            if s.XF and s.flown and e.mode == "fly" and k < hit + 2:
                l = e.landing(t, g.c_home[2] + HZ[int(st)])
                gx = getattr(s, "gx", 0.0) if l is None else s.XF * float(np.clip(l[1][0] - s.face_x(c, hit), -0.05, 0.05))
            elif s.flown:
                gx = getattr(s, "gx", 0.0)
            s.gx = gx
            s.sx, s.sv = (0.0, 0.0) if k < REL else (getattr(s, "sx", 0.0), getattr(s, "sv", 0.0))
            av = np.clip(np.clip((gx - s.sx) / 0.06, -0.35, 0.35) - s.sv, -0.06, 0.06)
            s.sv += float(av)
            s.sx += s.sv * TK
            n = c[i0] + (k % 1) * (c[i1] - c[i0]) + s.off + s.M @ s.dl + s.slide() * s.sx
            s.v = (n - s.q) / TK
            s.q = n.copy()
            o = s.qf
            s.qf = o + KF * (n - o)
            s.qv = (s.qf - o) / TK
            return s.q.copy()
        lag = s.lag + lt
        eg = eg + s.EL * (e.e_hat - 0.77)
        if s.TUP:
            if new:
                s.up = 0.5
            f = e.landing(t, g.c_home[2] + getattr(s, "zh", zh)) if s.flown and e.mode == "fly" else None
            if f is not None:
                m = f[1][:2] - g.c_home[:2] + 0.1 * f[2][:2]  # where it lands, and where it is heading from there
                s.up += 0.1 * (s.TSD ** 2 / (s.TSD ** 2 + float(m @ m)) - s.up)
            T1 = T1 + s.TUP * s.up
        if s.WUP:
            if new:
                s.wu = 0.0
            f = e.landing(t, g.c_home[2] + getattr(s, "zh", zh)) if s.flown and e.mode == "fly" else None
            if f is not None:
                m = f[1][:2] - g.c_home[:2]
                s.wu += 0.2 * (float(m @ m) / (s.WIDE ** 2 + float(m @ m)) - s.wu)
            T1 = T1 + s.WUP * s.wu
        vn = (G * T1 / 2) * (1 - eg) / (1 + eg)  # the push that keeps a steady height
        push = lambda vin: float(np.clip(vn + KE * ((G * T1 / 2 - eg * vin) / (1 + eg) - vn), 0.05, vmx))
        if new:  # take over from where the arm really is on the stroke
            pk = lambda T: np.array([T[2, 3] - g.c_home[2], T[0, 3] - g.c_home[0], T[0, 2], T[1, 2]])
            T0, T_ = g.face_T(s.qf - s.off), g.face_T(s.qf - s.off - s.qv * TK)
            s.p, s.pv, s.pa = pk(T0), (pk(T0) - pk(T_)) / TK, np.zeros(4)
            s.ik, s.ht, s.tgt, s.vp, s.qd = s.qf - s.off, None, np.array([zh, 0.0, 0.0, 0.0]), 0.25, s.qf.copy()
            s.zh, s.rate = zh, 1.0
        x, l = e.now(t), None
        if s.flown and e.mode == "fly":
            l = e.landing(t, g.c_home[2] + s.zh)
            if l is not None and l[0] - t - lag > 0.07:  # time left: meet the ball where the arm can be in time, as low as it can
                vp, best = push(abs(l[2][2])), None
                for z_ in sorted({zh, s.zh, s.zh - 0.008, s.zh + 0.008, s.zh + 0.02}):
                    if not zh <= z_ <= zh + 0.06:
                        continue
                    l_ = e.landing(t, g.c_home[2] + z_) if z_ != s.zh else l
                    if l_ is None or l_[0] - t - lag < 0.05:
                        continue
                    f = effort(s.p[0], s.pv[0], s.pa[0], z_, vp, -ad, l_[0] - t - lag)
                    sc = max(f, amax) + 20 * (z_ - zh)
                    if best is None or sc < best[0]:
                        best = (sc, z_, l_)
                if best is not None:
                    _, s.zh, l = best
        if l is not None:
            tl, p, v, sxy, _ = l
            left, vin = tl - t - lag, abs(v[2])
            wt = trust ** 2 / (trust ** 2 + float(sxy @ sxy) / 2)
            if left > 0.03:
                vp = push(vin)
                d = p[:2] - g.c_home[:2]
                vd = -(KD * np.array([1.0, s.kdy]) * d + KI * s.I) / T1
                n = np.clip(wt * (vd - s.PUSH_G * e.push - KV * np.array([1.0, s.kvy]) * v[:2] - s.KW * s.roll(e.w)) / ((1 + eg) * (vp + vin)), -0.08, 0.08)
                s.ht, s.vp = t + left, vp
                s.tgt = np.array([s.zh, KX * float(np.clip(wt * d[0], -xm, xm)), n[0], n[1]])
            elif s.ht is None or s.ht < t + 0.004:  # that hit is already on its way to the arm: start on the one after
                n, gap, fx = np.zeros(2), T1, 0.0
                if s.LOOK:
                    n, gap, fx = s.after(p, v, s.tgt, s.vp, T1, KD, KV, eg, push)
                s.vp += s.LOOKV * (push(G * gap / 2) - s.vp)
                s.ht, s.zh, s.tgt = tl - lag + gap, zh, np.array([zh, KX * float(np.clip(s.LOOK * wt * fx, -xm, xm)), *(s.LOOK * wt * n)])
        if s.ht is None or s.ht < t:
            s.ht = t + 0.15
        if not hasattr(s, "c0") or new:
            s.ht = max(s.ht, t + 0.06)
        R = s.ht - t
        if s.TGTF < 1.0:
            s.lt_ = s.tgt[2:].copy() if abs(s.ht - getattr(s, "ht_", -9.0)) > 0.06 else s.lt_ + s.TGTF * (s.tgt[2:] - s.lt_)
            s.ht_, s.tgt = s.ht, np.r_[s.tgt[:2], s.lt_]
        if R > s.RMIN or new or not hasattr(s, "c0"):
            s.c0, s.R, s.Rl = t, R, max(s.LMIN, R - 0.025)
            s.cz = quint(s.p[:1], s.pv[:1], s.pa[:1], s.tgt[:1], np.array([s.vp]), np.array([-ad]), R)
            s.cx = quint(s.p[1:2], s.pv[1:2], s.pa[1:2], s.tgt[1:2], 0.0, 0.0, R)
            s.cl = quint(s.p[2:], s.pv[2:], s.pa[2:], s.tgt[2:], 0.0, 0.0, s.Rl)
        u = t + TK - s.c0
        z, xx, ll = qval(s.cz, min(u, s.R + 0.02)), qval(s.cx, min(u, s.R)), qval(s.cl, min(u, s.Rl))
        s.p, s.pv, s.pa = [np.r_[z[i], xx[i], ll[i]] for i in range(3)]
        b = e.bounces[-3:]
        if len(b) >= 3 and all(y[3][2] < 0.25 for y in b) and t - b[0][0] < 0.35 and k > SW + 40:  # it lies on the paddle
            e.landed(t)
            s.phase, s.decided_for, s.still_since, s.recent = core.CENTER, None, None, []
            s.ref.reset(s.q)
            s._bal_on, s.bq, s.cen, s.tin = False, [], [], t
            return s.q.copy()
        w = np.array([-s.p[3], s.p[2]])
        s.ik = g.ik(g.target_T(g.c_home + np.r_[s.p[1], 0, s.p[0]], w), s.ik, iters=3)
        qd = s.ik + s.off
        n = qd + 0.045 * (qd - s.qd) / TK
        s.qd = qd
        vt = (n - s.pn) / TK if s.pn is not None else s.v
        s.pn = n.copy()
        d, b = n - (s.q + vt * TK), 0.5 * AM
        far = np.minimum(np.sqrt((b * TK / 2) ** 2 + 2 * b * np.abs(d)) - b * TK / 2, np.abs(d) / TK)
        if s.WL:
            far[1:4] = np.abs(d[1:4]) / TK * np.min(far[1:4] / np.maximum(np.abs(d[1:4]) / TK, 1e-9))  # the three close their gaps in step
        want = vt + np.copysign(far, d)
        if s.WL:
            want[1:4] = s.together(want[1:4])
        want = np.clip(want, -VM, VM)
        s.v = s.v + np.clip(want - s.v, -AM * TK, AM * TK)
        s.q = s.q + s.v * TK
        return s.q.copy()


for _k in SETTINGS:
    if f"set_{_k}" in _w:  # the prefix keeps WX from looking like a network layer (W0, W1, ...) to the loaders
        _v = _w[f"set_{_k}"]
        setattr(SelfToss, _k, int(_v) if _k == "HOLD" else float(_v) if _v.ndim == 0 else tuple(map(float, _v)))

Bouncer = SelfToss


class Net(Zero):
    """No network: whoever loads a bounce policy expects one, and this one is never asked."""

    def __init__(self, layers=()):
        pass


def make():
    return {"net": Net(), "beat": None, "make": lambda geo, cams: SelfToss(geo, cams, Net())}
