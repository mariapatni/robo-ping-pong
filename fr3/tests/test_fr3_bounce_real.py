"""The real bounce runner (fr3/bounce/real.py) with no arm and no camera: drawn pictures, and the sim standing in."""

import time
from dataclasses import replace

import cv2
import numpy as np
import pytest

from fr3.bounce import core, real
from fr3.bounce.core import BALL_R
from fr3.bounce.evaluate import brain_for, world_for
from fr3.bounce.hitspot import HitBoard
from fr3.bounce.sim import Sim, geometry
from fr3.cams import flight
from fr3.cams.ball import load_colours
from fr3.dash import paths

PID = "fr3-bounce-stereo-1"
CALIB = "20261206-182437"  # a passing two-camera calibration (fr3-two-camera-calib-3)


def lenses():
    return [real.Lens(lab, paths.read_json(paths.ROOT / "fr3" / "calibration" / f"{CALIB}-{lab}.json")) for lab in ("elp-a", "elp-b")]


class DrawnCam:
    """A camera that paints the ball where it is, at 85 fps, on a grey room."""

    def __init__(self, L, ball, t0):
        self.L, self.ball, self.t0 = L, ball, t0
        self.lens = flight.Lens(L.label, L.lens, L.T_bc)

    def latest(self):
        t = self.t0 + np.floor((time.monotonic() - self.t0) * 85) / 85
        img = np.full((real.H, real.W, 3), 110, np.uint8)
        # the ball's outline through the real lens (distortion included), not a disc of the pinhole size
        o = self.L.T_bc[:3, 3]
        d = (self.ball - o) / np.linalg.norm(self.ball - o)
        e1 = np.cross(d, [0, 0, 1.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(d, e1)
        a = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        rim = self.ball + BALL_R * (np.outer(np.cos(a), e1) + np.outer(np.sin(a), e2))
        cv2.fillPoly(img, [np.round(self.L.project(rim) * 16).astype(np.int32)], flight.BALL_BGR, cv2.LINE_AA, shift=4)
        return t, img


def test_seeing_finds_a_drawn_ball_and_hands_the_controller_its_pinhole():
    geo = geometry(tuple(paths.read_json(paths.POLICIES / PID / "card.json")["deploy"]["home_deg"]))
    F = geo.face_T(geo.home)
    ball = (F @ np.r_[0.01, -0.02, BALL_R + 0.12, 1])[:3]  # 12 cm above the blade
    Ls = lenses()
    t0 = time.monotonic()
    eyes = [real.Eye(L, flight.BrightFinder(load_colours())) for L in Ls]  # a painted disc is not what the network learned
    see = real.Seeing([DrawnCam(L, ball, t0) for L in Ls], eyes, lambda: F, lambda k, t: None, t0).start()
    time.sleep(0.4)
    see.stop()
    got = see.drain()
    assert all(n > 10 for n in see.n) and all(f == n for f, n in zip(see.found, see.n))
    for tt, k, z, ta, ms in got:
        assert abs((ta - tt) - real.ARRIVAL) < 1e-9  # dated when taken, not when it arrived
        u, v, r = Ls[k].to_controller(z)
        cam = Ls[k].pinhole()
        uv = cam.project(ball) if hasattr(cam, "project") else None
        pc = Ls[k].T_cb[:3, :3] @ ball + Ls[k].T_cb[:3, 3]
        want = np.array([cam.f * pc[0] / pc[2] + cam.cx, cam.f * pc[1] / pc[2] + cam.cy])
        assert np.hypot(u - want[0], v - want[1]) < 1.5, (k, (u, v), want, uv)
        assert abs(r - cam.f * BALL_R / pc[2]) < 1.5  # was 4 px before the size took both stretches; refine adds ~0.5


class Fed:
    """The sim's frames, as Seeing would hand them over (already the pinhole's)."""

    class _Id:
        def to_controller(self, z):
            return z

    def __init__(self):
        self.eyes = [type("E", (), {"lens": self._Id()})() for _ in range(2)]
        self.latest, self.got = [None, None], []

    def drain(self):
        out, self.got = self.got, []
        return out


class Proxy:
    """Stands in for the controller inside the sim: frames go to Fed, each tick is the Runner's."""

    def __init__(self, bot, fed, run):
        self.bot, self.fed, self.run, self.q = bot, fed, run, None
        self.wants_decision = False

    def frame(self, t, k, z):
        self.fed.got.append((t, k, z, t + real.ARRIVAL, 0.0))

    def tick(self, t, q):
        self.q = q
        why = self.run.step(t)
        assert not why, why
        return self.run.target

    def __getattr__(self, name):
        return getattr(self.bot, name)


def run_both(seed, seconds=8.0):
    brain, B = brain_for(PID)
    w = replace(world_for(PID), real_cams=True, seconds=seconds)
    plain = Sim(w, bouncer=B).reset(seed=seed)
    while plain.run_until_decision():
        plain.bot.decide(brain(plain.bot.obs(plain.t)))
    s = Sim(w, bouncer=B).reset(seed=seed)
    fed = Fed()
    holder = {}
    run = real.Runner(s.bot, brain, fed, lambda: holder["p"].q, send=None, wait_s=5, lost_s=2)
    holder["p"] = s.bot = Proxy(s.bot, fed, run)
    board = HitBoard(s.geo)
    late, real.LATE_S = real.LATE_S, 10 ** 9  # timing is not under test here: the sim is not real time
    try:
        while not s.done:
            s.tick()
            board.update(run.bot)
    finally:
        real.LATE_S = late
    return plain, s, run, board


def test_runner_on_the_sim_does_exactly_what_the_sim_does():
    plain, s, run, board = run_both(seed=2)
    assert plain.bot.n_bounce >= 5
    assert run.bot.n_bounce == plain.bot.n_bounce and abs(s.t - plain.t) < 1e-9
    seq = [p for _, p in run.phases]
    assert seq[:4] == [core.SETTLE, core.CENTER, core.LAUNCH, core.RALLY]  # centres the ball first, then tosses it itself
    assert run.decisions >= plain.bot.n_bounce


def test_paddle_hits_are_where_the_ball_really_met_the_face():
    _, s, run, board = run_both(seed=2)
    hits = board.real_hits()
    assert len(hits) >= 5
    errs = []
    for h in hits:
        e = min(s.ball.events, key=lambda e: abs(e[0] - h["t"]))
        T = s.geo.face_T(run.bot.est.q_at(e[0]))
        loc = T[:3, :3].T @ (np.asarray(e[2]) - T[:3, 3])
        errs.append(np.hypot(*(np.array(h["spot_mm"]) - loc[:2] * 1e3)))
    assert np.median(errs) < 12  # the filter's belief at contact: about 7 mm in sim with the real cameras
    pic = board.picture()
    assert pic.shape == (480, 480, 3) and board.summary()["hits"] == len(hits)


# -- Bounce 8: its own clamper, toss only, the fixed clock -----------------------------------------------------------

B8 = "fr3-bounce8"
B9 = "fr3-bounce9"  # the same runner, with the toss spin and the push per hit known
B10 = "fr3-bounce10"  # height kept, joints 2-4 limited together
B11 = "fr3-bounce11"  # Bounce 10, missed ticks caught up without the self check
TOSSERS = pytest.mark.parametrize("pid", [B8, B9, B10, B11])


def b8_run(seed, max_hits, send=None, clock=None, seconds=28.0, agree=False, pid=B8):
    """The real Runner and clamp_into around the measured sim world. Returns (why, sim, run, clamp, thinking s per tick)."""
    from fr3.bounce.measured import MEASURED, MeasuredSim
    card, mod, net, geo = real.load_policy(pid)
    s = MeasuredSim(replace(MEASURED, seconds=seconds, late_tick=0.0, stall_p=0.0), geo=geo, bouncer=mod.Bouncer).reset(seed=seed)
    bot, fed, holder, out, think = s.bot, Fed(), {}, {"why": ""}, []
    clamp = real.clamp_into(bot, mod, geo, card["deploy"]["room_deg"])
    s.clamp = None  # the runner's clamper does it now
    bot.max_hits = max_hits
    run = real.Runner(bot, net, fed, lambda: holder["p"].q, send=send, wait_s=5, lost_s=2,
                      agree=real.Agree(bot, lambda: geo.face_T(holder["p"].q)) if agree else None)

    class P(Proxy):
        def tick(self, t, q):
            self.q = q
            a = time.perf_counter()
            out["why"] = out["why"] or self.run.step(t)
            think.append(time.perf_counter() - a)
            return self.run.target
    holder["p"] = s.bot = P(bot, fed, run)
    late, real.LATE_S = real.LATE_S, real.LATE_S if clock else 10 ** 9
    try:
        while not s.done and not out["why"]:
            if clock:
                clock.wait()
            s.tick()
    finally:
        real.LATE_S = late
    return out["why"], s, run, clamp, think


@TOSSERS
def test_bounce8_toss_only_tosses_once_and_never_hits(pid):
    why, s, run, clamp, _ = b8_run(3, 0, pid=pid)
    assert s.bot.tosses == 1 and s.bot.n_bounce == 0 and run.phases[-1][1] == "soft"
    assert (clamp.low >= clamp.floor - 1e-9)[np.isfinite(clamp.floor)].all()
    assert run.max_cmd_step[0] == 0  # the base never moves


@TOSSERS
def test_bounce8_stops_after_the_hits_asked_for(pid):
    why, s, run, clamp, _ = b8_run(3, 2, pid=pid)
    assert s.bot.n_bounce >= 2 and s.bot.over == "2 hits done" and run.phases[-1][1] == "soft"


def test_a_changed_policy_loses_its_gate():
    card = paths.read_json(paths.POLICIES / B8 / "card.json")
    assert real.gate_why(B8, card) == ""
    card["deploy"]["keepout"]["deploy_sha256"] = "x"
    assert "changed" in real.gate_why(B8, card)
    del card["deploy"]["keepout"]
    assert "gate" in real.gate_why(B8, card)


def test_clock_keeps_the_beat_whatever_the_work_took():
    t = [0.0]
    c = real.Clock(0.010, now=lambda: t[0], sleep=lambda d: t.__setitem__(0, t[0] + max(d, 1e-5)))
    at = []
    for k in range(50):
        c.wait()
        at.append(t[0])
        t[0] += 0.003 if k != 20 else 0.025  # one tick overruns: the beats it covers are dropped, the beat stays
    assert c.missed == 2
    off = (np.array(at) / 0.010) % 1
    assert np.minimum(off, 1 - off).max() < 0.02


def test_broken_camera_frames_are_noticed():
    ok = cv2.cvtColor(np.full((real.H, real.W, 3), 40, np.uint8), cv2.COLOR_BGR2YUV_I420)
    broken = ok.copy()
    broken[60:] = 0
    assert not real.cut_off(ok) and real.cut_off(broken)


def test_a_resting_ball_counts_only_where_both_cameras_agree():
    """2026-12-16: in daylight Camera A alone took the wooden chair behind the paddle for a ball."""
    card, mod, net, geo = real.load_policy(B8)
    Ls = lenses()
    F = geo.face_T(geo.home)
    bot = mod.Bouncer(geo, [L.pinhole() for L in Ls], net)
    bot.reset(geo.home, 0.0)
    ball = (F @ np.r_[0.01, -0.02, BALL_R, 1])[:3]
    z = [L.pinhole().project(ball) for L in Ls]
    chair = np.array([z[0][0] - 60, z[0][1], 26.0])
    a = real.Agree(bot, lambda: F)
    assert a(0.000, 0, chair) is None and a(0.005, 1, None) is None  # one camera alone: no ball
    held = [L.pinhole().project(ball + [0, 0, 0.19]) for L in Ls]
    for i in range(80):  # 2026-12-16: held 19 cm over the paddle for 3 s, it was taken for a ball resting off-centre
        assert a(0.1 + i * 0.0125, 0, held[0]) is None and a(0.105 + i * 0.0125, 1, held[1]) is None
    got = [all([a(2 + i * 0.0125, 0, z[0]) is not None, a(2.005 + i * 0.0125, 1, z[1]) is not None]) for i in range(40)]
    assert not any(got[:18]) and all(got[22:])  # on the paddle, at one place in both, for a quarter second: a ball
    t = 2.5
    assert a(t + 0.013, 0, chair) is None and a(t + 0.018, 0, z[0]) is not None
    assert a(t + 0.150, 0, z[0]) is not None  # the other camera misses it for a moment: where it was still counts
    assert a(t + 0.600, 0, z[0]) is None
    bot.est.mode = "fly"
    assert a(3.200, 0, chair) is not None  # in flight the filter itself judges


@TOSSERS
def test_bounce8_hits_as_before_when_the_cameras_must_agree(pid):
    why, s, run, clamp, _ = b8_run(3, 3, agree=True, pid=pid)
    assert s.bot.tosses == 1 and s.bot.n_bounce >= 3


def test_one_odd_picture_does_not_blind_the_runner_but_a_lift_does():
    """2026-12-17 08:50: one picture put a rolling ball over the paddle; both cameras were then ignored for 0.25 s."""
    card, mod, net, geo = real.load_policy(B9)
    Ls = lenses()
    F = geo.face_T(geo.home)
    bot = mod.Bouncer(geo, [L.pinhole() for L in Ls], net)
    bot.reset(geo.home, 0.0)
    ball = (F @ np.r_[0.01, -0.02, BALL_R, 1])[:3]
    at = lambda up: [L.pinhole().project(ball + [0, 0, up]) for L in Ls]
    low, high = at(0.0), at(0.06)
    a = real.Agree(bot, lambda: F)
    put = lambda i, z: [a(0.1 + i * 0.0125, 0, z[0]) is not None, a(0.105 + i * 0.0125, 1, z[1]) is not None]
    for i in range(40):
        put(i, low)
    assert all(put(40, low))
    put(41, high)  # one odd instant
    put(42, low)
    assert all(sum([put(i, low) for i in range(43, 60)], []))
    for i in range(60, 68):  # a hand pulls Camera B's centre for 0.1 s: Camera A alone carries on
        assert put(i, [low[0], high[1]]) == [True, False]
    assert all(put(68, low)) and all(put(69, low))
    for i in range(70, 100):  # really lifted: 0.37 s
        put(i, high)
    assert not any(sum([put(i, low) for i in range(100, 115)], []))  # the wait starts again
    for i in range(115, 130):
        put(i, low)
    assert all(put(130, low))


def test_a_ball_beside_something_as_bright_keeps_its_own_centre():
    """2026-12-16: in daylight the old centring circled the ball and the hand (or the chair) together."""
    from fr3.cams.ball_agree import centre_by_colour
    img = np.full((720, 1280, 3), 90, np.uint8)
    cv2.rectangle(img, (520, 300), (594, 420), (150, 180, 225), -1)  # as light as the ball, much less yellow
    cv2.circle(img, (608, 360), 14, (40, 170, 255), -1, cv2.LINE_AA)
    z = centre_by_colour(img, (604.0, 362.0, 12.0))
    assert np.hypot(z[0] - 608, z[1] - 360) < 1.0 and abs(z[2] - 14) < 1.5
    assert centre_by_colour(img, (900.0, 360.0, 12.0)) is None


def test_the_quick_path_check_answers_like_the_slow_one():
    """The clamper's look at its whole braking path, measured pair by pair (2026-12-16); wild targets, so it says no too."""
    from fr3.bounce.clamp import Clamp
    from fr3.bounce.leadclamp import make
    card, _, _, geo = real.load_policy(B8)
    quick, said = Clamp.path_ok, []

    def both(self, path, need):
        a = quick(self, path, need)
        assert a == self.path_ok_slow(path, need)
        said.append(a)
        return a
    rng = np.random.default_rng(4)
    Clamp.path_ok = both
    try:
        for _ in range(6):
            c = make(geo, None, None)
            c.reset(geo.home)
            for i in range(60):
                if i % 15 == 0:
                    tg = geo.home + rng.uniform(-2.2, 2.2, 6)
                c(tg)
    finally:
        Clamp.path_ok = quick
    assert any(said) and not all(said)


def test_a_late_picture_is_dated_by_the_cameras_clock():
    cam = type("Cam", (), {"last_pts": None})()
    d = real.Dater(cam)
    for i in range(100):  # on time: as before, arrival minus ARRIVAL, give or take the arrival's jitter
        cam.last_pts = 5.0 + i * 0.0125
        ta = cam.last_pts + 0.021 + 0.004 * (-1) ** i
        assert abs(d(ta) - (ta - real.ARRIVAL)) < 0.009
    cam.last_pts = 5.0 + 100 * 0.0125
    good = cam.last_pts + d.wait - real.ARRIVAL
    assert abs(d(cam.last_pts + 0.108) - good) < 1e-9  # 87 ms late, dated right
    assert d.late > 0.08
    cam.last_pts = 1e6  # another clock: fall back to arrival
    assert d(7.0) == 7.0 - real.ARRIVAL
    cam.last_pts = None
    assert d(7.0) == 7.0 - real.ARRIVAL


def test_too_dim_to_bounce_eases_to_level_before_the_toss():
    """2026-12-20 22:34 and 22:36: a dark room at exposure 400, 3 and 7 hits. The ball resting on the paddle jittered
    0.8-2.2 px frame to frame in a camera (every good run 0.1-0.7): the toss is not started, the arm eases to level."""
    rng = np.random.default_rng(0)

    def rest(sd):
        return [(0.0125 * i, 640 + rng.normal(0, sd), 360 + rng.normal(0, sd)) for i in range(80)]
    t = 80 * 0.0125
    calm = real.rest_jitter((rest(0.12), rest(0.12)), t)
    assert all(j < 0.3 for j in calm)
    assert real.rest_jitter(([(0.0, 1, 1)], rest(0.1)), t)[0] is None  # too few sightings: no verdict

    class Bot:
        phase, over = "center", None

        def finish(self, why):
            self.phase, self.over = "soft", why

    for sd, stops in ((0.12, False), (1.0, True)):
        run = object.__new__(real.Runner)
        run.bot, run.rest, run.rest_jitter, run.light_check = Bot(), (rest(0.12), rest(sd)), None, True
        run.check_light(t)
        assert (run.bot.phase == "soft") == stops
        assert run.rest_jitter[0] < real.JITTER_PX and (run.rest_jitter[1] > real.JITTER_PX) == stops
        if stops:
            assert "Camera B" in run.bot.over and "light" in run.bot.over


@pytest.mark.parametrize("per, want", [((0.20, 0.18), 400), ((0.11, 0.10), 600), ((0.09, 0.08), 700), ((0.05, 0.03), 700)])
def test_exposure_follows_the_light_and_both_cameras_share_it(per, want):
    """2026-12-21: ceiling lights only, the ball shook 0.86 px at the fixed 400. Daylight keeps 400; dim climbs, to 700 at most."""
    class Cam:
        e = real.STEPS[0]
        def __init__(self, g): self.g = g
        def latest(self): return 0.0, np.full((8, 8, 3), self.e * self.g, np.float32)
    cams = [Cam(g) for g in per]
    got = real.pick_exposure(cams, lambda k, e: setattr(cams[k], "e", e), wait_s=0)
    assert got["exposure"] == want and [c.e for c in cams] == [want, want]


def test_still_paints_out_the_chair_and_keeps_the_ball_in_front_of_it():
    """2026-12-21: by night the chair is as orange as the ball. What did not move goes grey; the ball stays, whole."""
    rng = np.random.default_rng(1)
    room = np.full((real.H, real.W, 3), 40, np.uint8)
    cv2.rectangle(room, (400, 200), (700, 500), (60, 110, 190), -1)  # the chair
    noisy = lambda im: np.clip(im + rng.normal(0, 3, im.shape), 0, 255).astype(np.uint8)
    st = real.Still([noisy(room) for _ in range(10)])
    now = room.copy()
    cv2.circle(now, (550, 350), 14, (90, 150, 235), -1)
    out = st(noisy(now), (380, 180, 720, 520)).astype(int)
    spread = lambda p: int(p.max() - p.min())
    assert spread(out[220, 420]) == 0 and spread(out[480, 680]) == 0  # chair: plain grey
    assert abs(out[350, 550] - [90, 150, 235]).max() < 15 and abs(out[350, 540] - [90, 150, 235]).max() < 15
    assert (np.ptp(out[200:500, 400:700], axis=2) > 20).sum() < 1.8 * np.pi * 14 ** 2


def test_eye_order_centre_and_reach(monkeypatch):
    """Dim runs: sure network, then shape (its centre by colour), then the unsure network, then the plain picture; no jumps."""
    from fr3.cams import ball_agree
    monkeypatch.setattr(ball_agree, "centre_by_colour", lambda img, z: (z[0] - 1.5, z[1], 13.0))
    got = {}
    e = real.Eye(real.Lens.__new__(real.Lens), finder=object())
    e.region, e.region_F = (None, (0, 0, 9, 9)), np.eye(4)
    e.still = type("S", (), {"__call__": lambda self, img, box: "painted", "ball": lambda self, img, mask: got.get("shape"), "refresh": lambda self, *a: None})()
    e._find = lambda img, F, pred, unsure=True: got.get((img, unsure))
    find = lambda: e.find("raw", np.eye(4))
    got["raw", True] = (100.0, 100.0, 13.0)
    assert find() == (100.0, 100.0, 13.0)
    got["painted", True] = (101.0, 100.0, 13.0)
    assert find() == (101.0, 100.0, 13.0)
    got["shape"] = (105.0, 100.0, 15.0)
    assert find() == (103.5, 100.0, 13.0)
    got["painted", False] = (900.0, 100.0, 13.0)  # sure, but no ball gets there in one picture: the shape, close by
    assert find() == (103.5, 100.0, 13.0)
    got["painted", False] = (135.0, 100.0, 13.0)  # 32 px off, others close by: one of those (18:43 run)
    assert find() == (103.5, 100.0, 13.0)
    got["shape"], got["painted", True], got["raw", True] = (136.5, 100.0, 15.0), None, None  # a fast ball: they agree
    assert find() == (135.0, 100.0, 13.0)
    e.last, e.miss = (100.0, 100.0, 13.0), 0  # where the filter expects it: that is enough, the others are not asked
    got["shape"] = (101.0, 100.0, 15.0)
    assert e.find("raw", np.eye(4), pred=(133.0, 100.0)) == (135.0, 100.0, 13.0)
    e.last, got["shape"] = (103.5, 100.0, 13.0), None
    got["painted", False] = (900.0, 100.0, 13.0)
    for k in ("shape", ("painted", True), ("raw", True)):
        del got[k]
    seen = [find() for _ in range(5)]  # it stays there: after 4 misses it is believed
    assert seen[:4] == [None] * 4 and seen[4] == (900.0, 100.0, 13.0) == e.last


def test_colour_tries_again_from_the_rough_centre(monkeypatch):
    """A guess at the ball's edge: colour gives up, brightness lands ~5 px off, colour from there is right. Dim runs only."""
    from fr3.cams import ball_agree
    monkeypatch.setattr(ball_agree, "centre_by_colour", lambda img, z: (870.0, 568.0, 13.0) if z[1] < 575 else None)
    monkeypatch.setattr(ball_agree, "refine", lambda img, z: (865.0, 568.0, 12.0))

    class Net:
        window = lambda self, *a, **k: None
        search = lambda self, *a: (861.0, 582.0, 10.0)
    e = real.Eye(real.Lens.__new__(real.Lens), finder=Net())
    e.brighten, e._look, e.region = (lambda im: im), (lambda F: None), (None, None)
    assert e._find("img", None) == (865.0, 568.0, 12.0)  # by day: as it always was
    e.still = object()
    assert e._find("img", None) == (870.0, 568.0, 13.0)


def test_still_finds_the_peach_ball_the_network_does_not_know():
    rng = np.random.default_rng(2)
    room = np.full((real.H, real.W, 3), 40, np.uint8)
    cv2.rectangle(room, (400, 200), (700, 500), (75, 95, 125), -1)  # the chair
    noisy = lambda im: np.clip(im + rng.normal(0, 3, im.shape), 0, 255).astype(np.uint8)
    st, mask = real.Still([noisy(room) for _ in range(10)]), np.ones((real.H, real.W), bool)
    now = room.copy()
    cv2.ellipse(now, (600, 420), (40, 70), 0, 0, 360, (60, 40, 120), -1)  # the red paddle moved too
    img = noisy(now)
    st(img, (380, 180, 720, 520))
    assert st.ball(img, mask) is None
    cv2.circle(now, (450, 300), 14, (90, 130, 200), -1)
    img = noisy(now)
    st(img, (380, 180, 720, 520))
    u, v, r = st.ball(img, mask)
    assert np.hypot(u - 450, v - 300) < 2 and 11 < r < 17
    assert st.ball(img, np.zeros_like(mask)) is None  # not over the paddle: not the ball


def test_still_forgets_an_arm_that_was_in_the_first_pictures_but_not_the_ball():
    """2026-12-21 18:49: a sleeve in the first pictures stayed as a smear, and the ball merged with it."""
    room = np.full((real.H, real.W, 3), 60, np.uint8)
    first = room.copy()
    cv2.rectangle(first, (400, 250), (500, 350), (140, 120, 110), -1)  # the arm
    st, box, mask = real.Still([first] * 5), (380, 180, 720, 520), np.ones((real.H, real.W), bool)
    now = room.copy()
    cv2.circle(now, (600, 400), 14, (90, 130, 200), -1)  # the ball, lying still
    st(now, box)
    assert st.moved[300 - 140, 450 - 340]
    for i in range(60):
        st.refresh(now, [(600.0, 400.0, 14.0), None], now=1.0 + 0.11 * i)
        st(now, box)
    assert not st.moved[300 - 140, 450 - 340]  # forgotten
    assert np.hypot(*(np.array(st.ball(now, mask)[:2]) - (600, 400))) < 2  # still seen
