"""Train one bounce policy with PPO: one step per bounce.

    .venv/bin/python -m fr3.bounce.train fr3-bounce-1 --steps 700000

The card must already be published with status "training" (rule 1). The Live page shows the newest network playing.
The best check on 48 unseen worlds is kept (score: mean hits per 30 s try).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import shutil
import threading
import time
from dataclasses import replace

import numpy as np

from fr3.dash import paths
from fr3.dash.training import Training
from fr3.sim import spec as S

from . import core
from .env import GAMMA, BounceEnv
from .evaluate import PROCS, one, summary
from .sim import BOUNCE_HOME_DEG, World, geometry

N_ENVS = 14  # twice the cores: bounces take uneven time, and the workers step in lockstep
VALID_SEED = 900_000
OUT = paths.ROOT / "out" / "fr3" / "bounce"


def world_of(card: dict) -> World:
    w = card.get("world", "measured")
    return {"measured": World(), "stereo": World(stereo=True), "wide": World(scale=1.6), "real": REAL, "staged": STAGED[-1][1],
            "staged-mild": STAGED_MILD[-1][1], "balance-ramp": RAMP[-1][1], "b7-ladder": S5_DRIFT, "b7-worse": S6_WORSE}[w]


def stages_of(card: dict) -> list:
    """(fraction of training, world) from easy to hard; one stage for a world that is not staged."""
    return {"staged": STAGED, "staged-mild": STAGED_MILD, "balance-ramp": RAMP, "b7-ladder": B7_STAGES, "b7-worse": [(0.0, S6_WORSE)]}.get(card.get("world"), [(0.0, world_of(card))])


def checks_of(card: dict) -> list:
    """The worlds a check plays. Bounce 3 was checked in its hardest world only, where every network scores ~5 hits:
    the pick was noise. From Bounce 4 a staged card is checked in every stage's world, a third of the tries each."""
    st = stages_of(card)
    return [w for _, w in st] if len(st) > 1 else [world_of(card)]


def deploy_source(card: dict) -> str:
    """The controller frozen with a policy: core.py, and for a balancer-centred card (Bounce 5 on) the Hybrid after it."""
    src = open(core.__file__).read()
    if card.get("centre") == "balance3":
        from . import hybrid
        src += hybrid.tail()
    return src


def home_of(card: dict):
    return tuple(card.get("deploy", {}).get("home_deg") or BOUNCE_HOME_DEG)


# The real rig as measured on 2026-12-06: both cameras where the newest two-camera calibration puts them, and the arm
# as the bounce runner streams it (60 ms delay + 40 ms lag fitted on the first live run; the old range was 10-30 ms)
REAL = World(stereo=True, real_cams=True, arm_delay=(0.045, 0.075), arm_tau=(0.030, 0.055))

# Bounce 3 on (2026-12-07): build up. A: the real rig. B: the paddle and the table a few degrees off what we think, the ball
# put down further out, so moving under it pays. C: and the ball tracking goes wrong in every way we have seen or fear.
TILTED = replace(REAL, level_deg=2.5, face_deg=2.0, start_r=0.05)
TROUBLE = replace(TILTED, gap_rate=0.5, both_gap_rate=0.15, false_rate=0.02, stamp_ms=8.0, stamp_jit_ms=2.0, lat_jit=0.03,
                  blind_p=0.05, px=(0.6, 2.0), miss=(0.02, 0.10))
STAGED = [(0.0, REAL), (0.25, TILTED), (0.6, TROUBLE)]

# Bounce 4 on (2026-12-09): TROUBLE put every controller at ~5 hits, so its 40% of training taught nothing. This dose
# costs the planner about a third of its hits (with late frames used, core.OOS), which leaves something to learn.
TROUBLE_MILD = replace(TILTED, gap_rate=0.2, both_gap_rate=0.05, false_rate=0.01, stamp_ms=4.0, stamp_jit_ms=1.0,
                       lat_jit=0.01, px=(0.6, 1.5), miss=(0.02, 0.06))
STAGED_MILD = [(0.0, REAL), (0.4, TILTED), (0.7, TROUBLE_MILD)]

# Bounce 5 on (2026-12-09): the balancer centres at the balance home; worlds climb a ladder, and a stage is left only when
# the network does at least as well there as the planner alone (ADR-like: performance opens the next, not the clock).
# R5: the rig as measured today. Pictures 2 ms after the shot are stamped, reach Python 21 ms later (median; 5% over
# 40 ms, 1% over 120 ms); 55-90 fps (55 while something else eats the CPU).
_H = (0.0, -110.0, -115.0, 45.0, 90.0, 90.0)
ROOM5 = (20.0, (22.0, 35.0), 35.0, 35.0, 30.0, 25.0)  # the runner's box about the balance home (j2 folds back only 22:
# the collision sim's links touch past 25); in sim it costs no hits, the old bounce-home box a third
R5 = replace(REAL, home_deg=_H, room_deg=ROOM5, cam_lat=(0.020, 0.030), late_p=0.04, late_s=(0.040, 0.130), fps=(55.0, 90.0))
# R5-OFF: the paddle a little off level and the mount a little off the model (what the balancer was trained to bear),
# the ball put down further out, and a sideways shove at every bounce so it must be chased back to the middle
R5_OFF = replace(R5, level_deg=1.5, face_deg=1.0, start_r=0.05, kick_v=0.05)
# R5-HARD: tracking trouble at the mild dose, harder shoves, a wider rubber and noisier pixels
R5_HARD = replace(R5_OFF, gap_rate=0.2, both_gap_rate=0.05, false_rate=0.01, stamp_ms=4.0, stamp_jit_ms=1.0, lat_jit=0.01,
                  px=(0.6, 2.0), miss=(0.02, 0.08), kick_v=0.10, e=(0.72, 0.92))
RAMP = [(0.0, R5), (0.35, R5_OFF), (0.65, R5_HARD)]  # the fractions are the latest a stage may start
RAMP_MIN = 0.12  # and the least of training any stage gets

# Bounce 7 (user 2026-12-13): four stages, each opened only when the last one works. Every stage has the base locked,
# the clamper (120 deg/s, 1500 deg/s2, 10 in from the table, 20 mm from itself, soft walls at the room box) and the
# Bounce 7 reward.
#   S1 FIXED  the ball put down in the middle, still; clean cameras, a quick arm: learn to bounce at all
#   S2 MOVE   put down anywhere within 5 cm (8 cm until run 2: the blade's radius is 7.85 cm, so those rolled off), a shove at every bounce, the paddle a little off level: stay under it,
#             bring it back to the middle. Smoothness and stay-home count half.
#   S3 SEE    the ball's position as uncertain as the real cameras make it (measured below). Smoothness counts fully.
#   S4 REAL   and the arm, the joints and the controller's timing as measured on the real rig.
# Measured for S3, 2026-12-13 from 152 still-ball windows in 12 real runs: each camera's ball centre wobbles 0.68-0.99
# px a frame (median), 1.5-1.65 px at p90, the size 0.2-0.3 px; at ~1.45 m that is ~1.0-1.4 mm across each camera's
# view. The two cameras agree within 2-3 mm on a still ball (results: fr3-ball-two-camera-gap-2/3) and the camera
# heights sit 5-11 mm off the arm's model (fr3-ball-vs-arm-height): the calibration error drawn below covers both.
# Measured for S4: the arm 60-70 ms late with ~60 ms smoothing at speed (speed run, levels 1-4) and 50 + 160 ms at
# 20 deg/s (low tour); the loop ticks every 11.6 ms (median; p99 17 ms, max 147 ms); thinking 0.15 ms (p99 1.8);
# joints read within 0.002 deg when still (the drawn zeroing error is 100x that).
B7 = replace(World(), stereo=True, real_cams=True, home_deg=_H, room_deg=ROOM5, clamp=True,
             e=(0.78, 0.90), arm_delay=(0.015, 0.020), arm_tau=(0.030, 0.040), ctrl_lag=(0.018, 0.035), track_deg=0.0,
             fps=(85.0, 90.0), cam_lat=(0.020, 0.025), px=(0.2, 0.3), rad_px=(0.1, 0.2), miss=(0.0, 0.01),
             cal_mm=0.0, cal_deg=0.0, level_deg=0.0, face_deg=0.0)
S1_FIXED = replace(B7, start_r=0.0, start_v=0.0, smooth_w=0.0)
S2_MOVE = replace(B7, start_r=0.05, start_v=0.05, kick_v=0.05, level_deg=1.5, face_deg=1.0, smooth_w=0.5)
S3_SEE = replace(S2_MOVE, px=(0.6, 1.6), rad_px=(0.2, 0.85), miss=(0.02, 0.06), cal_mm=6.0, cal_deg=0.3, gap_rate=0.2,
                 both_gap_rate=0.05, false_rate=0.01, stamp_ms=4.0, stamp_jit_ms=1.0, smooth_w=1.0, cam_lat=(0.025, 0.035))
# 2026-12-14: arm lag refitted from the commanded vs measured joints of all 10 real bounce runs (Dec 6-12): 45-60 ms + 40-55 ms
# smoothing while centring, 70-85 + 40-45 in tosses and rallies. The 140 ms smoothing drawn before came from the low tour,
# where the client's own 20 deg/s limit looked like lag (3x too pessimistic). Cameras: 23 ms to Python + 5-7.5 ms to find the ball.
S4_REAL = replace(S3_SEE, arm_delay=(0.045, 0.085), arm_tau=(0.040, 0.060), ctrl_lag=None, track_deg=0.02, joint_bias_deg=0.2,
                  fps=(55.0, 90.0), cam_lat=(0.025, 0.035), lat_jit=0.01, late_p=0.04, late_s=(0.040, 0.130),
                  late_tick=0.14, stall_p=0.0005)
# S5 DRIFT (user 2026-12-13): the ball keeps going away from the robot (a push of 2-4 cm/s every bounce, the paddle
# leaning away up to 3 deg) and the table shakes the cameras, more when the arm whips (sizes guessed: film it to measure)
S5_DRIFT = replace(S4_REAL, drift_v=0.04, level_deg=3.0, level_away=True, shake_mm=3.0, shake_floor_mm=0.3)
# S6 WORSE (user 2026-12-13, for after Bounce 7 converges): worse than the rig's expected best case. Frames arrive late
# far more often and later, the ball is lost for whole stretches (one camera or both) and found again, wrong blobs,
# longer controller stalls, a slower arm and slower cameras. Not in the ladder above: a follow-on run starts from
# Bounce 7's network in this world (world "b7-worse").
S6_WORSE = replace(S5_DRIFT, late_p=0.10, late_s=(0.040, 0.200), lat_jit=0.03, gap_rate=0.5, gap_s=(0.05, 0.40),
                   both_gap_rate=0.15, false_rate=0.02, blind_p=0.05, stall_p=0.002, stall_s=(0.030, 0.200),
                   arm_delay=(0.055, 0.110), arm_tau=(0.045, 0.160), cam_lat=(0.020, 0.050))
B7_STAGES = [(0.0, S1_FIXED), (0.25, S2_MOVE), (0.4, S3_SEE), (0.55, S4_REAL), (0.7, S5_DRIFT)]  # the LATEST each opens
B7_NAMES = ["S1 fixed", "S2 move", "S3 see", "S4 real", "S5 drift"]
B7_GATE = 20.0  # mean hits per 30 s in the stage's own world (and no worse than the planner there) opens the next


def layers_of(m) -> list:
    f = lambda l: (l.weight.detach().numpy().astype(float).copy(), l.bias.detach().numpy().astype(float).copy())
    net = m.policy.mlp_extractor.policy_net
    return [f(net[0]), f(net[2]), f(m.policy.action_net)]


def save(path, layers, card):
    g = geometry(home_of(card))
    arrays = {f"{k}{i}": v for i, l in enumerate(layers) for k, v in zip(("W", "b"), l)}
    tmp = path.with_suffix(".part.npz")
    np.savez(tmp, **arrays, dh_a=S.DH_A, dh_d=S.DH_D, dh_alpha=S.DH_ALPHA, face=g.face, home=g.home, mount_deg=-90.0,
             cameras=card["deploy"].get("cameras", 1))
    tmp.replace(path)


def load_into(m, pid):
    """Start from another policy's actor (its value net starts fresh)."""
    import torch
    w = np.load(paths.POLICIES / pid / "weights.npz")
    net = m.policy.mlp_extractor.policy_net
    with torch.no_grad():
        for i, lin in enumerate([net[0], net[2], m.policy.action_net]):
            W = w[f"W{i}"]
            if i == 0 and W.shape[1] < lin.weight.shape[1]:  # a parent with fewer inputs: the new ones start unheard (zero weight)
                W = np.c_[W, np.zeros((W.shape[0], lin.weight.shape[1] - W.shape[1]))]
            lin.weight.copy_(torch.tensor(W))
            lin.bias.copy_(torch.tensor(w[f"b{i}"]))


class Viewer(threading.Thread):
    """Plays the newest network in real time, for the Live page, in the world it is training on now (from 2026-12-13;
    before, always the hardest stage, where a staged policy fails until its last phase and looked broken on the page)."""

    def __init__(self, t, world, label=""):
        super().__init__(daemon=True)
        self.t, self.world, self.net, self.on, self.label = t, world, None, True, label

    def run(self):
        from .film import Painter, status_lines, track_panel
        from .sim import Sim
        painter = Painter()
        seed, world, sim = 5_000_000, None, None
        while self.on:
            if self.net is None:
                time.sleep(0.2)
                continue
            net = self.net
            if self.world is not world:
                world = self.world
                sim = Sim(replace(world, seconds=40.0))
            sim.reset(seed=seed)
            seed += 1
            t0 = time.time()
            while not sim.done and self.on:
                sim.tick()
                if sim.bot.wants_decision:
                    sim.bot.decide(net(sim.bot.obs(sim.t)))
                if time.time() - self.t._last_frame > 0.2:
                    self.t.frame(track_panel(painter.draw(sim.arm.q, sim.ball.p, sim.bot, sim.t, self.t.info["name"] + f" (training{self.label})", status_lines(sim)), sim))
                lag = sim.t - (time.time() - t0)
                if lag > 0:
                    time.sleep(lag)
        painter.close()


def _phase_label(k):
    return f", phase {k + 1}" if len(B7_NAMES) > k else ""


def make(world, seed):
    return lambda: BounceEnv(world, seed=seed)


def main(argv=None) -> int:
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

    p = argparse.ArgumentParser(description="Train one bounce policy.")
    p.add_argument("id")
    p.add_argument("--steps", type=int, default=700_000, help="bounces (decisions) in all")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init", help="start from this policy's network")
    p.add_argument("--stage", type=int, default=1, help="a staged card: start at this stage (1 = the first)")
    a = p.parse_args(argv)
    d = paths.POLICIES / a.id
    card = paths.read_json(d / "card.json")
    world = world_of(card)  # the hardest world (the Live viewer plays it); checks_of says what the checks play
    stages = stages_of(card)
    gated = card.get("world") in ("balance-ramp", "b7-ladder")
    b7 = card.get("world") == "b7-ladder"
    torch.set_num_threads(1)
    first = min(max(a.stage, 1), len(stages)) - 1
    envs = VecMonitor(SubprocVecEnv([make(stages[first][1], 1000 * a.seed + i) for i in range(N_ENVS)], start_method="spawn"),
                      info_keywords=("hits",))
    m = PPO("MlpPolicy", envs, seed=a.seed, n_steps=256, batch_size=512, n_epochs=10, device="cpu",
            learning_rate=lambda f: 5e-5 + 2.5e-4 * f, gamma=GAMMA, gae_lambda=0.95, ent_coef=0.0, clip_range=0.2,
            policy_kwargs={"net_arch": {"pi": [64, 64], "vf": [128, 128]}, "log_std_init": -1.0, "activation_fn": torch.nn.Tanh})
    if a.init:
        load_into(m, a.init)
    pool = mp.get_context("spawn").Pool(PROCS)
    per_update = 256 * N_ENVS
    every = max(1, a.steps // per_update // 24)  # about 24 checks
    OUT.mkdir(parents=True, exist_ok=True)
    log = open(OUT / f"train-{a.id}.jsonl", "a")

    base = {}

    def check(layers, tries=48):
        # each try plays with this network: write it where one() can find it, in a scratch policy folder
        tmp = paths.ROOT / "out" / "fr3" / "bounce" / "check" / a.id
        tmp.mkdir(parents=True, exist_ok=True)
        save(tmp / "weights.npz", layers, card)
        (tmp / "deploy.py").write_text(deploy_source(card))
        worlds = checks_of(card)
        k = tries // len(worlds)
        rows = pool.map(_one_at, [(str(tmp), VALID_SEED + i, replace(w, seconds=30.0)) for w in worlds for i in range(k)])
        s = summary(rows)  # hits_mean: each world counts the same
        if len(worlds) > 1:
            s["by_world"] = [float(np.mean([r["hits"] for r in rows[j * k:(j + 1) * k]])) for j in range(len(worlds))]
        return s

    class Log(BaseCallback):
        best, n, stage = -1.0, 0, first

        def _on_step(self):
            return True

        since = 0  # step the current stage began
        passed = False  # the current stage's check has matched the planner alone there

        def _on_rollout_start(self):
            k = max(i for i, (f, _) in enumerate(stages) if self.num_timesteps >= f * a.steps)
            if gated and self.stage + 1 < len(stages) and self.passed and self.num_timesteps - self.since >= RAMP_MIN * a.steps:
                k = max(k, self.stage + 1)  # earned early
            k = max(k, self.stage)
            if k != self.stage:
                self.since, self.passed = self.num_timesteps, False
                self.stage = k
                envs.env_method("set_world", stages[k][1])
                view.world, view.label = stages[k][1], _phase_label(k)
                print(self.num_timesteps, "stage", k, flush=True)
                log.write(json.dumps({"step": self.num_timesteps, "stage": k, "time": time.time()}) + "\n")
            layers = layers_of(self.model)
            view.net = core.Net(layers)
            loss = self.logger.name_to_value.get("train/loss")
            if loss is None:
                return
            self.n += 1
            score, s = None, None
            if self.n % every == 0:
                s = check(layers)
                score = s["hits_mean"]
                if gated and "by_world" in s and "by_world" in base:
                    self.passed = s["by_world"][self.stage] >= base["by_world"][self.stage]
                    if b7:  # "once that's working": the stage's own world, at least B7_GATE hits, and beating the planner
                        self.passed = self.passed and s["by_world"][self.stage] >= B7_GATE
                        score = 1000.0 * self.stage + s["by_world"][self.stage]  # a later stage's network always wins
                if s.get("causes", {}).get("guard"):  # asked for a pose the keep-out guard refuses: never the best
                    score = -1.0
                print(self.num_timesteps, {k: v for k, v in s.items()}, flush=True)
                if score > self.best:
                    self.best = score
                    save(d / "weights.npz", layers, card)
            ep = [e["r"] for e in self.model.ep_info_buffer] if self.model.ep_info_buffer else []
            hits = [e["hits"] for e in self.model.ep_info_buffer] if self.model.ep_info_buffer else []
            log.write(json.dumps({"step": self.num_timesteps, "loss": loss, "ep_reward": float(np.mean(ep)) if ep else None,
                                  "ep_hits": float(np.mean(hits)) if hits else None, "check": s, "time": time.time()}) + "\n")
            log.flush()
            t.point(self.num_timesteps, loss, score)

    try:
        with Training(a.id, a.steps) as t:
            (d / "deploy.py").write_text(deploy_source(card))  # frozen with this policy
            (d / "curves.csv").unlink(missing_ok=True)
            # the hand-written planner alone, as the starting point on the same check
            nonlocal_base = check([(np.zeros((64, core.N_OBS)), np.zeros(64)), (np.zeros((64, 64)), np.zeros(64)), (np.zeros((core.N_ACT, 64)), np.zeros(core.N_ACT))])
            base.update(nonlocal_base)
            print("planner alone", base, flush=True)
            log.write(json.dumps({"step": 0, "planner": base, "time": time.time()}) + "\n")
            view = Viewer(t, stages[first][1], _phase_label(first))
            view.start()
            cb = Log()
            m.learn(a.steps, callback=cb, log_interval=1)
            view.on = False
            s = check(layers_of(m))  # the last network too: kept if it beats the best check (and never trips the guard)
            # (until 2026-12-13 this compared with Log.best, the class's -1, so the last network always replaced the best)
            last = 1000.0 * cb.stage + s["by_world"][cb.stage] if b7 and "by_world" in s else s["hits_mean"]
            if last > cb.best and not s.get("causes", {}).get("guard"):
                save(d / "weights.npz", layers_of(m), card)
            card = paths.read_json(d / "card.json")
            paths.write_json(d / "card.json", {**card, "training": {**card["training"], "steps": int(m.num_timesteps)}})
    finally:
        pool.terminate()
        envs.close()
    return 0


def _one_at(args):
    """evaluate.one for a network kept in a scratch folder (same frozen-core loading as a published policy)."""
    import importlib.util
    from pathlib import Path
    from .sim import Sim
    folder, seed, world = args
    folder = Path(folder)
    spec = importlib.util.spec_from_file_location("bounce_check", folder / "deploy.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    w = np.load(folder / "weights.npz")
    net = mod.Net([(w[f"W{i}"], w[f"b{i}"]) for i in range(3)])
    for k in range(5):  # a try that dies before its first toss (rolled off while centring) says nothing of the network:
        s = Sim(world, bouncer=mod.Bouncer).reset(seed=seed + k * 7_919_000)  # draw again, as training does
        while s.run_until_decision():
            s.bot.decide(net(s.bot.obs(s.t)))
        if any(L["kind"] == "launch" for L in s.bot.log) or s.cause == "time":
            break
    apex = [L["seen_apex"] for L in s.bot.log if L.get("seen_apex") is not None]
    err = [np.hypot(*L["err_mm"]) for L in s.bot.log if L.get("err_mm") is not None and L["kind"] == "hit"]
    return {"seed": seed, "cause": s.cause, "t": s.t, "hits": s.bot.n_bounce, "launches": sum(L["kind"] == "launch" for L in s.bot.log),
            "big": int(sum(x > 0.15 for x in apex)), "err_mm": float(np.median(err)) if err else None}


if __name__ == "__main__":
    raise SystemExit(main())
