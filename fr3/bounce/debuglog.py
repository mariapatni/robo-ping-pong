"""The bounce policy's debug recorder: what was seen, believed, decided, sent, and what then happened.

Built with the policy, not after it (fr3/RULES.md, "Every policy ships with its debugger"). The same recorder runs in
the sim (where it also writes the TRUTH beside every belief) and on the real arm (where there is no truth, only what
the camera saw afterwards).

    rec = Recorder(run_dir)            # out/fr3/bounce/<sim|real>/<run>/
    rec.attach(bouncer)                # wraps frame(), tick() and decide(): nothing else changes
    ...                                # run as usual
    rec.close({"why": "dropped"})

Files, one JSON object per line:
  frames.jsonl  every camera frame: index, when taken, which camera, ball pixel + size (or null), the filter's mode and
                its ball afterwards (base frame, mm), the ball relative to the paddle centre (mm, base axes)
  ticks.jsonl   every 10 ms: phase, joints measured, joint targets sent, paddle pose wanted vs paddle pose measured, the
                plan (hit time, place, lean, push), thinking time
  hits.jsonl    every hit: predicted landing (place, time, speed, spread), the paddle commanded (place, lean, push),
                and later what happened (landing seen, height reached, miss in mm); in the sim, the true landing too
  decisions.jsonl  every network call: its 27 inputs, its 5 numbers, what they meant
  contacts.jsonl  every hit, real runs: when, where, and the velocity the filter expected of the ball after it (arcs.py)
  summary.json  how long, why it stopped, hits, misses, timing; dropped lines (the writer never makes the arm wait)

    .venv/bin/python -m fr3.bounce.debuglog out/fr3/bounce/sim/<run>            the report, and report.png
    .venv/bin/python -m fr3.bounce.debuglog --sim fr3-bounce-1 --seed 3000000   play one sim try, recorded
"""

from __future__ import annotations

import argparse
import json
import queue
import threading
import time
from array import array
from pathlib import Path

import numpy as np

from fr3.dash import paths

ROOT = paths.ROOT / "out" / "fr3" / "bounce"


def _f(x, k=1000.0, nd=1):
    """Numbers to plain lists, in mm by default."""
    if x is None:
        return None
    return [round(float(v) * k, nd) for v in np.ravel(x)]


class Recorder:
    """Writes on a background thread. When it falls behind, lines are dropped and counted, never waited for."""

    def __init__(self, run_dir: Path, max_queue: int = 20000):
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.q = queue.Queue(max_queue)
        self.dropped = 0
        self.files = {k: open(self.dir / f"{k}.jsonl", "w") for k in ("frames", "ticks", "hits", "decisions", "contacts")}
        self.n = {k: 0 for k in self.files}
        self.t0 = time.time()
        self.think = array("d")  # 8 bytes each: a run may last hours
        self._w = threading.Thread(target=self._write, daemon=True)
        self._w.start()
        self.bot = None
        self.truth = None  # set by a sim run: callable -> dict of true values
        self._hits_done = 0
        self._frame_i = 0

    def put(self, kind, row):
        try:
            self.q.put_nowait((kind, row))
        except queue.Full:
            self.dropped += 1

    def _write(self):
        while True:
            item = self.q.get()
            if item is None:
                break
            kind, row = item
            self.files[kind].write(json.dumps(row, separators=(",", ":")) + "\n")
            self.n[kind] += 1

    # -- hooks --
    def attach(self, bot):
        """Wrap the controller's entry points. Its behaviour is unchanged."""
        self.bot = bot
        frame0, tick0, decide0 = bot.frame, bot.tick, bot.decide

        def frame(t, cam, z):
            frame0(t, cam, z)
            self._frame(t, cam, z)

        def tick(t, q):
            t1 = time.perf_counter()
            out = tick0(t, q)
            dt = time.perf_counter() - t1
            self.think.append(dt)
            self._tick(t, q, out, dt)
            return out

        def decide(a):
            obs = bot.obs(bot.t)
            decide0(a)
            self.put("decisions", {"t": round(bot.t, 4), "phase": bot.phase, "bounce": bot.n_bounce, "obs": [round(float(v), 4) for v in obs],
                                   "act": [round(float(v), 4) for v in np.ravel(a)], "meant": {k: (round(float(v), 4) if np.ndim(v) == 0 else [round(float(x), 4) for x in v])
                                                                                            for k, v in bot.res.items()}})

        bot.frame, bot.tick, bot.decide = frame, tick, decide
        return self

    def _frame(self, t, cam, z):
        b = self.bot
        e = b.est
        self._frame_i += 1
        T = e.face_at(t)
        # a ball not seen for half a second is not carried on: each look cost more than the last (24 ms, 2026-12-16 11:17)
        x = e.x[:3] if e.mode == "rest" or t - e.last_seen > 0.5 else e.now(t)[:3]
        row = {"i": self._frame_i, "t": round(t, 4), "cam": cam, "seen": None if z is None else [round(float(v), 2) for v in z],
               "mode": e.mode, "ball_mm": _f(x), "ball_on_paddle_mm": _f(x - T[:3, 3]), "gated": e.gated}
        if self.truth:
            tr = self.truth()
            row["true_ball_mm"] = _f(tr["ball"])
            row["est_err_mm"] = _f(np.asarray(x) - tr["ball"])
        self.put("frames", row)

    def _tick(self, t, q, out, dt):
        b = self.bot
        T = b.geo.face_T(q)
        p = b.plan
        row = {"t": round(t, 4), "phase": b.phase, "q_deg": _f(q, 180 / np.pi, 3), "cmd_deg": _f(out, 180 / np.pi, 3),
               "paddle_want_mm": _f(b.ref.c), "paddle_mm": _f(T[:3, 3]), "lean_want_deg": _f(b.ref.w, 180 / np.pi, 2),
               "plan": None if p is None else {"t": round(p.t, 4), "c_mm": _f(p.c), "n": [round(float(v), 4) for v in p.n], "push": round(p.s, 3), "kind": p.kind},
               "think_ms": round(dt * 1e3, 3), "hits": b.n_bounce}
        if self.truth:
            row["true_ball_mm"] = _f(self.truth()["ball"])
        self.put("ticks", row)
        # hits: write each one once its "what happened" is known (or at the end)
        while self._hits_done < len(b.log) and ("seen_t" in b.log[self._hits_done] or self._hits_done < len(b.log) - 1):
            self._hit(b.log[self._hits_done])
            self._hits_done += 1

    def _hit(self, L):
        row = {k: v for k, v in L.items()}
        if self.truth:
            tr = self.truth()
            ev = [e for e in tr["events"] if e[1] in ("bounce", "leave") and abs(e[0] - L["pred_t"]) < 0.15]
            if ev:
                e = min(ev, key=lambda e: abs(e[0] - L["pred_t"]))
                row["true_t"] = round(e[0], 4)
                row["true_p"] = [round(float(v), 4) for v in e[2]]
                row["true_err_mm"] = _f(np.asarray(e[2][:2]) - np.asarray(L["pred_p"][:2]))
                row["true_v_out"] = [round(float(v), 3) for v in e[4]]
        self.put("hits", row)

    def close(self, extra: dict | None = None):
        b = self.bot
        if b is not None:
            while self._hits_done < len(b.log):
                self._hit(b.log[self._hits_done])
                self._hits_done += 1
        self.q.put(None)
        self._w.join(timeout=10)
        for f in self.files.values():
            f.close()
        th = np.array(self.think) * 1e3 if self.think else np.zeros(1)
        s = {"made": time.strftime("%Y-%m-%d %H:%M:%S"), "wall_s": round(time.time() - self.t0, 2), "lines": self.n, "dropped": self.dropped,
             "think_ms": {"median": round(float(np.median(th)), 3), "p99": round(float(np.percentile(th, 99)), 3), "max": round(float(th.max()), 3)},
             "hits": b.n_bounce if b else 0, **(extra or {})}
        (self.dir / "summary.json").write_text(json.dumps(s, indent=1))
        return s


def load(run_dir: Path, kind: str) -> list:
    f = Path(run_dir) / f"{kind}.jsonl"
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []


def report(run_dir: Path) -> str:
    run_dir = Path(run_dir)
    fr, ti, hi = load(run_dir, "frames"), load(run_dir, "ticks"), load(run_dir, "hits")
    s = json.loads((run_dir / "summary.json").read_text()) if (run_dir / "summary.json").exists() else {}
    out = [f"run {run_dir.name}: {s.get('why', '?')} after {ti[-1]['t'] if ti else 0:.1f} s, {s.get('hits', 0)} hits"]
    if fr:
        seen = np.mean([f["seen"] is not None for f in fr])
        out.append(f"frames: {len(fr)}, ball found in {100 * seen:.0f}%")
        err = np.array([f["est_err_mm"] for f in fr if f.get("est_err_mm") and f["mode"] == "fly"])
        if err.size:
            out.append(f"filter vs truth in flight (sim): RMS x {np.sqrt((err[:, 0] ** 2).mean()):.1f}, y {np.sqrt((err[:, 1] ** 2).mean()):.1f}, "
                       f"z {np.sqrt((err[:, 2] ** 2).mean()):.1f} mm")
    if ti:
        th = np.array([t["think_ms"] for t in ti])
        out.append(f"ticks: {len(ti)}, thinking median {np.median(th):.2f} ms, slowest {th.max():.2f} ms (budget 10 ms)")
        dz = np.array([np.array(t["paddle_mm"]) - np.array(t["paddle_want_mm"]) for t in ti])
        out.append(f"paddle measured minus wanted (wanted is planned for {1e3 * 0.0255:.0f} ms ahead, so it leads): RMS {np.sqrt((dz ** 2).mean(0)).round(1).tolist()} mm")
    if hi:
        out.append("")
        out.append(" #  kind    when s   predicted landing (mm)   seen landing (mm)   miss mm  height aimed/got cm  push m/s" + ("   true miss mm" if any("true_err_mm" in h for h in hi) else ""))
        for k, h in enumerate(hi):
            miss = np.hypot(*h["err_mm"]) if h.get("err_mm") else float("nan")
            seen = h.get("seen_p")
            aim = 100 * (h.get("res_h") or 0)
            row = (f"{k:2d}  {h['kind']:6s} {h['pred_t']:7.2f}   {_xy(h['pred_p'])}   {_xy(seen) if seen else '        -        '}   {miss:6.1f}   "
                   f"{100 * h.get('seen_apex', float('nan')):5.1f}             {h['push']:.2f}")
            if h.get("true_err_mm"):
                row += f"   {np.hypot(*h['true_err_mm']):6.1f}"
            out.append(row)
        m = [np.hypot(*h["err_mm"]) for h in hi if h.get("err_mm")]
        if m:
            out.append(f"landing miss (predicted vs seen afterwards): median {np.median(m):.1f} mm, worst {max(m):.1f} mm")
        tm = [np.hypot(*h["true_err_mm"]) for h in hi if h.get("true_err_mm")]
        if tm:
            out.append(f"landing miss vs TRUTH (sim only): median {np.median(tm):.1f} mm, worst {max(tm):.1f} mm")
    out.append(f"writer: {s.get('dropped', 0)} lines dropped")
    return "\n".join(out)


def _xy(p):
    return f"{1e3 * p[0]:7.1f} {1e3 * p[1]:7.1f}      "


def picture(run_dir: Path) -> Path:
    """report.png: ball height (true, believed), paddle height (wanted, measured), each predicted vs seen landing."""
    from fr3.bench.plot import COLORS, Chart
    run_dir = Path(run_dir)
    ti, hi = load(run_dir, "ticks"), load(run_dir, "hits")
    if not ti:
        raise SystemExit("no ticks")
    t = [r["t"] for r in ti]
    z0 = ti[0]["paddle_mm"][2]
    pz = [r["paddle_mm"][2] - z0 for r in ti]
    bz = [r["true_ball_mm"][2] - z0 - 20 if r.get("true_ball_mm") else None for r in ti]
    top = max([b for b in bz if b is not None] + pz + [100])
    c = Chart("Ball and paddle height through the run", "mm above the bounce home; dots: hits", "time (s)", "height (mm)",
              x=(t[0], t[-1]), y=(min(pz) - 20, top + 20))
    if any(b is not None for b in bz):
        c.plot([x for x, b in zip(t, bz) if b is not None], [b for b in bz if b is not None], COLORS[1], "ball (true, sim)")
    c.plot(t, pz, COLORS[0], "paddle (measured)")
    for h in hi:
        c.dot(h["pred_t"], h["paddle_c"][2] * 1e3 - z0, COLORS[2])
    f = run_dir / "report.png"
    c.save(f)
    return f


def record_sim(pid: str, seed: int, run_dir: Path | None = None, seconds: float = 30.0, world=None) -> Path:
    """Play one sim try with the recorder attached, truth included."""
    from dataclasses import replace
    from .evaluate import brain_for
    from .sim import Sim
    from .train import world_of
    brain, Bouncer = brain_for(pid)
    card = paths.read_json(paths.POLICIES / pid / "card.json") if pid != "planner" else {}
    w = replace(world or world_of(card or {}), seconds=seconds)
    run_dir = run_dir or ROOT / "sim" / f"{pid}-{seed}"
    sim = Sim(w, bouncer=Bouncer).reset(seed=seed)
    rec = Recorder(run_dir)
    rec.truth = lambda: {"ball": sim.ball.p.copy(), "events": sim.ball.events}
    rec.attach(sim.bot)
    while sim.run_until_decision():
        sim.bot.decide(brain(sim.bot.obs(sim.t)))
    rec.close({"why": sim.cause, "policy": pid, "seed": seed, "kind": "sim"})
    return run_dir


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", nargs="?")
    ap.add_argument("--sim", help="record one sim try of this policy (or 'planner')")
    ap.add_argument("--seed", type=int, default=3_000_000)
    ap.add_argument("--seconds", type=float, default=30.0)
    a = ap.parse_args(argv)
    run = Path(a.run) if a.run else None
    if a.sim:
        run = record_sim(a.sim, a.seed, run, a.seconds)
    if run is None:
        ap.error("give a run folder or --sim")
    print(report(run))
    print(picture(run))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
