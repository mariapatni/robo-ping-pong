"""Overnight: calibrate the camera again and again with different waypoints, and track how close to reality it gets.

    .venv/bin/python -m fr3.cams.overnight --until 07:30 --go --confirm "at the e-stop"     # the real arm
    .venv/bin/python -m fr3.cams.overnight --sim --sessions 3                                # dry run of the loop in sim

The user said (2026-12-05): they are at the e-stop all night; run everything over and over. Each session is one
`fr3.cams.calibrate` run in its own process (a crash cannot take the loop with it), with a waypoint strategy drawn
from STRATEGIES (seed, number of poses, how far the base turns, smallest tag, steepest view, how much distance from
the camera is spread). Every picture keeps raw and refined corners, so the evaluator can compare the two.

After every session `fr3.cams.calib_eval` pools all of tonight's sessions and writes the reality metrics; the running
table is out/fr3/cams/overnight/<night>/progress.jsonl and status.json (also shown on the dashboard picture's banner
while a session runs).

Stops: the time is up; the arm reports a fault, e-stop, collision or is disabled; or three sessions in a row fail.
A session that fails for a soft reason (stale feedback, did not arrive) is followed by a 30 s pause and a fresh
state check. The Mac is kept awake (caffeinate) for as long as this runs.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PY = str(ROOT / ".venv" / "bin" / "python")
STRATEGIES = {  # each session draws one value of each
    "poses": [14, 18, 24],
    "j1_span": [30.0, 45.0, 60.0],
    "min_side": [30.0, 38.0, 45.0],
    "tilt": [40.0, 50.0, 60.0],
    "dist_weight": [0.0, 8.0, 16.0],
}


def arm_ok(host="192.168.57.2"):
    from fr3.comms.jog_in import read
    s = read(host, {"xmlrpc": 20003, "cnde": 20005, "udp": 20007, "tcp": 8080})
    bad = s["main_code"] or s["emergency_stop"] or s["collision_state"] or not s["rbt_enable_state"]
    return (not bad), s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--until", default="07:30", help="local time to stop starting new sessions (HH:MM)")
    ap.add_argument("--sessions", type=int, default=1000, help="at most this many")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--confirm", default="")
    ap.add_argument("--first", type=int, default=0, help="strategy index to start from")
    a = ap.parse_args(argv)
    if not a.sim and not a.go:
        raise SystemExit("real runs need --go --confirm \"at the e-stop\" (or --sim)")
    now = dt.datetime.now()
    hh, mm = map(int, a.until.split(":"))
    stop_at = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if stop_at <= now:
        stop_at += dt.timedelta(days=1)
    night = now.strftime("%Y%m%d-%H%M") + ("-sim" if a.sim else "")
    base = ROOT / "out" / "fr3" / "cams" / "overnight" / night
    base.mkdir(parents=True, exist_ok=True)
    since = now.strftime("%Y%m%d-%H%M%S")
    if not a.sim:  # keep the Mac awake while this process lives
        subprocess.Popen(["caffeinate", "-dimsu", "-w", str(os.getpid())])

    def status(**kw):
        (base / "status.json").write_text(json.dumps({"updated": time.strftime("%H:%M:%S"), "stop_at": stop_at.strftime("%H:%M"), **kw}))

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(base / "log.txt", "a") as fh:
            fh.write(line + "\n")

    log(f"overnight {night}: until {stop_at:%H:%M}, sessions in out/fr3/cams/calib/ from {since}")
    fails, k = 0, a.first
    while k - a.first < a.sessions and dt.datetime.now() < stop_at:
        if not a.sim:
            ok, s = arm_ok()
            if not ok:
                log(f"STOP: arm not ready (fault {s['main_code']}-{s['sub_code']}, e-stop {s['emergency_stop']}, "
                    f"collision {s['collision_state']}, enabled {s['rbt_enable_state']})")
                status(state="stopped", why="arm not ready")
                break
        r = np.random.default_rng(1000 + k)
        strat = {key: r.choice(vals).item() for key, vals in STRATEGIES.items()}
        strat["seed"] = k
        cmd = [PY, "-m", "fr3.cams.calibrate", "--tag", f"n{k:03d}", "--seed", str(k),
               "--poses", str(strat["poses"]), "--j1-span", str(strat["j1_span"]), "--min-side", str(strat["min_side"]),
               "--tilt", str(strat["tilt"]), "--dist-weight", str(strat["dist_weight"])]
        cmd += ["--sim", "--live", "sim-calib"] if a.sim else ["--go", "--confirm", a.confirm, "--quiet"]
        log(f"session {k}: {strat}")
        status(state="running", session=k, strategy=strat, fails=fails)
        t0 = time.monotonic()
        with open(base / f"session-{k:03d}.log", "w") as fh:
            rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT,
                                env={**os.environ, "PYTHONPATH": str(ROOT)}).returncode
        tail = (base / f"session-{k:03d}.log").read_text().splitlines()[-3:]
        took = (time.monotonic() - t0) / 60
        finished = any(x.startswith(("PASS", "FAIL")) or "PASS:" in x or "FAIL:" in x for x in
                       (base / f"session-{k:03d}.log").read_text().splitlines())
        log(f"session {k}: exit {rc} after {took:.1f} min; {' | '.join(t.strip() for t in tail)}")
        fails = 0 if finished else fails + 1
        if fails >= 3:
            log("STOP: three sessions in a row did not finish")
            status(state="stopped", why="three failures in a row")
            break
        ev = subprocess.run([PY, "-m", "fr3.cams.calib_eval", "--since", since] + (["--sim"] if a.sim else []) +
                            ["--out", str(base / f"eval-{k:03d}.json")], capture_output=True, text=True, cwd=ROOT,
                            env={**os.environ, "PYTHONPATH": str(ROOT)})
        for line in ev.stdout.splitlines():
            if line.startswith(("raw", "refined")):
                log("  eval " + line)
        try:
            rep = json.loads((base / f"eval-{k:03d}.json").read_text())
            with open(base / "progress.jsonl", "a") as fh:
                fh.write(json.dumps({"session": k, "strategy": strat, "finished": finished, "minutes": round(took, 1),
                                     "raw": {x: rep["raw"].get(x) for x in ("views", "held_px", "held_mm", "paddle_side_mm", "paddle_depth_mm", "scale", "tag_gap_mm", "camera_spread_mm", "jitter_px")},
                                     "refined": {x: rep["refined"].get(x) for x in ("views", "held_px", "held_mm", "paddle_side_mm", "paddle_depth_mm", "scale", "tag_gap_mm", "camera_spread_mm", "jitter_px")}},
                                    default=float) + "\n")
        except (OSError, ValueError, KeyError) as e:
            log(f"  eval not written: {e}; {ev.stderr.strip().splitlines()[-1:] if ev.stderr else ''}")
        if not finished:
            time.sleep(5 if a.sim else 30)
        k += 1
    else:
        status(state="done", sessions=k - a.first)
        log("done: time is up or sessions done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
