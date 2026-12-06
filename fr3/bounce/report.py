"""Build the morning report: out/fr3/bounce/report/ (index.html, data.json, clips/). Everything in it is sim.

    .venv/bin/python -m fr3.bounce.report
"""

from __future__ import annotations

import json
import shutil
import time

from fr3.dash import paths

from .debuglog import record_sim, report as log_report
from .evaluate import OUT
from .publish import card as card_of
from .sim import World

REP = OUT / "report"

NOISES = [  # what, range each try, what the controller believes, why
    ("Bounciness (restitution)", "0.78-0.90, and 0-0.02 less per m/s", "0.84, then learnt from each bounce", "not yet measured on our rubber (fr3-bounce is open)"),
    ("Rubber grip", "0.25-0.6", "0.4", "a guess around table-tennis rubber"),
    ("Bumpy face", "0.3-1.2 deg wobble of the normal at each bounce", "a flat face", "the ball and rubber are not perfect; makes each bounce a little unlike the plan"),
    ("Air drag", "0.11-0.16 per m", "0.13 per m", "40 mm, 2.7 g ball: 0.5 rho Cd A / m"),
    ("Spin lift (Magnus)", "0-0.006 m", "none", "grip spins the ball; spin curves the flight"),
    ("Rolling resistance", "0.2-1.5% of g", "none", "holds a resting ball off centre"),
    ("Paddle off level", "up to 1 deg", "level", "after levelling by hand"),
    ("Arm delay", "10-30 ms", "15.5 ms", "measured (fr3-sim-servo-fitted), with a margin"),
    ("Arm smoothing", "30-65 ms", "45 ms", "measured, with a margin"),
    ("Joint speed cap", "150-180 deg/s", "180 deg/s", "the FR3's limit; the streamer must be raised to it"),
    ("Joint acceleration cap", "2500-6000 deg/s2", "plans stay under 14 m/s2 at the face", "a guess: not measured"),
    ("Encoder noise", "0.02 deg", "none", "small"),
    ("Camera frame rate", "75-90 fps", "as it comes", "ELP measured about 85"),
    ("Camera lateness", "20-70 ms, frame to filter", "time-stamped, carried forward", "about 24 ms on arrival plus finding"),
    ("Pixel noise", "0.4-1.2 px", "1 px", "a 12 px ball 1.5 m away"),
    ("Ball-size noise (depth)", "0.3-0.9 px", "0.7 px", "size is the only direct depth cue: 0.7 px is about 8 cm"),
    ("Missed frames", "1-6%", "skipped", "glare, blur"),
    ("Camera calibration error", "up to 6 mm and 0.3 deg", "where the calibration says", "held-out error of the real calibration, 1.3-3.4 mm, with a margin"),
    ("Hidden behind the paddle", "geometry", "skipped", "the blade hides the ball from below"),
    ("Where the ball is put down", "within 45 mm of the centre, rolling up to 2 cm/s", "unknown until seen", "you place it roughly"),
]

FAILURES = [
    ("Joint jitter launched the ball.", "Encoder noise was added to the true arm, so the paddle shook at 2 ms and threw the ball. Noise now goes on the readings only."),
    ("Stepped commands kicked it too.", "Each 10 ms target arrived as a jump, which spikes the paddle's acceleration above g. The real controller ramps between streamed points; the sim does now too."),
    ("Balance home can't bounce.", "Folded, joint 4 must undo joints 2 and 3: 0.73 m/s at most, a 2.7 cm toss. A stretched bounce home gives 1.16 m/s. Result fr3-bounce-home."),
    ("The filter flew through the paddle.", "Frames arrive 20-70 ms late, and carrying the estimate to 'now' ignored the bounce in between. It now bounces off the paddle there too, using the joint history."),
    ("Plans asked for the impossible.", "After each hit the paddle braked to a stop 3 cm up, leaving no room to wind up. Hits now follow straight into the next stroke; hit heights from -8 to +4 cm; plans checked against the arm's acceleration."),
    ("The push came out at a third of the plan.", "The stroke ended accelerating hard, and the lead for the arm's smoothing then asked the joints for more than 180 deg/s. Strokes now wait at a ready point and reach full speed with zero acceleration, and the lead uses the planned velocity through the Jacobian."),
    ("It cancelled its own swing.", "Mid-stroke, the replanner found the ready point unreachable (the paddle had left it) and chose 'push 0'. Once a stroke starts, the push is locked; only timing, place and lean follow the ball."),
    ("Switching hit heights jerked the arm.", "Replans flipped between heights near the hit and the paddle overshot (1.27 m/s instead of 0.59, a 94 cm toss). Heights now lock in the last 0.3 s, and replans blend into the old plan."),
    ("Chasing the ball sideways halved the rally.", "Moving the paddle under the predicted landing lagged and dragged the ball, and chased the depth error. It now stays put and steers by leaning. Result fr3-bounce-sideways (dead end)."),
    ("Centring stuck in a sway.", "A quick speed estimate chased pixel noise; a slow one plus delay rocked the ball. Gains searched on 60 worlds: 100% centred, median 2.3 s."),
    ("Two cameras made centring jitter.", "Their calibrations disagree by a few mm. A resting ball is now placed by Camera A alone; Camera B helps in flight."),
    ("Dribbling balls rolled off.", "After a weak hit the ball chattered on the paddle for 0.3 s before the planner noticed. Two tiny hops now mean 'lying'; centring starts from the flight filter's place and roll. Roll-offs halved."),
    ("Bounce 1 gamed the cost: it dribbled.", "It earned a point per bounce of any size and only -1 for letting the ball lie, against -5 for a drop. So it hopped 1.4 cm, let the ball lie and tossed again, 7 times a try: 10 hits, but no rally. Bounce 2 did the same. Result fr3-bounce-dribble."),
    ("Fixing the cost did not rescue one camera.", "Bounce 3 earned nothing for hops under 8 cm and paid 3 for lying. It rallied honestly (1.1 tosses a try) but dropped after 4 hits, below the planner alone (5.7). With one camera the landing guess misses by 2-3 cm; with two, 9 mm and 40 hits. Result fr3-bounce-one-camera."),
    ("Pixel noise stopped the toss.", "With 2 px noise the resting ball never looked still, so only 1 try in 10 tossed. 'Still' now means it wanders under 12 mm in 0.4 s: 12 of 12 toss (planner only; not in the trained policies)."),
    ("Training was half idle.", "Bounces take uneven time and PPO's workers step in lockstep: 53 decisions a second. 14 workers on 8 cores gave 72."),
]

NEXT = [
    ("Measure the bounce.", "Drop the ball on the racket, film it, and put the restitution in sim (fr3-bounce is open; the sim guesses 0.78-0.90)."),
    ("Raise the limiter, for bouncing only.", "The streamer allows 20 deg/s; bouncing needs up to 180 deg/s and about 4000 deg/s2. Your call (open: fr3-bounce-limiter)."),
    ("Check the bounce home on the real arm.", "[0, -140, -80, 40, 90, 90] clears everything in the model, but move there slowly and look first."),
    ("Plug in Camera B.", "One camera cannot judge a falling ball's depth; two cameras do far better here. Both now share one USB hub that streams only one."),
    ("Recalibrate at the bounce home.", "The paddle is 0.68 m out, not at balance home; the ball tracker must also look above the paddle, not only inside its outline."),
    ("Build the real runner, shadow first.", "Same recorder, sees and decides but sends nothing; then a toss with a hand under it (rules: every policy ships with its debugger)."),
]


SUMMARY = ("The arm starts with the ball at rest on the paddle, rolls it to the middle, tosses it a few centimetres and pumps "
           "the height up hit by hit. A Kalman filter turns camera pixels into a guess of where and when the ball lands; a "
           "hand-written planner works out the hit; a small network trained with PPO corrects that hit once per bounce. With "
           "a second camera the trained policy keeps a 16 cm rally going: 40 hits per 30 s, two thirds of tries never drop. "
           "With one camera depth is the problem: landing guesses miss by 1.5-2 cm, and the first one-camera policy cheated "
           "by dribbling. With the cost fixed (Bounce 3) it rallies honestly but no better than the planner alone. Before "
           "the real arm: plug in Camera B, measure the bounce, raise the limiter.")


def curves(pids):
    out, base = [], None
    for pid in pids:
        f = OUT / f"train-{pid}.jsonl"
        if not f.exists():
            continue
        pts = []
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if "planner" in r and base is None and pid == pids[0]:
                base = r["planner"]["hits_mean"]
            elif r.get("check"):
                pts.append([r["step"], round(r["check"]["hits_mean"], 2)])
        card = paths.read_json(paths.POLICIES / pid / "card.json") or {}
        out.append({"label": card.get("name", pid), "points": pts})
    return {"series": out, "planner": base}


def main(argv=None) -> int:
    ev = json.loads((OUT / "eval.json").read_text())
    rows = ev["rows"]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "clips").mkdir(exist_ok=True)
    clips = json.loads((OUT / "clips" / "clips.json").read_text()) if (OUT / "clips" / "clips.json").exists() else []
    # the headline film is a real rally (two cameras); the one-camera policy's longest try is shown for what it is
    for c in clips:
        if c["name"] == "hero" and c["policy"] == "fr3-bounce-1":
            c["name"], c["caption"] = "bounce1-longest", "Bounce 1, one camera: its longest try. Watch it dribble: tiny hops, let the ball lie, toss again (see What failed)."
        if c["name"] == "fr3-bounce-stereo-1":
            c["name"], c["caption"] = "hero", "From rest: roll to the middle, toss, pump the height up, rally. Two cameras (Bounce 1, two cameras)."
        if c["name"] == "typical" and c["policy"] == "fr3-bounce-1":
            c["caption"] = "Bounce 1, one camera: the middle one of the test tries, by hits."
    order = {"hero": 0}
    clips.sort(key=lambda c: order.get(c["name"], 1))
    for c in clips:
        shutil.copyfile(OUT / c["file"], REP / c["file"])
        c["title"] = {"hero": "From rest to rally", "bounce1-longest": "One camera: dribbling", "fr3-bounce-3": "Bounce 3, one camera, no dribbling", "typical": "A typical try", "planner-same-seed": "Planner alone",
                      "close-start": "The start, close up", "failure": "A failure"}.get(c["name"], c["name"].replace("flaw-", "One flaw: ").replace("-", " "))

    label = lambda pid: ("Planner alone (" + ("v1, frozen with Bounce 1" if "@" in pid else "v2, current") + ")") if pid.startswith("planner") else \
        (paths.read_json(paths.POLICIES / pid / "card.json") or {}).get("name", pid)
    res = []
    for pid, r in rows.items():
        for wk, wname in (("all", "two cameras" if "stereo" in pid else "one camera, measured"), ("stereo", "two cameras"), ("wide", "1.6 times wilder")):
            if wk in r:
                s = r[wk]
                rr = s.get("rows", [])
                tosses = sum(x["launches"] for x in rr) / max(len(rr), 1)
                hh = sorted(x["apex_med"] for x in rr if x.get("apex_med"))
                res.append({"label": label(pid), "world": wname, "tosses": tosses, "height_cm": 100 * hh[len(hh) // 2] if hh else None,
                            **{k: s.get(k) for k in ("hits_mean", "hits_median", "ten_plus", "full_time", "reached_15cm", "pred_err_mm")}})
    noise_names = [k for k in next(iter(rows.values())).keys() if k not in ("all", "stereo", "wide")]
    series = [pid for pid in rows if all(n in rows[pid] for n in noise_names)][:5]
    flaws = {"title": "One flaw at a time (everything else at its middle): mean hits per 30 s try, 48 tries each",
             "series": [label(p) for p in series],
             "rows": [{"name": n + (" (the toss never started: fixed in the planner since)" if n.startswith("pixel noise") else ""),
                       "values": [rows[p][n]["hits_mean"] for p in series]} for n in noise_names]}

    pols = [k for k in rows if k.startswith("fr3-bounce")]
    mono = [k for k in pols if "stereo" not in k]
    best = max(mono, key=lambda k: rows[k]["all"]["hits_mean"]) if mono else None
    st = next((k for k in pols if "stereo" in k), None)
    plan = rows.get("planner@fr3-bounce-1", rows.get("planner"))
    b = rows[best]["all"] if best else plan["all"]
    figures = []
    if st:
        figures.append({"value": f"{rows[st]['all']['hits_mean']:.0f}", "label": f"hits per 30 s with two cameras; {100 * rows[st]['all']['full_time']:.0f}% of tries never drop", "kind": "sim"})
    figures.append({"value": f"{100 * b['launched']:.0f}%", "label": "of tries centred and tossed from rest", "kind": "sim"})
    b3 = rows.get("fr3-bounce-3")
    figures.append({"value": f"{plan['all']['hits_mean']:.1f}", "label": "hits per 30 s with one camera: the planner alone is the best honest result", "kind": "sim"})
    if b3:
        figures.append({"value": f"{b3['all']['hits_mean']:.1f}", "label": "hits per 30 s, one-camera policy that may not dribble (Bounce 3)", "kind": "sim"})
    card = card_of("fr3-bounce-1")
    sample_dir = record_sim(best or "planner", 3_000_000)
    data = {
        "headline": "Bouncing on the FR3, in sim: it starts from rest, tosses, and rallies",
        "lede": f"Built and trained overnight, {time.strftime('%d %b %Y')}. Every number here is from the simulator (kind: sim); the robot stayed off.",
        "summary": SUMMARY,
        "figures": figures, "clips": clips,
        "network": [{"label": "Input", "size": 27, "what": "the filter's landing guess and doubt, the last miss, the paddle, its last answer"},
                    {"label": "Hidden", "size": 64, "what": "tanh"}, {"label": "Hidden", "size": 64, "what": "tanh"},
                    {"label": "Output", "size": 5, "what": "aim height (0.18-0.42 m), pull to middle (0.5-1), lean x and y (+-4 deg), push (x0.8-1.2)"}],
        "io": card["inputs"], "noises": [{"what": a, "range": b_, "believes": c, "why": d} for a, b_, c, d in NOISES],
        "flaws": flaws, "results": res, "results_title": ev.get("results_title", "Results on unseen worlds: 64 tries of 30 s each, the same seeds for every row"),
        "curves": curves(pols), "failures": [{"what": a, "fix": b_} for a, b_ in FAILURES], "next": [{"what": a, "why": b_} for a, b_ in NEXT],
        "log_sample": log_report(sample_dir),
        "footer": f"Made {time.strftime('%Y-%m-%d %H:%M')} from out/fr3/bounce/eval.json ({ev['made']}). Code in fr3/bounce/. All sim.",
    }
    (REP / "data.json").write_text(json.dumps(data, indent=1))
    shutil.copyfile(paths.ROOT / "fr3" / "bounce" / "report_page.html", REP / "index.html")
    print(REP / "index.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
