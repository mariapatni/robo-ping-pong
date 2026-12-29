"""The Bounce 7 training log on the Next policy page (localhost:8800/#next): what was decided while training, and why.

    .venv/bin/python -m fr3.bounce.trainlog add "what" "why" [--kind sim]
    .venv/bin/python -m fr3.bounce.trainlog status          # the stage table from the newest train-<id>.jsonl
"""

from __future__ import annotations

import argparse
import datetime
import json

from fr3.dash import paths

PAGE = paths.ROOT / "fr3" / "dash" / "static" / "proposals" / "fr3-bounce7.json"
OUT = paths.ROOT / "out" / "fr3" / "bounce"


def _load():
    d = json.load(open(PAGE))
    d.setdefault("training_log", {"policy": "fr3-bounce7", "entries": [],
                                  "intro": "Trained in sim while the robot is off. Newest first. Each check plays 48 unseen 30 s tries."})
    return d


def _save(d):
    PAGE.write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n")


AIMS = ["Bounce at all inside the clamper", "Get under the ball, bring it back to the middle",
        "Same hits with eyes as noisy as the real cameras", "Same hits with the real arm's timing",
        "Pull a drifting ball back; 60-100 in a row", "Hold up when everything is worse than expected"]
OPENS = ["start", "by 100k", "by 160k", "by 220k", "by 280k", "follow-on run"]


def add(what, why, kind=None, state="done", phase=None):
    d = _load()
    e = {"when": datetime.datetime.now().strftime("%m-%d %H:%M"), "what": what, "why": why, "state": state}
    if phase is not None:
        e["phase"] = int(phase)
    if kind:
        e["kind"] = kind
    d["training_log"]["entries"].append(e)
    _save(d)


def status(pid="fr3-bounce7"):
    from fr3.bounce.train import B7_NAMES
    rows = [json.loads(l) for l in open(OUT / f"train-{pid}.jsonl")]
    planner = next((r["planner"] for r in rows if "planner" in r), None)
    stage = max([r["stage"] for r in rows if "stage" in r], default=0)
    checks = [r for r in rows if r.get("check")]
    last = checks[-1] if checks else None
    best = {}
    for r in checks:
        bw = r["check"].get("by_world") or []
        for k, v in enumerate(bw):
            best[k] = max(best.get(k, 0), v)
    t = {"label": f"Now: stage {stage + 1} ({B7_NAMES[stage]}), step {rows[-1].get('step', 0):,}", "kind": "sim",
         "cols": ["Stage", "Planner alone (hits / 30 s)", "Network, last check", "Network, best check"],
         "rows": [[B7_NAMES[k], f"{planner['by_world'][k]:.1f}" if planner else "-",
                   f"{last['check']['by_world'][k]:.1f}" if last else "-", f"{best[k]:.1f}" if k in best else "-"]
                  for k in range(len(B7_NAMES))]}
    d = _load()
    d["training_log"]["status"] = t
    # one card per phase: state, numbers, aim, and the decisions taken in it without you
    t0 = rows[0]["time"]
    last_t, last_step = rows[-1]["time"], rows[-1].get("step", 0)
    total = 400_000
    rate = last_step / max(last_t - t0, 1.0)
    phases = []
    names = B7_NAMES + ["S6 worse"]
    for k, name in enumerate(names):
        st = "done" if k < stage else "now" if k == stage else "waiting"
        if k == len(B7_NAMES):
            st = "queued"
        phases.append({"n": k + 1, "name": name, "state": st, "opens": OPENS[k], "aim": AIMS[k],
                       "planner": round(planner["by_world"][k], 1) if planner and k < len(planner["by_world"]) else None,
                       "last": round(last["check"]["by_world"][k], 1) if last and k < len(last["check"]["by_world"]) else None,
                       "best": round(best[k], 1) if k in best else None,
                       "decisions": [e for e in d["training_log"]["entries"] if e.get("phase") == k]})
    eta = (total - last_step) / rate if rate > 0 else None
    d["training_log"]["phases"] = phases
    d["training_log"]["progress"] = {"step": last_step, "total": total, "updated": datetime.datetime.now().strftime("%H:%M"),
                                     "eta": (datetime.datetime.now() + datetime.timedelta(seconds=eta + 1800)).strftime("%H:%M") if eta else None,
                                     "gate": "20 hits / 30 s and better than the planner"}
    _save(d)
    return t


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["add", "status"])
    ap.add_argument("what", nargs="?")
    ap.add_argument("why", nargs="?")
    ap.add_argument("--kind")
    ap.add_argument("--state", default="done")
    ap.add_argument("--phase", type=int, help="1-6: the phase this decision belongs to")
    a = ap.parse_args(argv)
    if a.cmd == "add":
        add(a.what, a.why, a.kind, a.state, None if a.phase is None else a.phase - 1)
    else:
        print(json.dumps(status(), indent=1))


if __name__ == "__main__":
    main()
