"""The sim benchmarks, in plain words. They are evidence under a conclusion.

Every number is read from out/fr3/bench/<name>/summary.json; only the words are
ours. If a number is missing the benchmark's own sentence is used instead.
"""

from __future__ import annotations

import re
from pathlib import Path
from statistics import median

from . import paths
from .paths import read_json

QUESTIONS = {
    "goto": "Does the arm end up where we tell it to?",
    "rate": "How often should we send the arm a target?",
    "bandwidth": "How fast a wiggle can the arm follow?",
    "mount": "Can a fast move tip the table over?",
    "instant": "How fast could the arm be if its motors were perfect?",
}


def _goto(s):
    both = s["acc_360"] + s["acc_1000"]
    swing = sorted(m["settle_s"] for m in both if "90" in m["name"])
    lands = max(abs(m["steady_error_deg"]) for m in both) < 0.1
    yes = "Yes, in sim every move lands" if lands else "Not always: in sim some moves miss"
    return f"{yes}. A 90° swing takes {swing[0]:.1f} to {swing[-1]:.1f} s."


def _rate(s):
    at = {round(r["period_ms"]): r["lag_ms"] for r in s["ramp"]}
    slow = max(at)
    return f"Every 8 ms is plenty: the arm trails by {at[8]:.0f} ms. Every {slow} ms, it trails by {at[slow]:.0f} ms."


def _bandwidth(s):
    f = {k: s["median_over_joints"][k]["f_3db_hz"] for k in ("acc360_amp1", "acc1000_amp1", "acc360_amp5", "acc1000_amp5")}
    return (f"A 1° wiggle works up to {f['acc360_amp1']:.0f} to {f['acc1000_amp1']:.0f} times a second, "
            f"a 5° one up to {f['acc360_amp5']:.0f} to {f['acc1000_amp5']:.0f}.")


def _instant(s):
    joints = [j["20"] for j in s["joint_moves_s"].values() if "20" in j]
    mid = lambda k: median(j[k] for j in joints)
    return (f"A 20° turn would take {mid('torque 1x + 180deg/s'):.2f} s. With a realistic motor it takes "
            f"{mid('servoed 1000'):.2f} to {mid('servoed 360'):.2f} s.")


GUESSED_TABLE = "25 kg, 0.36 m"  # the sim agent's middle case, from the photo


def _mount(s):
    t = s["tipping_acceleration_deg_s2"]
    every = all(v == 0 for v in t["all joints, at 180 deg/s"].values())
    return (f"Yes, clamp it first. Starting all six joints tips it at {t['all joints, from rest'][GUESSED_TABLE]:.0f}°/s²"
            + ("; at full speed every table we tried tips." if every else "."))


ANSWERS = {"mount": _mount, "goto": _goto, "rate": _rate, "bandwidth": _bandwidth, "instant": _instant}


def _text(s, *keys):
    return next((s[k].strip() for k in keys if isinstance(s.get(k), str) and s[k].strip()), "")


def words(name: str, s: dict) -> dict:
    """{question, answer, assumes, details} for one benchmark."""
    theirs = _text(s, "answer", "finding", "headline", "one_line", "conclusion", "summary")
    try:
        answer = ANSWERS[name](s)
    except (KeyError, TypeError, ValueError, IndexError, StopIteration):
        answer = theirs
    a = s.get("assumptions") if isinstance(s.get("assumptions"), dict) else {}
    bits = []
    for key, unit, say in (("servo loop", "Hz", "a {} Hz servo"), ("command latency", "ms", "{} ms of delay"), ("peak torque N m", None, "a guessed torque")):
        v = str(a.get(key, ""))
        if "real" in v:                                    # measured on the arm: not an assumption
            continue
        m = re.search(rf"([\d.]+) ?{unit}", v) if unit else None
        if m or (v and not unit):
            bits.append(say.format(m.group(1)) if m else say)
    assumes = "Assumes " + (", ".join(bits[:-1]) + " and " if len(bits) > 1 else "") + bits[-1] + (": none measured yet." if not any("real" in str(v) for v in a.values()) else ", still unmeasured.") if bits else ""
    if name == "mount":  # this one is about the table, not the motors
        assumes = f"Assumes a table of {GUESSED_TABLE.replace(', ', ' with legs ')} out from the middle, guessed from the photo, and a stiff, level floor."
    details = [t for t in (theirs if theirs != answer else "", _text(s, "caveat")) if t]
    details += [f"{k}: {v}" for k, v in a.items() if isinstance(v, (str, int, float))]
    return {"question": _text(s, "question") if name not in QUESTIONS else QUESTIONS[name], "answer": answer, "assumes": assumes, "details": details}


def _figure(d: Path, named) -> str | None:
    if isinstance(named, str) and re.fullmatch(r"[\w.\-]+\.(png|jpg|jpeg|webp)", named) and (d / named).is_file():
        return f"/files/bench/{d.name}/{named}"
    png = next(iter(sorted(d.glob("*.png"))), None)
    return f"/files/bench/{d.name}/{png.name}" if png else None


def load(name: str) -> dict | None:
    """One benchmark, or None if it has not been run."""
    d = paths.inside(paths.BENCH, name)
    s = read_json(d / "summary.json") if d and d.is_dir() and re.fullmatch(r"[\w\-]+", name) else None
    if not isinstance(s, dict):
        return None
    return {"id": name, "title": s.get("title") or name.replace("_", " "), **words(name, s),
            "kind": s.get("kind") if s.get("kind") in ("real", "sim", "spec", "guess") else "sim",
            "date": s.get("date"), "figure": _figure(d, s.get("figure") or s.get("picture"))}


def load_all() -> list[dict]:
    return [b for d in sorted(paths.BENCH.glob("*")) if d.is_dir() and (b := load(d.name))]
