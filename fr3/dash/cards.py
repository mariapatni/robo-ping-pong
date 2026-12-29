"""Read the policy cards, their loss curves and the experiments from disk.

Nothing is cached across requests except a policy's colour, which is handed
out once and kept in colours.json so it never changes.
"""

from __future__ import annotations

import csv
import math
import re
import threading
from pathlib import Path

from . import paths
from .paths import read_json, valid_id, write_json

STATUSES = ("training", "trained", "deployable", "retired")
KINDS = ("real", "sim", "spec", "guess")
NODE_KINDS = ("sense", "think", "act", "guard")
N_COLOURS = 8  # --s1..--s8 in theme.css, checked with the palette validator
MAX_POINTS = 600
_colour_lock = threading.Lock()


def curves(d: Path) -> dict | None:
    """{step, loss, score} from curves.csv; raises ValueError if it does not parse."""
    p = d / "curves.csv"
    if not p.exists():
        return None
    step, loss, score = [], [], []
    with open(p, newline="") as f:
        r = csv.DictReader(f)
        if not r.fieldnames or "step" not in r.fieldnames or "loss" not in r.fieldnames:
            raise ValueError("curves.csv needs a header: step,loss[,score]")
        rows = list(r)
    for i, row in enumerate(rows):
        try:
            s, l = float(row["step"]), float(row["loss"])
            sc = float(row["score"]) if row.get("score") not in (None, "") else None
        except (TypeError, ValueError) as e:
            if i == len(rows) - 1:
                break  # the last line may be half written while training appends
            raise ValueError(f"curves.csv line {i + 2}: {e}") from None
        if not (math.isfinite(s) and math.isfinite(l)):
            raise ValueError(f"curves.csv line {i + 2}: not a finite number")
        if step and s < step[-1]:
            raise ValueError(f"curves.csv line {i + 2}: steps go backwards")
        step.append(s), loss.append(l), score.append(sc)
    if len(step) > MAX_POINTS:  # a long live run: average down to what a chart can show
        k = math.ceil(len(step) / MAX_POINTS)
        cut = range(0, len(step), k)
        loss = [sum(loss[i:i + k]) / len(loss[i:i + k]) for i in cut]
        score = [next((x for x in score[i:i + k] if x is not None), None) for i in cut]
        step = [step[min(i + k // 2, len(step) - 1)] for i in cut]
    return {"step": step, "loss": loss, "score": score}


def natural(s: str) -> list:
    return [(1, int(x), "") if x.isdigit() else (0, 0, x) for x in re.split(r"(\d+)", s)]


def _colours(ids: list[str]) -> dict[str, int]:
    """id -> slot, remembered for ever. Nothing already given out is changed."""
    with _colour_lock:
        known = read_json(paths.COLOURS, {}) or {}
        new = [i for i in ids if i not in known]
        for i in new:
            known[i] = max(known.values(), default=-1) + 1
        if new:
            try:
                write_json(paths.COLOURS, known)
            except OSError:
                pass  # read-only checkout: same answer next time anyway
        return known


def load_policy(pid: str) -> dict | None:
    if not valid_id(pid):
        return None
    d = paths.inside(paths.POLICIES, pid)
    if d is None or not (d / "card.json").is_file():
        return None
    card = read_json(d / "card.json")
    if not isinstance(card, dict):
        return {"id": pid, "name": pid, "broken": "card.json is not valid JSON", "status": "retired"}
    return card


def policies(base: Path | None = None) -> list[dict]:
    base = base or paths.POLICIES
    out = []
    for d in sorted(p for p in base.glob("*") if p.is_dir() and valid_id(p.name)):
        card = load_policy(d.name)
        if card is None:
            continue
        card = {**card, "id": d.name}
        try:
            card["curves"] = curves(d)
        except (ValueError, OSError) as e:
            card["curves"], card["curves_error"] = None, str(e)
        card["clip"] = f"/files/policies/{d.name}/clip.mp4" if (d / "clip.mp4").is_file() else None
        from .realrun import runs
        card["runs"] = runs(d.name, base)
        notes = d / "notes.md"
        card["notes"] = notes.read_text()[:20000] if notes.is_file() else None
        out.append(card)
    # Samples are not results, so they take no series colour.
    slots = _colours([c["id"] for c in sorted(out, key=lambda c: (str(c.get("date", "")), natural(c["id"])))
                      if c["curves"] and not c.get("sample")])
    for c in out:
        n = slots.get(c["id"])
        c["colour"] = None if n is None else n % N_COLOURS + 1
        c["dashed"] = n is not None and n >= N_COLOURS  # never a ninth hue: same hue, dashed
    order = {s: i for i, s in enumerate(("deployable", "training", "trained", "retired"))}
    # Live ones first; inside a group, in the order the colours were given out.
    out.sort(key=lambda c: (order.get(c.get("status"), 9), slots.get(c["id"], -1), natural(c["id"])))
    return out


def curve_of(pid: str) -> dict | None:
    """One policy's loss curve, for the live page."""
    d = paths.inside(paths.POLICIES, pid) if valid_id(pid) else None
    try:
        return curves(d) if d else None
    except (ValueError, OSError):
        return None


def deployable() -> list[dict]:
    return [c for c in policies() if c.get("status") == "deployable"]
