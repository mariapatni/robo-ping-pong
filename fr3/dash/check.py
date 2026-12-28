"""Check every card against fr3/RULES.md.

    .venv/bin/python -m fr3.dash.check            exit code 1 if anything fails
    .venv/bin/python -m fr3.dash.check --no-sim   skip running the policies
"""

from __future__ import annotations

import argparse
import datetime
import math
import re
from pathlib import Path

from . import paths, results, runtime
from .cards import KINDS, NODE_KINDS, STATUSES, curves
from .paths import read_json, valid_id

CLIP_MAX = 8 * 1024 * 1024


def words(s: str) -> int:
    return len(s.split())


def sentences(s: str) -> int:
    return len([x for x in re.split(r"[.!?]+(?:\s+|$)", s.strip()) if x.strip()])


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _str(x) -> bool:
    return isinstance(x, str) and bool(x.strip())


def check_card(d: Path, all_ids: set[str]) -> list[str]:
    """What is wrong with one policy folder. Empty when it follows the rules."""
    bad: list[str] = []
    c = read_json(d / "card.json")
    if not isinstance(c, dict):
        return ["card.json is missing or not valid JSON"]
    if not valid_id(d.name):
        bad.append("the folder name must be lowercase-with-dashes")
    if c.get("id") != d.name:
        bad.append(f"id is {c.get('id')!r} but the folder is {d.name!r}")
    for k in ("name", "task", "robot", "one_line", "eli5"):
        if not _str(c.get(k)):
            bad.append(f"{k} is missing")
    try:
        datetime.date.fromisoformat(str(c.get("date")))
    except ValueError:
        bad.append("date must look like 2026-11-24")
    status = c.get("status")
    if status not in STATUSES:
        bad.append(f"status must be one of {', '.join(STATUSES)}")
    if c.get("approved") is not None:  # the Deploy menu's Approved tab: it did its job on the real arm
        if not _str(c["approved"]):
            bad.append("approved must say what it did on the real arm")
        if status != "deployable" or "real" not in ((c.get("deploy") or {}).get("targets") or []):
            bad.append("approved needs status deployable and the real robot among deploy.targets")
    if not isinstance(c.get("sample"), bool):
        bad.append("sample must be true or false")
    parent = c.get("parent")
    if parent is not None and (not isinstance(parent, str) or parent not in all_ids or parent == d.name):
        bad.append(f"parent {parent!r} is not another policy")

    if _str(c.get("one_line")) and len(c["one_line"]) > 90:
        bad.append(f"one_line is {len(c['one_line'])} characters, limit 90")
    if _str(c.get("eli5")):
        if words(c["eli5"]) > 60:
            bad.append(f"eli5 is {words(c['eli5'])} words, limit 60")
        if sentences(c["eli5"]) > 3:
            bad.append(f"eli5 is {sentences(c['eli5'])} sentences, limit 3")
    diff = c.get("different")
    if not isinstance(diff, list) or not 1 <= len(diff) <= 3 or not all(_str(x) for x in diff):
        bad.append("different needs 1 to 3 bullets")
    else:
        bad += [f"different bullet is {words(x)} words, limit 12: {x[:30]}..." for x in diff if words(x) > 12]
    g = c.get("glossary", {})
    if not isinstance(g, dict) or not all(_str(k) and _str(v) for k, v in g.items()):
        bad.append("glossary must map words to plain explanations")

    for key, end in (("inputs", "from"), ("outputs", "to")):
        rows = c.get(key)
        if not isinstance(rows, list) or not rows or not all(
                isinstance(r, dict) and _str(r.get("name")) and _str(r.get("unit")) and _str(r.get(end))
                and isinstance(r.get("size"), int) and not isinstance(r.get("size"), bool) and r["size"] > 0 for r in rows):
            bad.append(f"every one of {key} needs name, size, unit and {end}")

    bad += _check_flow(c.get("flow"))
    scripted = c.get("training") is None
    bad += _check_network(c, scripted)
    if scripted:
        if c.get("sample") is not True:
            bad.append("no training block: say how it was trained, or set sample: true")
    else:
        t = c["training"]
        if not isinstance(t, dict) or not _str(t.get("algo")) or not _num(t.get("steps")) or not _str(t.get("loss_label")):
            bad.append("training needs algo, steps and loss_label")

    res = c.get("results")
    if not isinstance(res, list) or not 1 <= len(res) <= 4:
        bad.append("results needs 1 to 4 numbers")
    else:
        for r in res:
            if not (isinstance(r, dict) and _str(r.get("label")) and _num(r.get("value")) and _str(r.get("unit"))
                    and r.get("kind") in KINDS):
                bad.append(f"each result needs label, value, unit and a kind ({', '.join(KINDS)})")
                break

    try:
        cv = curves(d)
        if cv is None and not scripted:
            bad.append("curves.csv is missing")
        elif cv is not None and not cv["step"] and status != "training":
            bad.append("curves.csv is empty")
    except (ValueError, OSError) as e:
        bad.append(str(e))
    clip = d / "clip.mp4"
    if clip.exists() and clip.stat().st_size > CLIP_MAX:
        bad.append("clip.mp4 is over 8 MB")

    dep = c.get("deploy")
    if status == "deployable":
        if not isinstance(dep, dict):
            bad.append("deployable needs a deploy block")
        else:
            if not runtime.ENTRY_RE.fullmatch(str(dep.get("entry", ""))):
                bad.append("deploy.entry must look like deploy:make")
            if not _num(dep.get("rate_hz")) or not 1 <= dep["rate_hz"] <= 500:
                bad.append("deploy.rate_hz must be 1 to 500")
            cap = dep.get("max_joint_speed_deg_s")
            if not _num(cap) or not 0 < cap <= runtime.MAX_SPEED_CAP:
                bad.append(f"deploy.max_joint_speed_deg_s must be up to {runtime.MAX_SPEED_CAP:g}")
            if not isinstance(dep.get("needs_calibration"), bool):
                bad.append("deploy.needs_calibration must be true or false")
            beat = dep.get("beat_ms")
            if beat is not None and (not _num(beat) or not _num(dep.get("rate_hz")) or not 2 <= beat <= 1000
                                     or abs(beat * dep["rate_hz"] - 1000) > 1):
                bad.append("deploy.beat_ms must be 2 to 1000, and 1000 / rate_hz")
            late = dep.get("sim_delay_ms")
            if late is not None and (not _num(late) or not 0 <= late <= 1000):
                bad.append("deploy.sim_delay_ms must be 0 to 1000")
            if not isinstance(dep.get("needs_ball", False), bool):
                bad.append("deploy.needs_ball must be true or false")
            tg = dep.get("targets")
            if not isinstance(tg, list) or not tg or not set(map(str, tg)) <= {"sim", "real"}:
                bad.append("deploy.targets must be sim, real or both")
            if c.get("task") == "bounce" and isinstance(tg, list) and "real" in tg:  # RULES.md, "Keep-out"
                ko = dep.get("keepout")
                f = d / "deploy.py"
                sha = __import__("hashlib").sha256(f.read_bytes()).hexdigest() if f.exists() else None
                if not isinstance(ko, dict) or not ko.get("passed") or ko.get("guard_ends") != 0:
                    bad.append("real bounce needs a passing keep-out gate: python -m fr3.bounce.safety " + d.name)
                elif ko.get("deploy_sha256") != sha:
                    bad.append("deploy.py changed since its keep-out gate: run python -m fr3.bounce.safety " + d.name)
    return bad


def _check_flow(flow) -> list[str]:
    bad = []
    if not isinstance(flow, dict) or not isinstance(flow.get("nodes"), list) or not isinstance(flow.get("edges"), list):
        return ["flow needs nodes and edges"]
    nodes = [n for n in flow["nodes"] if isinstance(n, dict)]
    if not 3 <= len(nodes) <= 7:
        bad.append(f"flow has {len(nodes)} boxes, it needs 3 to 7")
    ids = [n.get("id") for n in nodes]
    if len(set(map(str, ids))) != len(ids) or not all(_str(i) for i in ids):
        bad.append("every flow box needs its own id")
    for n in nodes:
        if not _str(n.get("label")) or not 1 <= words(n["label"]) <= 3:
            bad.append(f"flow label {n.get('label')!r} must be 1 to 3 words")
        if n.get("kind") not in NODE_KINDS:
            bad.append(f"flow box kind must be one of {', '.join(NODE_KINDS)}")
    for e in flow["edges"]:
        if not isinstance(e, dict) or e.get("from") not in ids or e.get("to") not in ids:
            bad.append("a flow arrow points at a box that does not exist")
        elif not _str(e.get("label")):
            bad.append(f"the arrow {e['from']} to {e['to']} has no label")
    used = {x for e in flow["edges"] if isinstance(e, dict) for x in (e.get("from"), e.get("to"))}
    if not flow["edges"] or [i for i in ids if i not in used]:
        bad.append("every flow box needs an arrow")
    return bad


def _check_network(c: dict, scripted: bool) -> list[str]:
    net = c.get("network")
    if scripted and net == []:
        return []
    if not isinstance(net, list) or len(net) < 2 or not all(
            isinstance(x, dict) and _str(x.get("label")) and isinstance(x.get("size"), int)
            and not isinstance(x.get("size"), bool) and x["size"] > 0 for x in net):
        return ["network needs at least an input and an output layer, each with label and size"]
    bad = []
    for key, layer in (("inputs", net[0]), ("outputs", net[-1])):
        try:
            total = sum(r["size"] for r in c[key])
        except (KeyError, TypeError):
            continue
        if total != layer["size"]:
            bad.append(f"{key} add up to {total} but the network's {layer['label']} layer is {layer['size']}")
    return bad


def run(policies: Path | None = None, results_dir: Path | None = None, sim: bool = True, scene: Path | None = None,
        sim_result=None) -> list[dict]:
    """[{what, id, ok, problems}] for everything on the dashboard.

    `sim_result(card)` -> {"state", "why"} lets the server reuse the checks it has already run."""
    policies = policies or paths.POLICIES
    scene = scene or paths.SCENE
    dirs = sorted(d for d in policies.glob("*") if d.is_dir() and not d.name.startswith((".", "_")))
    ids = {d.name for d in dirs}
    out, arm = [], None
    for d in dirs:
        bad = check_card(d, ids)
        c = read_json(d / "card.json")
        note = ""
        if isinstance(c, dict) and c.get("status") == "deployable" and isinstance(c.get("deploy"), dict) and valid_id(d.name):
            c = {**c, "id": d.name}
            if sim_result is not None:
                r = sim_result(c)
                if r["state"] == "running":
                    note = "sim check running"
                elif r["state"] != "pass":
                    bad.append(f"sim check: {r['why']}")
            elif sim:
                try:
                    if arm is None:
                        from .robot import Arm
                        arm = Arm(scene)
                    r = runtime.sim_check(c, arm, policies)
                    if not r["ok"]:
                        bad.append("sim check: " + r["why"])
                except Exception as e:
                    bad.append(f"sim check could not run: {str(e).splitlines()[0][:120]}")
            else:
                try:
                    if c.get("task") == "bounce":  # its own controller and network (fr3.bounce), asked once per bounce
                        from fr3.bounce.evaluate import load_core
                        load_core(d.name)
                    else:
                        runtime.load(c, policies)
                except Exception as e:
                    bad.append(f"deploy does not load: {e}")
        out.append({"what": "policy", "id": d.name, "ok": not bad, "problems": bad, "note": note})
    out += results.check_all(results_dir)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Check every card against fr3/RULES.md.")
    p.add_argument("--no-sim", action="store_true", help="do not run the deployable policies in the sim")
    a = p.parse_args(argv)
    rows = run(sim=not a.no_sim)
    for r in rows:
        if r["ok"] and r["what"] == "result":
            continue  # there are many: only say how many passed
        print(("pass  " if r["ok"] else "FAIL  ") + f"{r['what']:<8}{r['id']}")
        for b in r["problems"]:
            print("        - " + b)
    n, res = sum(not r["ok"] for r in rows), [r for r in rows if r["what"] == "result"]
    print(f"pass  {sum(r['ok'] for r in res)} of {len(res)} results")
    print(f"\n{len(rows) - n} of {len(rows)} pass" + (f", {n} to fix" if n else ""))
    return 1 if n else 0


if __name__ == "__main__":
    raise SystemExit(main())
