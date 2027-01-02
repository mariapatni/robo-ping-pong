"""The results log: one JSON file per conclusion, in fr3/results/<area>/<id>.json.

Read only. Nothing here changes a conclusion; see seed_results.py for how the
first ones were written.
"""

from __future__ import annotations

import datetime
import re
from pathlib import Path

from . import bench, paths
from .paths import read_json, valid_id

AREAS = ("hardware", "sim", "policy", "network")
ROBOTS = ("fr3", "so101")
STATUSES = ("current", "open", "replaced", "dead-end")
KINDS = ("real", "sim", "spec", "guess")
CARRIES = ("yes", "no", "unknown")
VERDICTS = ("best", "ok", "no")
PICTURES = {".png", ".jpg", ".jpeg", ".webp"}
# Where a picture may come from. Read where it lies: never copied, never linked elsewhere.
LOCAL = ("out/", "fr3/docs/photos/")  # never on GitHub
PICTURE_ROOTS = ("out/", "so101/cad/out/", "fr3/docs/photos/", "fr3/results/")
ARCHIVE = "http://localhost:8801"  # the old lab dashboard, which serves the originals
ARCHIVED = ("out/", "so101/cad/out/", "so101/policies/keepup/", "so101/lab/content/")


def picture_path(entry: dict) -> Path | None:
    """The picture on disk, if it is one we may show."""
    rel = entry.get("picture")
    if not isinstance(rel, str) or not rel.startswith(PICTURE_ROOTS):
        return None
    p = paths.inside(paths.ROOT, rel)
    if p is None or p.suffix.lower() not in PICTURES or not p.is_file():
        return None
    return p if str(p.relative_to(paths.ROOT.resolve())).startswith(PICTURE_ROOTS) else None


def files(base: Path | None = None):
    base = base or paths.RESULTS
    for area in AREAS:
        yield from sorted((base / area).glob("*.json"))


def load(base: Path | None = None) -> list[dict]:
    """Every readable conclusion, newest first."""
    out = []
    for f in files(base):
        e = read_json(f)
        if isinstance(e, dict) and valid_id(f.stem):
            out.append({**e, "id": f.stem, "area": f.parent.name})
    out.sort(key=lambda e: (str(e.get("date", "")), e.get("robot") == "fr3"), reverse=True)
    return out


def find(rid: str) -> dict | None:
    if not valid_id(rid):
        return None
    return next((e for e in load() if e["id"] == rid), None)


def _evidence(ref) -> dict:
    """A reference as something the page can show: a figure, a link to the original, or just its name."""
    ref = str(ref)
    g = re.fullmatch(r"out/fr3/bench/([\w\-]+)", ref)
    if g:
        b = bench.load(g.group(1))
        if b:
            return {"ref": ref, "bench": b}
    path, _, frag = ref.partition("#")
    if path.startswith(ARCHIVED) and not path.startswith("out/fr3/"):
        if path.startswith("so101/lab/content/"):
            tab = "research" if "research" in path else "experiments"
            return {"ref": ref, "label": f"lab {tab}: {frag}" if frag else path, "href": f"{ARCHIVE}/#{tab}"}
        if re.fullmatch(r"[\w./\-]+", path) and re.search(r"\.(png|jpe?g|mp4|txt|json|md)$", path):
            return {"ref": ref, "label": path.rsplit("/", 1)[-1], "href": f"{ARCHIVE}/files/{path}"}
    return {"ref": ref, "label": ref}


def view(entries: list[dict] | None = None) -> dict:
    """What the Results pages need."""
    entries = load() if entries is None else entries
    newer = {e["replaces"]: e["id"] for e in entries if isinstance(e.get("replaces"), str)}
    titles = {e["id"]: e.get("title", e["id"]) for e in entries}
    cited, rows = set(), []
    for e in entries:
        ev = [_evidence(r) for r in (e.get("evidence") or [])]
        cited |= {x["bench"]["id"] for x in ev if "bench" in x}
        rows.append({**{k: e.get(k) for k in ("id", "area", "robot", "date", "title", "status", "why", "kind", "carries_over")},
                     "options": e.get("options") or [], "evidence": ev,
                     "picture": f"/picture/{e['id']}" if picture_path(e) else None,
                     "replaced_by": titles.get(newer.get(e["id"]))})
    counts = {a: {s: sum(r["area"] == a and r["status"] == s for r in rows) for s in STATUSES} for a in AREAS}
    return {"results": rows, "counts": counts, "more_evidence": [b for b in bench.load_all() if b["id"] not in cited]}


# -- rules ---------------------------------------------------------------------


def _words(s: str) -> int:
    return len(s.split())


def _str(x) -> bool:
    return isinstance(x, str) and bool(x.strip())


def has_pictures(entries) -> bool:
    """Are our pictures here? LOCAL is never on GitHub, so a fresh copy has none of them, and that is no mistake."""
    return any(str(e.get("picture")).startswith(LOCAL) and picture_path(e) for e in entries)


def check(f: Path, entries: dict[str, dict], where: dict[str, int], pictures: bool = True) -> list[str]:
    """What is wrong with one conclusion. `entries` is id -> content, `where` how often each id is used;
    `pictures` False: a picture in LOCAL may be missing."""
    e = read_json(f)
    if not isinstance(e, dict):
        return ["not valid JSON"]
    bad = []
    if not valid_id(f.stem):
        bad.append("the file name must be lowercase-with-dashes")
    if e.get("id") != f.stem:
        bad.append(f"id is {e.get('id')!r} but the file is {f.stem!r}")
    if where.get(f.stem, 1) > 1:
        bad.append("another result already has this id")
    if e.get("area") != f.parent.name or e.get("area") not in AREAS:
        bad.append("area must match its folder")
    for key, allowed in (("robot", ROBOTS), ("status", STATUSES), ("kind", KINDS), ("carries_over", CARRIES)):
        if e.get(key) not in allowed:
            bad.append(f"{key} must be one of {', '.join(allowed)}")
    try:
        datetime.date.fromisoformat(str(e.get("date")))
    except ValueError:
        bad.append("date must look like 2026-11-24")
    for key, most in (("title", 12), ("why", 40)):
        if not _str(e.get(key)):
            bad.append(f"{key} is missing")
        elif _words(e[key]) > most:
            bad.append(f"{key} is {_words(e[key])} words, limit {most}")
    opts = e.get("options", [])
    if not isinstance(opts, list) or len(opts) > 5 or not all(
            isinstance(o, dict) and _str(o.get("label")) and o.get("verdict") in VERDICTS
            and (o.get("note") is None or isinstance(o["note"], str)) for o in opts):
        bad.append("options must be 0 to 5, each with a label and a verdict (best, ok, no)")
        opts = []
    best = sum(o["verdict"] == "best" for o in opts)
    if e.get("status") == "current" and opts and best != 1:
        bad.append(f"options has {best} best, a decided result needs exactly one")
    elif e.get("status") == "open" and best:
        bad.append("an open question cannot have a best option yet")
    elif best > 1:
        bad.append("options has more than one best")
    if e.get("picture") is not None and picture_path(e) is None and (pictures or not str(e["picture"]).startswith(LOCAL)):
        bad.append(f"picture {e['picture']!r} is missing or not somewhere we may show")
    if not opts and not e.get("picture"):
        bad.append("needs a picture or options")
    if not isinstance(e.get("evidence", []), list) or not all(_str(x) for x in e.get("evidence", [])):
        bad.append("evidence must be a list of references")
    rep = e.get("replaces")
    if rep is not None:
        if rep not in entries or rep == f.stem:
            bad.append(f"replaces {rep!r}, which is not a result")
        elif entries[rep].get("status") != "replaced":
            bad.append(f"{rep} must have status replaced")
    if e.get("status") == "replaced" and not any(x.get("replaces") == f.stem for x in entries.values()):
        bad.append("marked replaced, but nothing replaces it")
    return bad


def check_all(base: Path | None = None) -> list[dict]:
    base = base or paths.RESULTS
    fs, entries, where = list(files(base)), {}, {}
    for f in fs:
        e = read_json(f)
        entries[f.stem] = e if isinstance(e, dict) else {}
        where[f.stem] = where.get(f.stem, 0) + 1
    out, pictures = [], has_pictures(entries.values())
    for f in fs:
        bad = check(f, entries, where, pictures)
        out.append({"what": "result", "id": f.stem, "ok": not bad, "problems": bad, "note": ""})
    for d in sorted(p for p in base.glob("*") if p.is_dir() and p.name not in AREAS and not p.name.startswith(".")):
        out.append({"what": "result", "id": d.name, "ok": False, "problems": [f"there is no area called {d.name}"], "note": ""})
    return out


