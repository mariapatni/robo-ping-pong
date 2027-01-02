"""Every folder the dashboard reads or writes, in one place."""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FR3 = HERE.parent
ROOT = FR3.parent
POLICIES = FR3 / "policies"
RESULTS = FR3 / "results"
CALIBRATION = FR3 / "calibration"
TRAINING = ROOT / "out" / "fr3" / "training"
BENCH = ROOT / "out" / "fr3" / "bench"
RULES = FR3 / "RULES.md"
SCENE = FR3 / "sim" / "models" / "scene.xml"
CAMERAS = HERE / "cameras.json"
COLOURS = HERE / "colours.json"
STATIC = HERE / "static"
THEME = HERE / "theme.css"

ID_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def valid_id(s) -> bool:
    return isinstance(s, str) and len(s) <= 64 and ID_RE.fullmatch(s) is not None


def read_json(p: Path, default=None):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return default


def made_here(rec: dict) -> bool:
    """Was this real calibration made with this copy's own cameras? Its pictures (out/, never on GitHub) say so.
    The repo carries our calibrations: on anyone else's arm they would send the racket to the wrong place."""
    pics = rec.get("pictures")
    return isinstance(pics, str) and bool(pics) and (ROOT / pics).is_dir()


def write_json(p: Path, obj) -> None:
    """Write whole or not at all: a reader never sees half a file."""
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=f".{p.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, default=float, ensure_ascii=False)
            f.write("\n")
        os.chmod(tmp, 0o644)
        os.replace(tmp, p)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def inside(base: Path, *parts: str) -> Path | None:
    """base/parts, or None when it would leave `base` (.., absolute, symlink)."""
    try:
        p = base.joinpath(*parts).resolve()
        return p if p.is_relative_to(base.resolve()) else None
    except (ValueError, OSError):
        return None
