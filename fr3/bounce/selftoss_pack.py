"""Freeze the self-tossing bouncer: core.py + selftoss.py -> fr3/policies/<id>/deploy.py, its numbers -> weights.npz.

    .venv/bin/python -m fr3.bounce.selftoss_pack --id fr3-bounce10 --settings tuned.npz   # refuses to change one that ran on the real arm
    .venv/bin/python -m fr3.bounce.safety fr3-bounce10       # then the keep-out gate, for the deploy.py it has now
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from fr3.dash import paths

PID = "fr3-bounce10"
NIGHT = paths.ROOT / "out" / "fr3" / "bounce" / "overnight"
HERE = Path(__file__).parent


def source() -> str:
    core = (HERE / "core.py").read_text()
    assert core.count("\nG_LEARN = True") == 1
    core = core.replace("\nG_LEARN = True", "\nG_LEARN = False")  # the planner's own drift sum does that job
    toss = (HERE / "selftoss.py").read_text()
    join = ("\n\n# ==== the self-tossing bouncer (fr3/bounce/selftoss.py), frozen with the controller above ====\n"
            "import types as _t0\n\ncore = _t0.SimpleNamespace(**{k: v for k, v in globals().items() if not k.startswith('__')})\n\n")
    return core + join + toss


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", default=PID)
    ap.add_argument("--settings", type=Path, help="npz with par and the tuned settings (selftoss.SETTINGS)")
    a = ap.parse_args(argv)
    d = paths.POLICIES / a.id
    runs = d / "runs.jsonl"
    if runs.exists() and '"target": "real"' in runs.read_text():
        raise SystemExit(f"{a.id} has run on the real arm: freeze the new one under a new id")
    d.mkdir(parents=True, exist_ok=True)
    (d / "deploy.py").write_text(source())
    z = np.load(NIGHT / "strokes2.npz")
    tuned = {k if k == "par" else f"set_{k}": v for k, v in np.load(a.settings).items()} if a.settings else {"par": np.load(NIGHT / "final-params.npy")}
    np.savez(d / "weights.npz", **tuned, C=z["C"], K=z["K"], hz=z["hz"])
    print("froze", d.relative_to(paths.ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
