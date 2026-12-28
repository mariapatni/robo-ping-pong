"""The shortest exposure at which each camera still reads both paddle tags, everywhere the calibration put them.

    .venv/bin/python -m fr3.cams.exposure_study predict out/fr3/cams/calib/<run>-stereo   # offline, no camera, no arm
    .venv/bin/python -m fr3.cams.exposure_study ladder  out/fr3/cams/calib/<run>-stereo   # what a ladder run saw
    .venv/bin/python -m fr3.cams.exposure_study sweep    # real: arm holds poses, each camera steps the whole ladder

Why: the ball is followed at the same exposure, and smear is exposure x speed (3 m/s: 5 ms -> 15 mm, 1 ms -> 3 mm).
The tag's black and white edges are the test; the user's working assumption is that an orange ball on the paddle is
seen whenever its tag is (unproven: the ball's colour contrast on red rubber is smaller than black on white).

predict   Every saved picture of a calibration run was taken at one known exposure E0 (and gain). A darker exposure E is
          made from it: to linear light (gamma GAMMA), times E/E0, sensor noise added (shot + read, NOISE), back to
          8 bits. The tag reader (fr3.cams.calibrate.find_markers, the calibration's own) is run on each. Per picture
          and tag: the shortest E on the ladder that still reads it. Per camera: the worst picture decides
          ("readable everywhere"), and both tags must pass (tag 8 at wrist 0, tag 9 after the 180 turn).
ladder    A run made with the exposure ladder (fr3.cams.exposure.Ladder) saved a real picture at every step it tried
          (ladder/<pose>_<camera>_e<E>_<tag|none>.jpg): real answers at real exposures, the check on `predict`.
sweep     The ground truth: the arm holds each of a few poses spread over each camera's picture; at each, every
          exposure on the ladder, both cameras, wrist 0 (tag 8) then wrist 180 (tag 9). Moves the arm: --go --confirm.
Writes out/fr3/cams/exposure/study/<name>.json.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np

from .exposure import LADDER

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out" / "fr3" / "cams" / "exposure" / "study"
GAMMA = 2.2              # assumed encoding of the ELP's 8-bit output (the ladder pictures check it)
NOISE = (1.0, 0.06)      # 8-bit DN at full scale: read noise sigma, shot-noise factor (sigma^2 = a^2 + b * signal)
FINE = tuple(int(x) for x in np.geomspace(20, 1000, 30))  # a finer ladder for predicting, uvcctl units (~12.5 us)


def darker(img: np.ndarray, ratio: float, rng, noise=NOISE) -> np.ndarray:
    """The same scene at `ratio` times the exposure (ratio <= 1), as the camera would have written it."""
    lin = (img.astype(np.float32) / 255.0) ** GAMMA * ratio
    sig = 255.0 * lin ** (1 / GAMMA)
    a, b = noise
    sd = np.sqrt(a * a + b * np.maximum(sig, 0))
    out = sig + rng.normal(0, 1, sig.shape).astype(np.float32) * sd
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def reads(img) -> set[int]:
    from .calibrate import find_markers
    return set(find_markers(img).keys())


def predict(run: Path, e0: int, ladder=FINE, seed=0, noise=NOISE, every=1) -> dict:
    """{picture: {tag: shortest exposure that still reads it}} for a run's pictures taken at exposure e0."""
    rng = np.random.default_rng(seed)
    views = [json.loads(x) for x in (run / "views.jsonl").read_text().splitlines()]
    rows = []
    for v in views[::every]:
        img = cv2.imread(str(run / v["file"]))
        if img is None:
            continue
        truth = {int(t) for t in v.get("tags_raw", {})}
        side = {int(t): float(np.mean(np.linalg.norm(np.diff(np.r_[c, c[:1]], axis=0), axis=1))) for t, c in v.get("tags_raw", {}).items()}
        mins = {}
        for t in truth:
            lo = None
            for e in sorted((x for x in ladder if x <= e0), reverse=True):  # darker and darker until it is lost
                if t in reads(darker(img, e / e0, rng, noise)):
                    lo = e
                else:
                    break
            mins[t] = lo if lo is not None else e0
        rows.append({"file": v["file"], "camera": v["camera"], "pose": v["pose"], "tags": sorted(truth),
                     "side_px": side, "min_exposure": mins,
                     "centre_px": np.mean(np.array(next(iter(v["tags_raw"].values()))), 0).round(1).tolist()})
    return summarise(rows, e0)


def summarise(rows, e0) -> dict:
    cams = {}
    for lab in sorted({r["camera"] for r in rows}):
        mine = [r for r in rows if r["camera"] == lab]
        per_tag = {}
        for t in (8, 9):
            vals = [r["min_exposure"][t] for r in mine if t in r["min_exposure"]]
            if vals:
                per_tag[str(t)] = {"pictures": len(vals), "worst": int(max(vals)), "median": float(np.median(vals)),
                                   "p90": float(np.percentile(vals, 90))}
        worst = max((v["worst"] for v in per_tag.values()), default=None)
        cams[lab] = {"per_tag": per_tag, "readable_everywhere": worst,
                     "readable_everywhere_ms": None if worst is None else round(worst * 0.0125, 2)}
    return {"e0": e0, "gamma": GAMMA, "noise": NOISE, "cameras": cams,
            "rows": [{**r, "min_exposure": {str(k): v for k, v in r["min_exposure"].items()}} for r in rows]}


LADDER_FILE = re.compile(r"(p\d+-w\d+)_(elp-[ab])_e(\d+)_(tag|none)\.jpg$")


def ladder_truth(run: Path) -> dict:
    """{camera: {pose: {exposure: read?}}} from a ladder run's saved steps."""
    out = {}
    for f in sorted(glob.glob(str(run / "ladder" / "*.jpg"))):
        m = LADDER_FILE.search(f)
        if m:
            pose, lab, e, seen = m.groups()
            out.setdefault(lab, {}).setdefault(pose, {})[int(e)] = seen == "tag"
    return out


def check_against_ladder(run: Path, seed=0, noise=NOISE) -> dict:
    """At every ladder pose where the tag was read at E1: from that real picture, predict the shortest E, and compare
    with what the real camera did at the steps below E1 (read or not)."""
    rng = np.random.default_rng(seed)
    truth, rows = ladder_truth(run), []
    for lab, poses in truth.items():
        for pose, steps in poses.items():
            seen = sorted(e for e, ok in steps.items() if ok)
            if not seen:
                continue
            e1 = seen[0]
            img = cv2.imread(str(run / "ladder" / f"{pose}_{lab}_e{e1}_tag.jpg"))
            for e, ok in sorted(steps.items()):
                if e >= e1:
                    continue
                said = bool(reads(darker(img, e / e1, rng, noise)))
                rows.append({"camera": lab, "pose": pose, "from": e1, "exposure": e, "real": ok, "predicted": said})
    agree = sum(r["real"] == r["predicted"] for r in rows)
    return {"rows": rows, "agree": agree, "of": len(rows)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("predict", "ladder", "sweep"))
    ap.add_argument("run", nargs="?")
    ap.add_argument("--e0", type=int, default=800, help="exposure the run's pictures were taken at (uvcctl units)")
    ap.add_argument("--every", type=int, default=1)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.what == "predict":
        run = Path(a.run)
        res = predict(run, a.e0, every=a.every)
        res["run"], res["made"] = run.name, time.strftime("%Y-%m-%d %H:%M:%S")
        (OUT / f"predict-{run.name}.json").write_text(json.dumps(res, indent=1))
        for lab, c in res["cameras"].items():
            print(lab, "readable everywhere from", c["readable_everywhere"], f"({c['readable_everywhere_ms']} ms);",
                  {t: (v["worst"], v["median"]) for t, v in c["per_tag"].items()})
    elif a.what == "ladder":
        run = Path(a.run)
        res = {"truth": ladder_truth(run), "check": check_against_ladder(run), "run": run.name}
        (OUT / f"ladder-{run.name}.json").write_text(json.dumps(res, indent=1))
        print("prediction agrees with the real camera on", res["check"]["agree"], "of", res["check"]["of"], "steps")
    else:
        raise SystemExit("sweep: not written yet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
