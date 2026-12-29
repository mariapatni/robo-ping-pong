"""Write the archive cards: our SO-101 runs, from their own files.

    .venv/bin/python -m fr3.dash.seed_archive

Curves come from policies/keepup/<run>/progress.csv (train/loss averaged into
at most 400 points; score is keepup/eval_mean_s where it was measured). Sizes
come from sim/keepup.py (33 in, 5 out) and scripts/train_keepup.py (64 + 64,
tanh), and were checked against the weights in best.zip. Results come from
best.json and lab/content/experiments.json.
"""

from __future__ import annotations

import csv
import shutil
import subprocess

from .paths import POLICIES, ROOT, write_json

RUNS = ROOT / "policies" / "keepup"
MAX_POINTS = 400

INPUTS = [
    {"name": "Joint angles", "size": 5, "unit": "rad", "from": "encoders"},
    {"name": "Joint targets", "size": 5, "unit": "rad", "from": "last command"},
    {"name": "Joint speeds", "size": 5, "unit": "rad/s", "from": "encoders"},
    {"name": "Ball position, from the paddle", "size": 3, "unit": "m", "from": "camera"},
    {"name": "Ball velocity", "size": 3, "unit": "m/s", "from": "camera"},
    {"name": "Paddle tilt", "size": 3, "unit": "direction", "from": "encoders"},
    {"name": "Paddle, from home", "size": 3, "unit": "m", "from": "encoders"},
    {"name": "Last action", "size": 5, "unit": "fraction of top speed", "from": "policy"},
    {"name": "Time step", "size": 1, "unit": "1/30 s", "from": "clock"},
]
OUTPUTS = [{"name": "Joint target speeds", "size": 5, "unit": "fraction of top speed", "to": "arm"}]
FLOW = {
    "nodes": [
        {"id": "cam", "label": "Camera", "sub": "30 fps, in sim", "kind": "sense"},
        {"id": "enc", "label": "Encoders", "sub": "5 joints", "kind": "sense"},
        {"id": "net", "label": "Policy", "sub": "30 times a second", "kind": "think"},
        {"id": "guard", "label": "Table guard", "sub": "keeps off the table", "kind": "guard"},
        {"id": "arm", "label": "SO-101 arm", "sub": "5 joints", "kind": "act"},
    ],
    "edges": [
        {"from": "cam", "to": "net", "label": "ball"},
        {"from": "enc", "to": "net", "label": "angles"},
        {"from": "net", "to": "guard", "label": "speeds"},
        {"from": "guard", "to": "arm", "label": "safe targets"},
        {"from": "arm", "to": "enc", "label": "moves"},
    ],
}
NETWORK = [{"label": "Input", "size": 33}, {"label": "Hidden", "size": 64, "act": "tanh"},
           {"label": "Hidden", "size": 64, "act": "tanh"}, {"label": "Output", "size": 5}]
GLOSSARY = {"sim": "a physics simulation, not the real arm",
            "PPO": "a way of learning by trying, scoring and adjusting"}

CARDS = {
    "v8": dict(
        id="so101-keepup-8", name="Keep-up 8", task="keep-up", parent=None,
        one_line="Bounces a ball with the real arm's bigger, deader paddle, in sim.",
        eli5="Like bouncing a ball on a bat, but someone swapped your bat for a harder one. "
             "It practised for longer and only got worse. We stopped it early.",
        different=["Learned on the printed 150 mm paddle, not the rubber one",
                   "Sees the ball late and blurry, like the real camera",
                   "Continued from keep-up 5, which is not on this page"],
        results=[{"label": "Kept the ball up, best check (its starting point)", "value": 94.7, "unit": "s", "kind": "sim"},
                 {"label": "Kept the ball up, last check", "value": 54.6, "unit": "s", "kind": "sim"}]),
    "v9": dict(
        id="so101-keepup-9", name="Keep-up 9", task="keep-up", parent=None,
        one_line="Bounces a ball off a paddle that barely bounces, by swinging.",
        eli5="A dead paddle will not throw the ball back, so the arm has to swing. "
             "It got better for a short while, then slowly forgot. We kept the best moment.",
        different=["The paddle gives back only a quarter to half the speed",
                   "Bounces lower: 12 to 30 cm instead of 20 to 35",
                   "Started again from keep-up 5 and learned more slowly"],
        results=[{"label": "Kept the ball up, best check", "value": 172.7, "unit": "s", "kind": "sim"},
                 {"label": "Lasted the full 5 minutes", "value": 20.8, "unit": "%", "kind": "sim"}]),
    "v10": dict(
        id="so101-keepup-10", name="Keep-up 10", task="keep-up", parent="so101-keepup-9",
        one_line="Bounces a ball hanging on a string, in a world that keeps changing.",
        eli5="The ball hangs on a string, so you never have to fetch it. "
             "Every try, the arm and the camera behave a little differently. "
             "It carried on from where Keep-up 9 was best.",
        different=["The ball hangs on a string and starts still",
                   "Motors, camera and paddle change every try",
                   "Commands arrive late, as on the real arm"],
        results=[{"label": "Kept the ball up, best check", "value": 206.0, "unit": "s", "kind": "sim"},
                 {"label": "Lasted the full 5 minutes", "value": 43.8, "unit": "%", "kind": "sim"}]),
    "balance1": dict(
        id="so101-balance-1", name="Balance 1", task="balance", parent=None,
        one_line="Was meant to hold a ball still. It learned to hop it instead.",
        eli5="We gave points whenever the ball was above the paddle, even in the air. "
             "So it learned to bat the ball up and down. That was our mistake, not a trick worth keeping.",
        extra={"score_note": "this score could not be repeated, run again it lasted 1.3 s"},
        different=["A new task: hold the ball still, no bouncing",
                   "Learned from scratch"],
        results=[{"label": "What its own test said (could not be repeated)", "value": 231.5, "unit": "s", "kind": "sim"},
                 {"label": "Run again in sim", "value": 1.3, "unit": "s", "kind": "sim"},
                 {"label": "On the real arm, at best", "value": 0.5, "unit": "s", "kind": "real"}]),
    "balance3": dict(
        id="so101-balance-3", name="Balance 3", task="balance", parent="so101-balance-1",
        one_line="Holds a ball on the paddle, and only touching counts.",
        eli5="Now points only count while the ball touches the paddle. "
             "It either holds on for minutes or drops it at once. It never ran on the real arm.",
        different=["Points only while the ball touches the paddle",
                   "Hopping or tilting too far ends the try",
                   "Jerky moves cost ten times more"],
        results=[{"label": "Held the ball, best check", "value": 211.6, "unit": "s", "kind": "sim"},
                 {"label": "Held the ball, last check", "value": 144.7, "unit": "s", "kind": "sim"},
                 {"label": "Held the full 5 minutes, best check", "value": 45.8, "unit": "%", "kind": "sim"}]),
}


def read_curve(run: str) -> tuple[list, list, list]:
    step, loss, score = [], [], []
    with open(RUNS / run / "progress.csv", newline="") as f:
        for row in csv.DictReader(f):
            s = row.get("time/total_timesteps")
            if not s:
                continue
            step.append(float(s))
            loss.append(float(row["train/loss"]) if row.get("train/loss") else None)
            score.append(float(row["keepup/eval_mean_s"]) if row.get("keepup/eval_mean_s") else None)
    return step, loss, score


def downsample(step, loss, score, n=MAX_POINTS):
    k = -(-len(step) // n)
    rows = []
    for i in range(0, len(step), k):
        ls = [x for x in loss[i:i + k] if x is not None]
        sc = [x for x in score[i:i + k] if x is not None]
        if ls:
            rows.append((step[min(i + k // 2, len(step) - 1)], sum(ls) / len(ls), sc[-1] if sc else None))
    return rows, k


def main() -> int:
    for run, c in CARDS.items():
        step, loss, score = read_curve(run)
        rows, k = downsample(step, loss, score)
        d = POLICIES / c["id"]
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "curves.csv.tmp", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step", "loss", "score"])
            for s, l, sc in rows:
                w.writerow([int(s), f"{l:.6g}", "" if sc is None else sc])
        (d / "curves.csv.tmp").replace(d / "curves.csv")
        write_json(d / "card.json", {
            "id": c["id"], "name": c["name"], "task": c["task"], "robot": "so101", "date": "2026-10-22",
            "status": "retired", "parent": c["parent"], "sample": False,
            "one_line": c["one_line"], "eli5": c["eli5"], "different": c["different"], "glossary": GLOSSARY,
            "inputs": INPUTS, "outputs": OUTPUTS, "flow": FLOW, "network": NETWORK,
            "training": {"algo": "PPO", "steps": int(step[-1] - (step[0] if step[0] > 1e6 else 0)),
                         "loss_label": f"Training loss (each point averages {k} updates)",
                         "score_label": "Mean seconds over 48 tries in sim, stopped at 300", **c.get("extra", {})},
            "results": c["results"], "deploy": None,
        })
        body = (RUNS / run / "NOTES.md").read_text()
        body = body.split("---", 2)[2].lstrip() if body.startswith("---") else body
        (d / "notes.md").write_text(body)
    src = ROOT / "out" / "dashboard" / "videos" / "balance3_best.mp4"
    dst = POLICIES / "so101-balance-3" / "clip.mp4"
    if src.exists() and not dst.exists() and shutil.which("ffmpeg"):
        # 50 s of four recorded tries at double speed, so the whole film is kept.
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-vf", "setpts=PTS/2", "-an",
                        "-movflags", "+faststart", "-pix_fmt", "yuv420p", str(dst)], check=True)
        card = POLICIES / "so101-balance-3" / "card.json"
    from .paths import read_json
    if dst.exists():
        card = POLICIES / "so101-balance-3" / "card.json"
        write_json(card, {**read_json(card), "clip_note": "Sim, four tries, double speed"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
