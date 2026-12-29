"""Chart for eval-measured.json. Needs matplotlib (not in .venv):
    ~/miniforge3/bin/python fr3/balance/plot_measured.py"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "out/fr3/balance"
d = json.load(open(OUT / "eval-measured.json"))
BG, INK, NEW, OLD, MID = "#f6f0e2", "#173f2e", "#c2571a", "#7a8f86", "#d9a37f"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.edgecolor": INK, "figure.facecolor": BG, "axes.facecolor": BG, "font.family": "Helvetica Neue"})
name = lambda k: (("Balance 2" if "balance2" in k else "Balance 1" if "balance" in k else "Predictor") + f"\n{k.split('-')[-1]}")
order = sorted(d["rows"], key=lambda k: (d["rows"][k]["beat_ms"], k))
x = np.arange(len(order))
fig, ax = plt.subplots(figsize=(14, 5))
for off, key, col, lab in ((-.27, "trained", OLD, "the arm it trained on"), (0, "measured", NEW, "our measured arm"),
                           (.27, "as_delay", MID, "same total, as a plain delay")):
    ax.bar(x + off, [100 * d["rows"][k][key]["kept"] for k in order], .26, color=col, label=lab)
ax.set_xticks(x, [name(k) for k in order], fontsize=9.5)
ax.set_ylabel("Ball kept for 20 s, % of 96 tries")
ax.set_ylim(0, 105)
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=10)
ax.tick_params(length=0)
[ax.spines[s].set_visible(False) for s in ("top", "right")]
fig.suptitle("On an arm like ours, every 50 and 100 ms brain keeps the ball 96-100% of the time", x=.01, ha="left", fontweight="bold", fontsize=15)
fig.text(.01, .885, f"Sim, gentle pushes. Measured arm: {d['delay_ms']:.0f} ms delay + {d['smooth_ms']:.0f} ms smoothing. Camera delay still a guess (10-80 ms). "
         "The smoothing barely matters, and a plain delay of the same total is a fair stand-in for training.", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, .87))
fig.savefig(OUT / "measured.png", dpi=150)
print(OUT / "measured.png")
