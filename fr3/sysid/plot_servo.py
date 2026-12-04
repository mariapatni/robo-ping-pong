"""Chart for a step C recording. Needs matplotlib (not in .venv):
    PYTHONPATH=. ~/miniforge3/bin/python fr3/sysid/plot_servo.py out/fr3/sysid/servo-<time>.npz
Writes servo.png next to the recording."""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from fr3.sysid import analyse_servo as A  # noqa: E402

path = Path(sys.argv[1])
rows = json.loads(path.with_name(path.stem + "-fit.json").read_text())
d, cols = A.load(path)
BG, INK, NEW, OLD = "#f6f0e2", "#173f2e", "#c2571a", "#7a8f86"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.edgecolor": INK, "figure.facecolor": BG, "axes.facecolor": BG, "font.family": "Helvetica Neue"})
fig, axs = plt.subplots(1, 3, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.1, 1.3, 1]})

r = next(r for r in rows if r["joint"] == 2)
t, cmd, tgt, q, _ = A.joint_series(d, cols, 2)
new = A.simulate_lag(cmd, r["fit_delay_ms"] / 1e3, r["fit_tau_ms"] / 1e3)
old = A.simulate(cmd, 0.008, 2 * np.pi * 20.0, 1.0)
for ax, (a, b), title in ((axs[0], (2.9, 3.5), "One 2° step, joint 2"), (axs[1], (26.5, 29.0), "Fast end of the wiggle (about 2 Hz), joint 2")):
    m = (t > a) & (t < b)
    tt = (t[m] - a) * 1e3
    ax.plot(tt, cmd[m], color=INK, lw=1.2, ls=(0, (4, 3)), label="sent")
    ax.plot(tt, old[m], color=OLD, lw=2, label="sim today (8 ms, 20 Hz)")
    ax.plot(tt, q[m], color=INK, lw=4, label="real arm")
    ax.plot(tt, new[m], color=NEW, lw=1.8, label="new model")
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel("ms")
    ax.set_ylabel("degrees from the pose")
axs[0].legend(frameon=False, fontsize=9.5, loc="lower right")
ax = axs[2]
j = np.array([x["joint"] for x in rows])
ax.bar(j - .18, [x["sim_today_rms_deg"] for x in rows], .36, color=OLD, label="sim today")
ax.bar(j + .18, [x["test_rms_deg"] for x in rows], .36, color=NEW, label="new model")
ax.axhline(0.5, color=INK, lw=1.2, ls=(0, (4, 3)))
ax.text(.6, .51, "pass mark 0.5°", fontsize=9, va="bottom")
ax.set_xticks(j, [f"J{x}" for x in j])
ax.set_title("Error on the wiggle (the fit never saw it)", loc="left", fontweight="bold")
ax.set_ylabel("RMS error while moving, degrees")
ax.legend(frameon=False, fontsize=9.5)
for a in axs:
    a.tick_params(length=0)
    [a.spines[s].set_visible(False) for s in ("top", "right")]
dl = np.mean([x["fit_delay_ms"] for x in rows])
tau = np.mean([x["fit_tau_ms"] for x in rows])
fig.suptitle(f"Every joint answers the same way: {dl:.0f} ms of pure delay, then a smooth lag of {tau:.0f} ms", x=.01, ha="left", fontweight="bold", fontsize=15)
fig.text(.01, .875, "Real FR3, bare flange, 2026-12-03, at the halfway pose. Fitted on three 2° steps per joint, tested on a 0.2-2 Hz wiggle. "
         "No overshoot on any joint: it behaves like a filter, not a spring.", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, .87))
fig.savefig(path.with_name("servo.png"), dpi=150)
print(path.with_name("servo.png"))
