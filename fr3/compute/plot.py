"""Chart from out/fr3/compute/results.json. Needs matplotlib (not in .venv): ~/miniforge3/bin/python fr3/compute/plot.py"""
import json, pathlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = pathlib.Path(__file__).resolve().parents[2] / "out/fr3/compute"; R = json.load(open(OUT / "results.json"))
BG, INK = "#f6f0e2", "#173f2e"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK, "figure.facecolor": BG, "axes.facecolor": BG, "font.family": "Helvetica Neue"})
CASES = ["Python sleep", "Python sleep+spin", "C sleep", "C sleep+spin", "Python real-time sleep", "C real-time sleep"]
fig, axs = plt.subplots(1, 4, figsize=(14, 5), sharey=True, sharex=True)
for ax, hz in zip(axs, (125, 250, 500, 1000)):
    for i, case in enumerate(CASES):
        for cond, dy, filled in (("idle", -.17, False), ("load", .17, True)):
            r = next(r for r in R["rows"] if (r["hz"], r["case"], r["cond"]) == (hz, case, cond))
            y, f = i + dy, (lambda v: max(v, 1) / 1e3)
            ax.plot([f(r["p50"]), f(r["max"])], [y, y], color=INK, lw=1.2, alpha=.45, zorder=1)
            ax.scatter(f(r["p99_9"]), y, s=48, zorder=3, facecolor=INK if filled else BG, edgecolor=INK, lw=1.6)
            ax.plot([f(r["max"])] * 2, [y - .12, y + .12], color=INK, lw=2, zorder=2)
            if r["missed"]: ax.text(260, y, f"{r['missed']} lost", fontsize=8.5, va="center", color=INK)
    ax.axvline(1e3 / hz, color=INK, lw=1.4, ls=(0, (4, 3))); ax.text(1e3 / hz, -0.85, f" {1000/hz:g} ms period", fontsize=8.5, ha="left", va="center")
    ax.set_xscale("log"); ax.set_xlim(.0008, 3000); ax.set_title(f"{hz} Hz", loc="left", fontweight="bold")
    ax.set_xticks([.001, .01, .1, 1, 10, 100], ["1 µs", "10", "100", "1 ms", "10", "100"]); ax.tick_params(length=0); ax.grid(axis="x", color=INK, alpha=.1)
    [ax.spines[s].set_visible(False) for s in ("top", "right", "left")]
axs[0].set_yticks(range(len(CASES)), CASES); axs[0].set_ylim(len(CASES) - .5, -1.1)
fig.suptitle("Asking macOS for real-time scheduling took the MacBook from hundreds of lost commands to none", x=.01, ha="left", fontweight="bold", fontsize=15)
fig.text(.01, .87, f"M2, macOS 15.6, {R['seconds']:g} s per run, real measurements.  Open dot: as found (load average 7-15).  Filled: plus rendering, physics and inference on every core (7-322, other jobs were running too).\nDot = p99.9, line = p50 to max (tick), dashed = late by a whole period, so that command is lost.", fontsize=10)
fig.supxlabel("Lateness after the ideal wake time (log scale)", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, .88)); fig.savefig(OUT / "mac_jitter.png", dpi=150)
