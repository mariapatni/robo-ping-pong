"""Draw out/fr3/balance/eval.json: how the beat and the arm's delay decide whether the ball stays on."""

from __future__ import annotations

import json
import re

from fr3.bench.plot import INK, MUTED, K, Chart, font, rows
from fr3.dash import cards, paths

from .evaluate import OUT


def colours() -> dict:
    """A policy keeps its dashboard colour."""
    hexes = dict(re.findall(r"--s(\d):\s*(#[0-9a-f]{6})", paths.THEME.read_text()))
    return {c["id"]: hexes[str(c["colour"])] for c in cards.policies() if c.get("colour")}


def main():
    e, col = json.loads((OUT / "eval.json").read_text()), colours()
    ps = e["policies"]
    c = Chart("The 50 ms beat copes best with a slow arm",
              f"Sim: share of {e['tries']} tries kept for 20 s, each in a different made-up world with pushes", "arm delay, ms",
              "tries kept, %", x=(0, 310), y=(0, 100), xticks=e["delays_ms"], yticks=[0, 25, 50, 75, 100],
              note="Trained on delays of 10 to 100 ms (shaded). The real arm's delay is not measured yet.")
    d, (L, T, R, B) = c.d, c.box
    from fr3.bench.plot import K
    d.rectangle([c.px(10) * K, T * K, c.px(100) * K, B * K], fill="#ece6d3")
    for v in (0, 25, 50, 75, 100):
        c.line([(L, c.py(v)), (R, c.py(v))], "#e2dac6", 1)
    for p, r in ps.items():
        c.plot(e["delays_ms"], [100 * x["kept"] for x in r["by_delay"]], col[p], f"every {r['beat_ms']:.0f} ms", dots=True)
    c.save(OUT / "delay.png")
    rows(OUT / "baselines.png", "Training helps most when the beat is slow", f"Sim: share of {e['tries']} tries kept for 20 s, same worlds for all",
         [f"every {r['beat_ms']:.0f} ms" for r in ps.values()],
         [("Trained", INK, [100 * r["world"]["kept"] for r in ps.values()]),
          ("Best hand-written", "#c97a18", [100 * r["by_hand"]["kept"] for r in ps.values()]),
          ("Paddle held level", MUTED, [100 * r["level"]["kept"] for r in ps.values()])], "tries kept, %", xmax=100, xticks=[0, 25, 50, 75, 100])
    if (OUT / "eval-late.json").exists():
        late(col)


def late(col):
    """out/fr3/balance/eval-late.json: Balance 1 and 2 with a slow arm, and the hand-written predictor."""
    e = json.loads((OUT / "eval-late.json").read_text())
    rs, ds = e["rows"], e["delays_ms"]
    c = Chart("Balance 2 holds on longer when the arm is slow",
              f"Sim: share of {e['tries']} tries kept for 20 s, gentle pushes, in Balance 2's worlds", "arm delay, ms",
              "tries kept, %", x=(40, 330), y=(0, 100), xticks=ds, yticks=[0, 25, 50, 75, 100],
              note="Solid: Balance 2, told the delay. Dashed: Balance 1. The real arm's delay is not measured yet.")
    for v in (0, 25, 50, 75, 100):
        c.line([(c.box[0], c.py(v)), (c.box[2], c.py(v))], "#e2dac6", 1)
    for ms in (50, 100, 200):
        one, two = rs[f"fr3-balance-{ms}ms"], rs[f"fr3-balance2-{ms}ms"]
        c.plot(ds, [100 * x["kept"] for x in one["gentle"]], col[f"fr3-balance-{ms}ms"], dash=True)
        c.plot(ds, [100 * x["kept"] for x in two["gentle"]], col[f"fr3-balance2-{ms}ms"], f"every {ms} ms", dots=True)
    c.legend([(f"Balance {v}, every {ms} ms", col[f"fr3-balance{'2' if v == 2 else ''}-{ms}ms"]) for v in (2, 1) for ms in (50, 100, 200)],
             y=c.py(38))
    c.save(OUT / "late.png")
    at, beats = ds.index(280.0), (50, 100, 200)
    who = [("Balance 2, told the delay", INK, "fr3-balance2-{}ms"), ("Hand-written predictor, told it", "#c97a18", "predictor-{}ms"),
           ("Balance 1", MUTED, "fr3-balance-{}ms")]
    c = Chart("At 280 ms the hand-written predictor matches or beats Balance 2",
              f"Sim: share of {e['tries']} tries kept for 20 s, arm 280 ms late, gentle pushes, same worlds for all", "tries kept, %", "",
              h=200 + 3 * 92, x=(0, 100), y=(0, 1), yticks=[], left=200, right=60, xticks=[0, 25, 50, 75, 100])
    L, T, R, B = c.box
    x = L
    for n, k, _ in who:  # one row of keys under the subtitle
        c.dot(x, T - 12, k)
        c.text(x + 11, T - 12, n, 13, anchor="lm")
        x += 34 + c.d.textlength(n, font=font(13)) / K
    for i, ms in enumerate(beats):
        top = T + i * (B - T) / 3
        c.text(L - 14, top + (B - T) / 6, f"every {ms} ms", 13, anchor="rm")
        for j, (_, k, pid) in enumerate(who):
            y, v = top + (j + 0.75) * (B - T) / 12, 100 * rs[pid.format(ms)]["gentle"][at]["kept"]
            c.line([(L, y), (R, y)], "#e2dac6", 1)
            c.dot(c.px(v), y, k, 5.5)
            c.text(c.px(v) + 12, y, f"{v:.0f}", 12, anchor="lm")
    c.save(OUT / "late-predictor.png")

if __name__ == "__main__":
    main()
