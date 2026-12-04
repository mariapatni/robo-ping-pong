"""How much weight must the coffee table carry so the arm cannot tip it?

    python -m fr3.bench.ballast

Uses fr3.bench.mount's moves and base loads. Table 4.5 kg (user: at most 10 lb), four legs. The leg
circle is a guess, so three are tried. Ratio = overturning / holding: 1.0 lifts a foot, 0.67 keeps a
1.5x margin. Where the weight sits does not matter for tipping as long as it is symmetric and cannot
slide; only the total does.
"""
import json
from pathlib import Path

from . import mount as M

TABLE_KG, LB = 4.5, 0.4536
LBS = [0, 20, 40, 60, 80, 100, 120, 150, 200]
FEET = [0.30, 0.34, 0.38]
OUT = Path(__file__).resolve().parents[2] / "out/fr3/bench/ballast"


def main():
    M.FOOT_R, M.TABLE_MASS = FEET, [TABLE_KG + x * LB for x in LBS]
    key = lambda x, f: f"{TABLE_KG + x * LB:g} kg, {f:.2f} m"
    rows = {}
    sideways = M.SIDEWAYS
    for tucked in (False, True):
        M.SIDEWAYS = [] if tucked else sideways
        for acc in (180.0, 360.0, 1000.0):
            r = M.simulated(acc)
            rows[f"{'tucked' if tucked else 'worst'} {acc:.0f}"] = dict(
                side_force_n=r["side_force_n"], down_n=r["vertical_force_n"],
                ratio={x: {f: r["tip_ratio"][key(x, f)] for f in FEET} for x in LBS})
    M.SIDEWAYS = sideways
    c = M.worst_case(M.search(1500), 0.0, False, "one joint", masses=M.TABLE_MASS, feet=FEET)
    rows["holding still, arm out"] = dict(ratio={x: {f: c["tip_ratio"][key(x, f)] for f in FEET} for x in LBS})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(dict(
        name="ballast", kind="sim", date="2026-11-24", robot="fr3", real_robot_used=False,
        assumptions="table 4.5 kg (user estimate), 4 legs, leg circle 0.30-0.38 m guessed, 0.42 m tall, rigid, no sliding",
        question="How much weight stops the table tipping?",
        answer="About 80 lb for FAIRINO's normal acceleration, 120 to 150 lb for fast play. Empty, it can tip standing still.",
        cases=rows), indent=1))
    for k, v in rows.items():
        print(k, {x: round(max(v["ratio"][x].values()), 2) for x in LBS})


if __name__ == "__main__":
    main()
