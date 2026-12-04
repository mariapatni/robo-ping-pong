"""Run everything and write out/fr3/bench/summary.json and summary.md.

    python -m fr3.bench.all            everything, about 4 minutes
    python -m fr3.bench.all --report   rebuild the summary from the last results
"""

from __future__ import annotations

import argparse
import json
from datetime import date

import numpy as np

from fr3.sim import check
from fr3.sim import spec as S

from .common import ASSUMPTIONS, OUT, ROOT, SPEC, _plain

NAMES = ("goto", "rate", "bandwidth", "instant", "mount")


def reconcile():
    """Compare the numbers used here with fr3/docs/specs.json, if the specs agent has written it."""
    p = ROOT / "fr3" / "docs" / "specs.json"
    if not p.exists():
        return {"available": False}
    sp = json.loads(p.read_text())
    get = lambda *ks: (lambda d: d.get("value") if isinstance(d, dict) else d)(
        __import__("functools").reduce(lambda a, k: (a or {}).get(k) if isinstance(a, dict) else None, ks, sp))
    rows, pairs = [], [
        ("soft limit lower, rad", S.SOFT_LOWER, get("joints", "soft_limit", "lower")),
        ("soft limit upper, rad", S.SOFT_UPPER, get("joints", "soft_limit", "upper")),
        ("max joint speed, rad/s", S.VMAX, get("joints", "max_speed")),
        ("peak torque, N m", S.TORQUE, get("joints", "max_torque")),
        ("acceleration, rad/s2", np.full(6, S.LOAD_CURVE_ACC), get("joints", "acceleration")),
        ("DH a, m", S.DH_A, get("dh", "a")), ("DH d, m", S.DH_D, get("dh", "d")), ("DH alpha, rad", S.DH_ALPHA, get("dh", "alpha")),
        ("link mass, kg", S.MASS, get("links", "mass")),
    ]
    for name, ours, theirs in pairs:
        ok = theirs is not None and np.allclose(np.asarray(theirs, float), ours, rtol=1e-3, atol=1e-5)
        rows.append(dict(item=name, agree=bool(ok), ours=ours, specs_json=theirs))
    return {"available": True, "rows": rows, "disagree": [r["item"] for r in rows if not r["agree"]]}


def _f(v, n=0):
    return "-" if v is None else f"{v:.{n}f}"


def report():
    R = {n: json.loads((OUT / n / "summary.json").read_text()) for n in NAMES}
    chk = json.loads(check.OUT.read_text())
    rec = reconcile()
    G, B, I, K = R["goto"], R["bandwidth"], R["instant"], R["rate"]
    ms = lambda v: _f(None if v is None else 1e3 * v)
    med = lambda d, k: float(np.median([I["joint_moves_s"][j][d][k] for j in S.JOINTS]))
    L = ["# FAIRINO FR3 benchmark", "",
         f"{date.today().isoformat()}. Simulation only, no real robot. Labels: **spec** = published by FAIRINO, "
         "**model** = computed from the MuJoCo model, **assumption** = a guess whose effect is shown.", "",
         "## What the answer is", ""]
    L += [f"- **{n}**: {R[n]['answer']}" for n in NAMES]
    L += ["", "## Where the numbers come from", "", "| Input | Value | Label |", "|---|---|---|"]
    L += [f"| {k} | {v['value']} | spec, [source]({v['url']}) |" for k, v in SPEC.items()]
    L += [f"| {k} | {v} | {'mixed' if k == 'acceleration' else 'real' if 'real:' in str(v) else 'assumption'} |" for k, v in ASSUMPTIONS.items()]
    L += ["", "## Model check (model vs spec)", "", "| Check | Result |", "|---|---|",
          f"| Flange position vs published DH, worst of 2000 poses | {chk['fk']['max_mm']:.1e} mm |",
          f"| Reach | {chk['reach_mm']['model']:.0f} mm (spec {chk['reach_mm']['spec']:.0f}) |",
          f"| Mass | {chk['mass_kg']['model_arm']:.2f} kg (spec about {chk['mass_kg']['spec']:.0f}); {chk['mass_kg']['missing']:.2f} kg unexplained |",
          f"| Worst holding torque with 3 kg, j1..j6 | {chk['gravity_torque_nm']['with_3kg']} N m |",
          f"| Torque needed for 3 kg at 360°/s² (floor) | {chk['torque_floor_nm']['value']} N m |",
          f"| Braking implied by published stops, j1..j6 | {chk['braking_evidence']['decel_deg_s2']} °/s² at full stretch, max payload |",
          f"| The same torque at home with the paddle | {chk['braking_evidence']['same_torque_at_home_deg_s2']} °/s² |",
          f"| Torque assumed | {chk['torque_assumed_nm']} N m |",
          f"| Contacts at home; drift after 10 s | {chk['initial_contacts']}; {chk['stability_10s']['joint_drift_deg']:.1e}° |",
          f"| Speed of the scene on this Mac | {chk['realtime_factor']:.0f}x real time |"]
    L += ["", "## goto (model; servo and latency assumed)", "",
          "| Move | Settle 360°/s², s | Settle 1000°/s², s | Overshoot, ° | Final error, ° | Peak speed 360 / 1000, °/s |",
          "|---|---|---|---|---|---|"]
    for a, b in zip(G["acc_360"], G["acc_1000"]):
        L.append(f"| {a['name']}° | {a['settle_s']:.3f} | {b['settle_s']:.3f} | {max(a['overshoot_deg'], b['overshoot_deg']):.3f} | "
                 f"{max(a['steady_error_deg'], b['steady_error_deg']):.4f} | {a['peak_speed_deg_s']:.0f} / {b['peak_speed_deg_s']:.0f} |")
    L += ["", "## rate (model for tracking; this Mac, measured, for the loop)", "",
          "| Period, ms | Lag ramp, ms | Shape error ramp / hold, ° | Sim speed | Loop wake late p99, sleep / spin, ms | Send cost p50, µs |",
          "|---|---|---|---|---|---|"]
    n = len(K["ramp"])
    for i, (a, h) in enumerate(zip(K["ramp"], K["hold"])):
        s0, s1 = K["mac_loop"][i], K["mac_loop"][n + i]
        L.append(f"| {a['period_ms']:g} | {a['lag_ms']:.0f} | {a['shape_rmse_deg']:.3f} / {h['shape_rmse_deg']:.3f} | {a['sim_x_realtime']:.0f}x | "
                 f"{s0['wake_late_us']['p99'] / 1e3:.1f} / {s1['wake_late_us']['p99'] / 1e3:.1f} | {s0['send_cost_us']['p50']:.0f} |")
    L.append(f"\nMac load average was {K['mac']['load_average'][0]:.1f} on {K['mac']['cpus']} cores, so the loop numbers are pessimistic.")
    L += ["", "## bandwidth (model; median over joints)", "", "| Acceleration limit, wiggle | −3 dB, Hz | −90°, Hz | What binds |", "|---|---|---|---|"]
    nm = {"360": "360°/s² (spec point)", "1000": "1000°/s² (assumption)", "open": "none, torque only"}
    for k, v in B["median_over_joints"].items():
        acc, amp = k[3:].split("_amp")
        L.append(f"| {nm[acc]}, {amp}° | {_f(v['f_3db_hz'], 1)} | {_f(v['f_90deg_hz'], 1)} | {', '.join(v['binds'])} |")
    L += ["", "| Assumed latency, ms | 0 | 8 | 16 | 32 | 60 | 160 | 280 |", "|---|---|---|---|---|---|---|---|"]
    for an, lab in (("1000", "1000°/s²"), ("open", "no acceleration limit")):
        L.append(f"| −90° frequency, 1°, {lab}, Hz | " + " | ".join(_f(v, 1) for v in B["latency_median_f90_hz"][an].values()) + " |")
    L += ["", "| Assumed servo loop, Hz (j2, 1°, no acceleration limit) | −3 dB, Hz | −90°, Hz |", "|---|---|---|"]
    L += [f"| {k} | {_f(v['j2']['f_3db_hz'], 1)} | {_f(v['j2']['f_90deg_hz'], 1)} |" for k, v in B["servo_hz_j2_no_accel_limit"].items()]
    L += ["", "## instant (model with assumed torque; milliseconds, median over joints)", "",
          "| Move | 180°/s bound (spec) | Instant, torque 0.75x / 1x / 1.5x / URDF, with 180°/s | Servoed 1000 | Servoed 360 |", "|---|---|---|---|---|"]
    tq = ("0.75x", "1x", "1.5x", "URDF 150/28")
    for d in ("1", "5", "20", "90"):
        L.append(f"| {d}° | {ms(med(d, 'velocity bound'))} | " + " / ".join(ms(med(d, f'torque {t} + 180deg/s')) for t in tq) +
                 f" | {ms(med(d, 'servoed 1000'))} | {ms(med(d, 'servoed 360'))} |")
    L += ["", "| Paddle move, blade level | 180°/s bound | Instant | Servoed 1000 | Servoed 360 |", "|---|---|---|---|---|"]
    for k, v in I["paddle_moves_s"].items():
        L.append(f"| {k} | {ms(v['velocity bound'])} | {ms(v['torque 1x + 180deg/s'])} | {ms(v['servoed 1000'])} | {ms(v['servoed 360'])} |")
    L += ["", "| Latency, ms (1000°/s², blade level) | 0 | 8 | 16 | 32 | 60 | 160 | 280 |", "|---|---|---|---|---|---|---|---|"]
    L += [f"| {k}, ms | " + " | ".join(ms(v) for v in d.values()) + " |" for k, d in I["latency_sensitivity_s"].items()]
    P = I["paddle_speed"]
    L += ["", f"Paddle speed, joints at 180°/s (model from spec): best pose {P['best_found_m_s']:.1f} m/s, at home {P['at_home_m_s']:.1f} m/s if the blade "
          f"may rotate, but only {P['home_straight_line_m_s']['x']:.2f} / {P['home_straight_line_m_s']['y']:.2f} / {P['home_straight_line_m_s']['z']:.2f} m/s "
          "in a straight line along x / y / z with the blade kept level. The datasheet's typical TCP speed is 1 m/s (spec); whether ServoJ enforces it is unknown."]
    N = R["mount"]
    L += ["", "## mount (model; table mass, leg circle and height are assumptions)", "",
          "| What the arm does, worst pose | Tilting moment, N m | Side force, N | Vertical push, N | Worst bolt pull, 4 / 3 bolts, N | Tips a 25 kg, 0.36 m table? |",
          "|---|---|---|---|---|---|"]
    for k, v in N["cases"].items():
        x = v["tip_ratio"]["25 kg, 0.36 m"]
        L.append(f"| {k} | {v['tilt_moment_nm']:.0f} | {v['side_force_n']:.0f} | {v['vertical_force_n'][0]:.0f} to {v['vertical_force_n'][1]:.0f} | "
                 f"{v['bolt_pull_4_n']:.0f} / {v['bolt_pull_3_n']:.0f} | {'yes' if x >= 1 else 'no'} ({x:.2f}) |")
    for k, v in N["simulated_goto"].items():
        x = v["tip_ratio"]["25 kg, 0.36 m"]
        L.append(f"| goto moves simulated at {k} deg/s2, from home and from flat sideways poses | {v['tilt_moment_nm']:.0f} | {v['side_force_n']:.0f} | "
                 f"{v['vertical_force_n'][0]:.0f} to {v['vertical_force_n'][1]:.0f} | {v['bolt_pull_4_n']:.0f} / - | {'yes' if x >= 1 else 'no'} ({x:.2f}) |")
    T = N["tipping_acceleration_deg_s2"]
    L += ["", "Tipping acceleration, °/s² (0 = already tips at that speed):", "",
          "| Table, leg circle | All six from rest | One joint from rest | Braking one joint from 180°/s | Braking all six |", "|---|---|---|---|---|"]
    for k in T["one joint, from rest"]:
        L.append(f"| {k} | " + " | ".join("over 6000" if T[c][k] is None else f"{T[c][k]:.0f}" for c in (
            "all joints, from rest", "one joint, from rest", "one joint, at 180 deg/s", "all joints, at 180 deg/s")) + " |")
    L += ["", "## Agreement with fr3/docs/specs.json", ""]
    if not rec["available"]:
        L.append("Not written yet.")
    else:
        L.append("All compared values agree." if not rec["disagree"] else "")
        for r in rec["rows"]:
            if not r["agree"]:
                L.append(f"- {r['item']}: here {np.round(r['ours'], 4).tolist()}, specs.json {r['specs_json']}")
    L += ["", "## Not verified", "",
          "Latency above all: 8 ms is optimistic and the only figure found (fr3/docs/comms.md: one FR5 owner, through ROS 2) is 160 to 280 ms. "
          "Servo bandwidth, rotor inertia, peak torque and true acceleration limit are guesses until the arm is measured. "
          "Joint flex, stiction, backlash and the controller's own smoothing or over-speed faults are not modelled.", ""]
    (OUT / "summary.md").write_text("\n".join(L))
    (OUT / "summary.json").write_text(json.dumps(_plain(dict(
        robot="fr3", real_robot_used=False, date=date.today().isoformat(), answers={n: R[n]["answer"] for n in NAMES},
        assumptions=ASSUMPTIONS, spec=SPEC, model_check=chk, reconcile=rec, results=R)), indent=1) + "\n")
    print(f"wrote {OUT / 'summary.md'}\nwrote {OUT / 'summary.json'}")
    print("disagreements with specs.json:", rec.get("disagree"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if not a.report:
        from . import bandwidth, goto, instant, mount, rate, render
        check.run()
        for mod in (goto, rate, bandwidth, instant, mount):
            print(f"== {mod.__name__}")
            mod.main([])
        render.stills()
        render.clip()
    report()


if __name__ == "__main__":
    main()
