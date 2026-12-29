"""Write the first conclusions into fr3/results. Only adds: an existing file is never touched.

    .venv/bin/python -m fr3.dash.seed_results

SO-101 entries are shortened from lab/content/research.json and experiments.json
(the originals stay where they are and are cited). FR3 entries come from
fr3/docs/{specs,comms,compute}.md and out/fr3/bench. Numbers in the bench
conclusions are read from the bench files when the entry is first written.
"""

from __future__ import annotations

from . import bench, paths
from .paths import read_json, write_json

OUT: list[dict] = []
R, X = "so101/lab/content/research.json#", "so101/lab/content/experiments.json#"
STAG = "out/hw/stag_cal/20261022_003453/views.jpg"


def o(label, verdict, note=None):
    return {"label": label, "verdict": verdict, **({"note": note} if note else {})}


def add(area, rid, robot, date, title, why, *, kind, carries, status="current", options=(), picture=None, evidence=(), replaces=None):
    OUT.append({"id": rid, "area": area, "robot": robot, "date": date, "title": title, "status": status, "why": why, "kind": kind,
                "carries_over": carries, "options": list(options), "picture": picture, "evidence": list(evidence), "replaces": replaces})


def so101_policy():
    add("policy", "so101-control-30hz", "so101", "2026-10-12", "Control the arm at 30 Hz, not 50",
        "One serial wire is shared by five motors. At 1.8 m/s the ball moves 60 mm between decisions, so training varied the rate.",
        kind="guess", carries="no", status="replaced", options=[o("30 Hz", "best", "what we thought the wire could carry"), o("50 Hz", "no")],
        evidence=[R + "control-rate"])
    add("policy", "so101-pay-per-bounce", "so101", "2026-10-12", "Paying per bounce teaches a tiny dribble",
        "Points per bounce are won by many tiny fast bounces, 8 cm high. From version 3 on it is paid for seconds of good flight.",
        kind="sim", carries="yes", options=[o("Pay per bounce", "no", "an 8 cm dribble"), o("Pay per second of good flight", "best", "bounces 20 to 35 cm high")],
        evidence=[R + "per-bounce-reward", "out/keepup_v1.mp4", "out/keepup_v3.mp4"])
    add("policy", "so101-one-rate", "so101", "2026-10-13", "A policy trained at one rate fails at another",
        "Version 2 only knew 60 decisions a second. Now the time between decisions is an input and changes during training.",
        kind="sim", carries="yes", options=[o("Trained at one rate, run at 60 Hz", "ok", "58.6 bounces"), o("Same policy at 30 Hz", "no", "5.6 bounces"),
                                            o("Vary the rate in training", "best")],
        evidence=[R + "rate-specialist", "out/keepup_v2.mp4"])
    add("policy", "so101-best-early-version", "so101", "2026-10-18", "Versions 3 to 6 are about equal; version 5 leads",
        "30 random drops each, 60 s limit. Where the ball is dropped matters most: near the centre about 60% last, far out none do.",
        kind="sim", carries="no", options=[o("Version 5", "best", "70% kept up a full minute"), o("Versions 3, 4, 6", "ok", "57%"), o("Version 7", "no", "43%, its last save was a dip")],
        evidence=[R + "best-version", X + "keepup-v1-v7", "out/eval_versions/v5.txt", "out/keepup_v5.mp4"])
    add("policy", "so101-keepup8-dead-end", "so101", "2026-10-22", "More training on the real paddle made version 8 worse",
        "It started from version 5 on the bigger, deader paddle. Its best test was its very first one, so it was stopped.",
        kind="sim", carries="unknown", status="dead-end", options=[o("At the start", "best", "94.7 s of 300"), o("After 16 million steps", "no", "about 55 s")],
        evidence=[X + "keepup-v8", "so101/policies/keepup/v8/best.json"])
    add("policy", "so101-keepup9-peak", "so101", "2026-10-22", "Version 9 peaked early, then slowly forgot",
        "A paddle that barely bounces needs a swing. It learned that fast, and kept getting worse after. Keep the best save, not the last.",
        kind="sim", carries="yes", options=[o("At 22 million steps", "best", "172.7 s of 300"), o("At 34 million steps", "no", "111.9 s")],
        evidence=[X + "keepup-v9", "so101/policies/keepup/v9/best.json"])
    add("policy", "so101-wild-training", "so101", "2026-10-22", "Training in a world that keeps changing made our best",
        "Motors, delays, paddle and camera change every try, wider than measured. Version 10 is the best in sim; it was not proven on the arm.",
        kind="sim", carries="yes", options=[o("Version 10, everything varied", "best", "206 s of 300"), o("Version 9", "ok", "172.7 s, an easier world"), o("Version 8", "no", "94.7 s")],
        evidence=["so101/policies/keepup/v10/best.json", "so101/policies/keepup/v10/NOTES.md", X + "sim-flaw-ablation"])
    add("policy", "so101-balance-reward", "so101", "2026-10-22", "Paying for a ball above the paddle taught hopping",
        "It batted the ball in jerky hops: 1.3 s in sim, 0.3 to 0.5 s on the real arm. Balance 3 pays only while the ball touches.",
        kind="real", carries="yes", status="dead-end", options=[o("Pay while the ball is above", "no", "jerky hops"), o("Pay only while it touches", "best", "balance 3")],
        evidence=[X + "balance1", "so101/policies/keepup/balance3/NOTES.md"])


def so101_hardware():
    add("hardware", "so101-bus-250hz", "so101", "2026-11-13", "The motor wire carries 250 targets a second",
        "Measured on arm 2: 249.9 writes a second, none late, with decisions at 50 a second. The old 30 Hz limit was too careful.",
        kind="real", carries="no", options=[o("250 Hz targets, 50 Hz decisions", "best", "0 late"), o("30 Hz", "ok", "slower than needed")],
        evidence=["so101/docs/handoff-sim2real.md"], replaces="so101-control-30hz")
    add("hardware", "so101-5v-supply", "so101", "2026-10-18", "The weak, jammed arm was just on 5 V",
        "The motors are the 12 V kind. On about 13 V the shoulder lifts at 3 to 13% load.",
        kind="real", carries="no", options=[o("5 V", "no", "could not lift"), o("About 13 V", "best", "3 to 13% load")], evidence=[R + "weak-arm"])
    add("hardware", "so101-sim-real-lag", "so101", "2026-10-18", "Real motors lag the sim by 0.1 to 0.27 s",
        "Typical errors are 1 to 11 degrees, worst at the elbow and base. Load stays near 25%, so it is slow response, not weakness.",
        kind="real", carries="unknown", options=[o("Trust the sim's fast motors", "no", "0.1 to 0.27 s too quick"), o("Use the measured response", "best")],
        evidence=[R + "sim-real-lag", X + "mirror", "out/hw/mirror_20261018_145428/mirror.mp4"])
    add("hardware", "so101-focal-ambiguity", "so101", "2026-10-18", "Paddle sightings cannot fix both lens and camera place",
        "Fitting both from the same sightings swung between 53 and 104 degrees of view. Measure the lens on its own, then the place.",
        kind="real", carries="yes", options=[o("Lens and place together", "no", "3 to 36 cm errors"), o("Lens first, on a board", "best")],
        picture="out/hw/cam_calibration/check.jpg", evidence=[R + "focal-ambiguity"])
    add("hardware", "so101-orange-ball", "so101", "2026-10-18", "An orange ball survives changing light; a white one does not",
        "Real clips, re-lit by computer ten ways. Vividness after white balance finds orange every time and ignores the wooden table.",
        kind="sim", carries="yes", options=[o("Orange ball", "best", "found in all 10 lights"), o("White ball", "no", "15 to 57% of frames")],
        picture="out/hw/lighting/20261018_164540/sheet.jpg", evidence=[R + "white-vs-orange", X + "lighting"])
    add("hardware", "so101-ball-off-centre", "so101", "2026-10-19", "Off-centre, a ball looks up to 5% bigger",
        "A ball away from the middle of the picture looks stretched, so it seemed nearer. Using its exact outline fixes it.",
        kind="sim", carries="yes", options=[o("Simple size rule", "no", "10 to 20 mm off"), o("Exact outline", "best", "about 1 mm")], evidence=[R + "sphere-off-axis", "so101/hw/vision.py"])
    add("hardware", "so101-outline-small", "so101", "2026-10-19", "The detector reads the ball a third of a pixel small",
        "Mixed pixels at the edge make it 1% too small: 5 mm of depth at half a metre. A ball resting on the table calibrates it out.",
        kind="sim", carries="yes", options=[o("Ignore it", "no", "5 mm at half a metre"), o("Calibrate on the table", "best")], evidence=[R + "radius-bias", "so101/hw/hover_touch.py"])
    add("hardware", "so101-lens-in-stages", "so101", "2026-10-18", "Fit a complicated lens in stages, never all at once",
        "With 14 free numbers, some stand in for the picture's centre and it drifts. Adding them in stages keeps the centre right.",
        kind="sim", carries="yes", options=[o("All 14 at once", "no", "centre 25 to 74 px off"), o("In stages", "best", "1 to 2 px")],
        picture="out/hw/sim_intrinsics/20261018_193128/views.jpg", evidence=[R + "lens-degeneracy"])
    add("hardware", "so101-what-markers-miss", "so101", "2026-10-19", "Paddle markers miss two arm errors, and neither moves the paddle",
        "A base turn looks like the camera turning, and a twisted paddle looks like a wrist offset. A marker on the base would settle the first.",
        kind="sim", carries="unknown", options=[o("Paddle markers only", "ok", "two errors stay hidden"), o("Add a marker on the base", "best", "not tried")], evidence=[R + "handeye-observability", "so101/hw/handeye.py"])
    add("hardware", "so101-marker-cleanup", "so101", "2026-10-19", "Printed STag markers need the reference clean-up",
        "Overlapping circles leave slivers. Five clean-up passes remove them. A marker that reads is not always a correct one.",
        kind="real", carries="yes", options=[o("Draw and print", "no", "thin slivers"), o("Five clean-up passes", "best")],
        picture="so101/cad/out/paddle_tags_faces.png", evidence=[R + "stag-morphology", X + "prints"])
    add("hardware", "so101-colour-step", "so101", "2026-10-19", "Keep a colour step on the bed under half a layer",
        "A deeper step leaves the second colour printing over air. Reasoned from the layer height.",
        kind="guess", carries="yes", options=[o("0.08 mm on the bed face", "best"), o("0.1 mm on faces printed upward", "ok"), o("Deeper than 0.1 mm on the bed", "no", "prints over air")],
        picture="out/dashboard/prints/paddle_inlay.jpg", evidence=[R + "bed-relief"])
    add("hardware", "so101-marker-edge", "so101", "2026-10-19", "Throw away views where the marker's edge is doubtful",
        "About 1 in 30 views reads a corner wrong: black on black, or cut by the picture's edge. Both kinds are rejected before refitting.",
        kind="sim", carries="yes", options=[o("Keep every view", "no", "1 in 30 is wrong"), o("Reject edges and outliers", "best", "12 px margin, 3x the median")], evidence=[R + "back-marker-edge"])
    add("hardware", "so101-hidden-play", "so101", "2026-10-22", "The arm has 3 degrees of play its sensors cannot see",
        "It repeats a pose well, but joints settle to one side depending on gravity. Adding play and sag to the model explains most of it.",
        kind="real", carries="unknown", options=[o("Ignore the play", "no", "9.3 px error"), o("Model play and sag", "best", "1.8 px")], picture=STAG, evidence=[R + "hidden-backlash"])
    add("hardware", "so101-camera-floor", "so101", "2026-10-22", "The camera alone is good to about 2 mm",
        "Back to one pose seven times: 0.8 mm sideways, 1.7 mm in depth. The other 8 mm is the arm's hidden play.",
        kind="real", carries="unknown", options=[o("Camera alone", "best", "0.8 mm sideways, 1.7 mm deep"), o("Camera and arm", "no", "8 to 9 mm")], evidence=[R + "camera-depth-floor"])
    add("hardware", "so101-hand-calibration", "so101", "2026-10-18", "Sweeping each joint by hand calibrates the arm",
        "Automatic homing failed: the old calibration was about 1 rad off at the shoulder. By hand, the rest pose matches the sim.",
        kind="real", carries="no", options=[o("By hand, end to end", "best"), o("Automatic homing", "no", "1 rad off")], picture="out/hw/unfolded.jpg", evidence=[X + "hand-calibration"])
    add("hardware", "so101-paddle-camera-fit", "so101", "2026-10-18", "Calibrating the camera from the blue paddle failed",
        "It did find a real 17-degree elbow error, but left the ball 3 to 36 cm off. Markers replaced it.",
        kind="real", carries="no", status="dead-end", options=[o("Blue paddle sightings", "no", "3 to 36 cm")], picture="out/hw/cam_calibration/check.jpg", evidence=[X + "paddle-camera-cal"])
    add("hardware", "so101-hold-the-ball", "so101", "2026-10-18", "Correcting the camera by holding a ball failed",
        "A person held the ball and corrected the arm. Too few and too shaky corrections to pin the lens.",
        kind="real", carries="no", status="dead-end", options=[o("Hold the ball and correct", "no")], picture="out/hw/ball_point/20261018_174228/00_under.jpg", evidence=[X + "hold-the-ball", "out/hw/session_173528_small.mp4"])
    add("hardware", "so101-stag-real", "so101", "2026-10-22", "STag on the real arm: 1.8 px, short of our goal",
        "72 views. 8.4 mm between camera and arm, goal 3 to 5. Both are held back by the arm's play, not by the camera.",
        kind="real", carries="unknown", options=[o("In the picture", "best", "1.8 px, goal under 1"), o("In the room", "no", "8.4 mm, goal 3 to 5")], picture=STAG, evidence=[X + "stag-real-cal"])
    add("hardware", "so101-ball-hover", "so101", "2026-10-22", "Hovering under a ball: one clean reading, 6.6 mm off",
        "The level face came under the ball all 16 times. Only one round measured the truth properly; the rest read too early.",
        kind="real", carries="unknown", options=[o("The one ball that rested", "best", "6.6 mm"), o("The other 15 rounds", "no", "read while still held")], picture="out/hw/ball_hover/20261022_114039/05_hover.jpg", evidence=[X + "ball-hover"])
    add("hardware", "so101-string-bounce", "so101", "2026-10-22", "Tapping a hanging ball only shoved it",
        "It rose 15 to 37 mm: pushed up the string, not bounced. The 2,134 bounces it counted were wrong.",
        kind="real", carries="yes", status="dead-end", options=[o("Aim 12 mm past rest", "no", "rose 15 to 37 mm")], evidence=[X + "string-bounce"])
    add("hardware", "so101-stroke-search", "so101", "2026-10-22", "A stroke search was fooled by its own bounce counter",
        "It counted any 2 cm rise, even a shove. Real find: a long follow-through does launch the ball.",
        kind="real", carries="yes", status="dead-end", options=[o("Count any 2 cm rise", "no", "shoves counted"), o("15 mm above the paddle's highest point", "best")], evidence=[X + "stroke-learn"])
    add("hardware", "so101-angles-need-sag", "so101", "2026-10-22", "Turning sim angles into real ones needs the sag too",
        "With offsets alone, the sim's start pose left the real paddle low and tilted. Add gravity sag and hidden play.",
        kind="real", carries="unknown", options=[o("Offsets only", "no", "3 cm low, 7.5 degrees tilted"), o("Add sag and play", "best")], evidence=[X + "play-policy"])
    add("hardware", "so101-elp-camera", "so101", "2026-11-12", "The ELP camera gives about 85 fps, not 200",
        "Same limit at every picture size, no repeated frames. Open it by name: its number changes.",
        kind="real", carries="yes", options=[o("82 to 87 fps", "best", "the most it delivers"), o("30 or 60 fps", "ok", "delivered exactly"), o("200 fps", "no", "only advertised")],
        picture="out/hw/arm2_bringup_20261112/armtest_sheet.jpg", evidence=[X + "arm2-elp-bringup"])
    add("hardware", "so101-elp-stag", "so101", "2026-11-12", "ELP camera calibrated to 1.8 px, but not yet trusted",
        "67 views, 7.1 mm in the room, almost all along the line of sight. Elbow offset and elbow play trade off against each other.",
        kind="real", carries="unknown", options=[o("Sideways", "best", "1.5 mm"), o("In depth", "no", "most of the 7.1 mm")], evidence=[X + "arm2-elp-stag-cal"])
    add("hardware", "so101-dead-zone", "so101", "2026-11-13", "Tiny corrections vanish inside the motors",
        "At factory settings no joint finishes a step under about half a degree. The balance policy asks for 0.02 to 0.1 degrees.",
        kind="real", carries="unknown", options=[o("Steps under 0.5 degrees", "no", "not finished"), o("Model it in the sim", "best", "not done yet")], evidence=["so101/docs/handoff-sim2real.md"])


def so101_sim():
    add("sim", "so101-mujoco-centre", "so101", "2026-10-18", "MuJoCo's picture centre has the opposite sign to OpenCV's",
        "And its pixels are counted from their middles. With both right, a rendered picture matches the maths.",
        kind="sim", carries="yes", options=[o("Same sign as OpenCV", "no"), o("Opposite sign, half a pixel", "best", "0.04 px")], evidence=[R + "mujoco-principal", "sim/cameras.py"])
    add("sim", "so101-delay-breaks", "so101", "2026-10-22", "The command delay is what breaks a sim policy",
        "One real flaw at a time, 60 s tries. Policies trained without delay react to where the ball is, not where it will be.",
        kind="sim", carries="yes", options=[o("Dead paddle", "best", "38 to 45 s, hurts least"), o("Weaker motors", "ok", "28 to 29 s"), o("Hesitating shoulder", "ok", "26 to 29 s"),
                                            o("30 fps camera", "ok", "27 to 28 s"), o("55 ms delay", "no", "2.7 to 2.9 s")], evidence=[X + "sim-flaw-ablation"])
    add("sim", "so101-servo-fit", "so101", "2026-10-22", "Real motors start 55 ms late and run out of strength",
        "Fitted to real taps at 2.8 mm. Position gains did not matter. The shoulder starts 125 to 130 ms late on half its strokes.",
        kind="real", carries="no", options=[o("55 ms delay, 70% torque", "best", "fits to 2.8 mm"), o("Tuning the gains", "no", "changed nothing")], evidence=[X + "servo-fit"])
    add("sim", "so101-tagged-paddle", "so101", "2026-10-19", "The sim camera sees the marker exactly as printed",
        "The sim draws the print files themselves. Both markers read.", kind="sim", carries="yes", picture="so101/cad/out/paddle_tags_faces.png",
        options=[o("Draw the print files", "best", "corners within 0.2 px")], evidence=[X + "tagged-paddle-sim"])
    add("sim", "so101-hover-touch", "so101", "2026-10-19", "In sim the paddle touches the ball at 20 of 20 spots",
        "1.6 mm sideways, 0.3 mm in height. It was given the true camera place.", kind="sim", carries="unknown",
        options=[o("With the true camera place", "best", "1.6 mm sideways"), ], evidence=[X + "hover-touch-sim"])
    add("sim", "so101-handeye-sim", "so101", "2026-10-19", "In sim the camera is found within 0.75 mm, every time",
        "With a 17-degree elbow error, a crooked paddle and a slightly wrong lens. On the real arm it was 8 mm: the sim had no play.",
        kind="sim", carries="unknown", options=[o("Sim, 8 random set-ups", "best", "0.75 mm"), o("Same method on the real arm", "no", "8.4 mm")],
        picture="out/handeye/sim_20261019_104626_seed0/view0.png", evidence=[X + "handeye-sim", X + "stag-real-cal"])
    add("sim", "so101-lens-proof", "so101", "2026-10-18", "Lens calibration works in sim, not yet under a millimetre",
        "The fit is 0.06 to 0.08 px. A plain lens gives 0.8 mm; a strongly bent one 1.4 to 2.3 mm.",
        kind="sim", carries="unknown", options=[o("Plain lens", "best", "0.75 to 0.86 mm"), o("Strongly bent lens", "no", "1.4 to 2.3 mm")],
        picture="out/hw/sim_intrinsics/20261018_193128/views.jpg", evidence=[X + "lens-proof"])


def fr3_hardware():
    d = "2026-11-24"
    add("hardware", "fr3-mount", "fr3", d, "How do we hold the FR3 down safely?",
        "It stands on a round coffee table and a base screw sticks up. The manual wants four M6 screws, class 8.8, at 10 N m.",
        kind="spec", carries="yes", status="replaced", options=[o("As it stood", "no", "a screw stood proud"), o("Four M6 8.8 at 10 N m", "ok", "what the manual asks for")],
        picture="fr3/docs/photos/mount_2026-11-24.jpg", evidence=["fr3/docs/specs.md"])
    add("hardware", "fr3-table-measure", "fr3", d, "How heavy and how wide is the coffee table?",
        "The base screw is tight now. What is left is the table: 0.80 m across and 25 kg are guesses from the photo. Weigh and measure it.",
        kind="guess", carries="yes", status="open", options=[o("About 0.80 m across", "ok", "from the photo"), o("25 kg, legs 0.36 m out", "ok", "guess")],
        picture="fr3/docs/photos/mount_2026-11-24.jpg", evidence=["out/fr3/bench/mount", "fr3/docs/specs.md"], replaces="fr3-mount")
    add("hardware", "fr3-paddle-mount", "fr3", d, "How does the paddle attach to the FR3?",
        "The flange has four M6 holes on a 50 mm circle. Threads are 12.5 mm deep, but the manual forbids bolts over 8 mm.",
        kind="spec", carries="yes", status="open", options=[o("A plate on the four M6 holes", "ok", "8 mm of bolt at most"), o("Reuse the SO-101 horn mount", "no", "different holes")], evidence=["fr3/docs/specs.md"])
    add("hardware", "fr3-variant", "fr3", d, "Which FR3 do we have?",
        "The label says: Model and Disposition. The slower versions turn three joints at 150 degrees a second instead of 180.",
        kind="spec", carries="yes", status="open", options=[o("FR3", "ok", "180 deg/s everywhere"), o("FR3-WMS", "ok", "150 deg/s, 10.5 kg"), o("FR3-WML", "ok", "reaches 922 mm"), o("FR3-C", "ok", "150 deg/s")], evidence=["fr3/docs/specs.md"])
    add("hardware", "fr3-acceleration", "fr3", d, "Acceleration is the FR3's limit, not top speed",
        "At the manual's 360 deg/s² a 15 degree flick reaches only 104 of 180 deg/s. The true limit is not published.",
        kind="guess", carries="yes", options=[o("Plan around acceleration", "best"), o("Plan around 180 deg/s", "no", "needs 45 degrees of run-up")],
        picture="out/fr3/bench/bandwidth/bandwidth.png", evidence=["fr3/docs/specs.md", "out/fr3/bench/bandwidth"])
    add("hardware", "fr3-slow-stop", "fr3", d, "At full stretch the arm needs half a second to stop",
        "Up to 0.60 rad and 0.47 s, at full speed and full load. Nobody stands inside the swing.",
        kind="spec", carries="yes", options=[o("Stay outside the swing", "best"), o("Trust a quick stop", "no", "0.47 s")], evidence=["fr3/docs/specs.md"])
    add("hardware", "fr3-speed-settings", "fr3", d, "Do the safety speed settings slow streamed moves?",
        "The manual's screenshots show 0.8 m/s and 360 deg/s². It does not say whether they apply to streamed targets.",
        kind="spec", carries="yes", status="open", options=[o("They apply", "ok"), o("They do not", "ok")], evidence=["fr3/docs/specs.md"])


def fr3_sim():
    d = "2026-11-24"

    def b(name):
        return read_json(paths.BENCH / name / "summary.json")
    if s := b("goto"):
        t = sorted(m["settle_s"] for m in s["acc_360"] + s["acc_1000"] if "90" in m["name"])
        add("sim", "fr3-moves-land", "fr3", d, f"Sim moves land; a 90° swing takes {t[0]:.1f} to {t[-1]:.1f} s",
            "Twelve moves, all end where told. How hard the joints may accelerate decides how long it takes.", kind="sim", carries="yes",
            options=[o("If it may accelerate 1000 deg/s²", "best", f"{t[0]:.1f} s, a guess"), o("At the manual's 360 deg/s²", "ok", f"{t[-1]:.1f} s")],
            picture="out/fr3/bench/goto/goto.png", evidence=["out/fr3/bench/goto"])
    if s := b("rate"):
        lag = {round(r["period_ms"]): r["lag_ms"] for r in s["ramp"]}
        add("sim", "fr3-send-8ms", "fr3", d, "A target every 8 ms is plenty, in sim",
            "The shape of the motion barely changes with a slower rate. What grows is how far behind the arm trails.", kind="sim", carries="yes",
            options=[o("Every 8 ms", "best", f"trails {lag[8]:.0f} ms"), o("Every 1 ms", "ok", f"trails {lag[1]:.0f} ms, harder to keep up"), o("Every 33 ms", "no", f"trails {lag[33]:.0f} ms")],
            picture="out/fr3/bench/rate/rate.png", evidence=["out/fr3/bench/rate"])
    if s := b("bandwidth"):
        m = {k: v["f_3db_hz"] for k, v in s["median_over_joints"].items()}
        add("sim", "fr3-wiggles", "fr3", d, f"A 5° wiggle works only to {m['acc360_amp5']:.0f} to {m['acc1000_amp5']:.0f} times a second",
            "Bigger wiggles ask for more acceleration and fade sooner. Plan for small, early corrections.", kind="sim", carries="yes",
            options=[o("1° wiggle", "best", f"{m['acc360_amp1']:.0f} to {m['acc1000_amp1']:.0f} a second"), o("5° wiggle", "no", f"{m['acc360_amp5']:.0f} to {m['acc1000_amp5']:.0f} a second")],
            picture="out/fr3/bench/bandwidth/bandwidth.png", evidence=["out/fr3/bench/bandwidth"])
    if s := b("instant"):
        from statistics import median
        js = [j["20"] for j in s["joint_moves_s"].values() if "20" in j]
        mid = lambda k: median(j[k] for j in js)
        add("sim", "fr3-perfect-motors", "fr3", d, "Perfect motors would halve a 20° turn, or better",
            "The gap between perfect and realistic is delay and acceleration. Both are still guesses.", kind="sim", carries="yes",
            options=[o("Perfect motors", "best", f"{mid('torque 1x + 180deg/s'):.2f} s"), o("Realistic, 1000 deg/s²", "ok", f"{mid('servoed 1000'):.2f} s"), o("Realistic, 360 deg/s²", "no", f"{mid('servoed 360'):.2f} s")],
            picture="out/fr3/bench/instant/instant.png", evidence=["out/fr3/bench/instant"])
    if s := b("mount"):
        t, g = s["tipping_acceleration_deg_s2"], bench.GUESSED_TABLE
        add("sim", "fr3-table-tips", "fr3", d, "A light coffee table tips if the arm moves fast",
            "Clamp or weigh it down. Table weight and legs are guesses. Checked by hand: about 40 N m on the base at rest, 84 when one joint moves fast.",
            kind="sim", carries="yes", options=[o("Clamp or weigh it down", "best"), o("One joint from rest", "ok", f"tips at {t['one joint, from rest'][g]:.0f} deg/s²"),
                                                o("All six from rest", "no", f"tips at {t['all joints, from rest'][g]:.0f} deg/s²"), o("All six at full speed", "no", "tips every table tried")],
            picture="out/fr3/bench/mount/mount.png", evidence=["out/fr3/bench/mount"])
    add("sim", "fr3-model-matches", "fr3", d, "The sim arm matches the published one, minus 1.3 kg",
        "Hand position agrees on 2000 poses. It weighs 13.73 kg; the manual says about 15.", kind="sim", carries="yes",
        options=[o("Size and reach", "best", "622 mm, exact"), o("Weight", "no", "1.27 kg unexplained")], evidence=["out/fr3/bench/summary.md", "fr3/docs/specs.md"])
    add("sim", "fr3-official-file-wrong", "fr3", d, "The official model file puts the weight in wrong places",
        "The upper arm's centre lands 139 mm behind the shoulder. Our build converts them first.", kind="spec", carries="yes",
        options=[o("Use the file as it is", "no", "139 mm off"), o("Convert the centres", "best")], evidence=["fr3/docs/specs.md"])
    add("sim", "fr3-sim-guesses", "fr3", d, "How quick, strong and late is the real arm?",
        "Servo speed, delay and strength are guesses until we measure. Delay matters most.", kind="guess", carries="yes", status="open",
        options=[o("Servo loop, 20 Hz", "ok", "guess"), o("Delay, 8 ms", "ok", "optimistic guess"), o("Strength, 110 to 20 N m", "ok", "guess")], evidence=["out/fr3/bench/summary.md"])


def fr3_network():
    d, c, k = "2026-11-24", "fr3/docs/comms.md", "fr3/docs/compute.md"
    add("network", "fr3-latency", "fr3", d, "How long from a command to the arm moving?",
        "Our biggest unknown. The only figure is one FR5 owner's, through ROS 2, on firmware 3.98. Over about 60 ms we change plan.",
        kind="guess", carries="yes", status="open", options=[o("Without ServoMoveStart", "no", "2.11 s"), o("With it", "ok", "0.16 to 0.28 s"), o("What our sim assumes", "ok", "8 ms, optimistic")], evidence=[c, "frcobot_ros2 issue 39"])
    add("network", "fr3-cable-pulled", "fr3", d, "Does the arm stop when the cable is pulled?",
        "Nobody knows; it is not documented. No policy runs until we have tested it slowly, with a hand on the e-stop.",
        kind="guess", carries="yes", status="open", options=[o("It stops by itself", "ok"), o("It keeps moving", "ok", "then no ball games")], evidence=[k, c])
    add("network", "fr3-which-port", "fr3", d, "Does the manual allow a PC on the controller?",
        "It contradicts itself. The cybersecurity part forbids a personal computer or switch; installation tells you to plug one in.",
        kind="spec", carries="yes", status="open", options=[o("Button-box port, 192.168.58.2", "ok", "installation 3.5.3, PC at 58.10"), o("A personal computer or switch", "no", "cybersecurity 7.4.2.1.1"), o("The robot's own port", "no", "never")], evidence=[k])
    add("network", "fr3-udp-servoj", "fr3", d, "Stream joint targets by UDP, one every 8 ms",
        "Read from the vendor's code and manuals; not tried on the arm. Start and stop go by XML-RPC, because it answers.",
        kind="spec", carries="yes", options=[o("ServoJ over UDP", "best", "no waiting for an answer"), o("ServoJ over XML-RPC", "ok", "first tests, it reports errors"), o("Vendor Python SDK", "no", "retries for ever"), o("ROS 2 driver", "no", "skips ServoMoveStart")], evidence=[c])
    add("network", "fr3-cnde-state", "fr3", d, "Read the arm's state with our own CNDE reader",
        "Only our reader can see the arm's own timing of each command. Not tried on the arm.",
        kind="spec", carries="yes", options=[o("Our CNDE reader", "best", "sees the arm's clock"), o("Vendor's reader", "no", "throws away frames"), o("Old state port", "ok", "only for old firmware")], evidence=[c])
    add("network", "fr3-mac-timing", "fr3", d, "The Mac keeps time, if it asks for real-time",
        "20 s at 125 Hz. Worst lateness 44 µs in the repeat. macOS promises nothing, and 20 s cannot show a rare stall.",
        kind="real", carries="yes", options=[o("Real-time thread", "best", "0 commands lost"), o("Plain Python sleep", "no", "7 to 11 lost")],
        picture="out/fr3/compute/mac_jitter.png", evidence=[k, "out/fr3/compute/results.json"])
    add("network", "fr3-which-computer", "fr3", d, "Mac now, a small Linux box before the arm lives elsewhere",
        "Not for timing: for the lid, sleep, two USB ports, cameras, and you being away. Nothing is bought.",
        kind="guess", carries="yes", options=[o("Small Linux box, later", "best", "about $296 used"), o("MacBook, this week", "ok", "with you beside the arm"), o("Jetson", "no", "only for heavy vision"), o("Raspberry Pi 5", "no", "slow"), o("Mini PC, N150", "no", "more money, less speed")], evidence=[k])
    add("network", "fr3-only-cable", "fr3", d, "Anything that moves the arm goes by cable",
        "From afar you may watch, copy and train. The arm moves only with a person in the room at the e-stop.",
        kind="guess", carries="yes", options=[o("Direct cable", "best"), o("Wi-Fi", "no", "one lost packet is a missed target"), o("Tailscale or internet", "no", "watching only")], evidence=[k])
    add("network", "fr3-transport-speed", "fr3", d, "The messages are fast enough; the Mac's scheduling is not",
        "Measured against a pretend controller on this busy Mac, no robot. UDP is far above the 125 a second we need.",
        kind="real", carries="yes", options=[o("UDP", "best", "3831 a second"), o("XML-RPC, kept open", "ok", "1134 a second"), o("XML-RPC, new each time", "no", "489 a second")], evidence=[c, "fr3/comms/loopback_results.json"])


def main() -> int:
    for f in (so101_policy, so101_hardware, so101_sim, fr3_hardware, fr3_sim, fr3_network):
        f()
    new = 0
    for e in OUT:
        p = paths.RESULTS / e["area"] / f"{e['id']}.json"
        if not p.exists():
            write_json(p, e)
            new += 1
    print(f"{new} written, {len(OUT) - new} already there")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
