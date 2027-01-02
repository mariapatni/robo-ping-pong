# Robo Ping Pong

A FAIRINO FR3 arm that bounces a ping pong ball. Best run: **717 hits in a row**.

![Setup](fr3/docs/setup.svg)

## 1. Get

| | |
|---|---|
| Arm | FAIRINO FR3 (not the Franka FR3), with its control box and e-stop |
| Table | Sturdy, about 0.8 m wide. 4 × M6 bolts (8.8) through the top, with a backing plate. Light table: add 80 lb, strapped down |
| Computer | Mac, with a USB-C hub (AX88179A Ethernet), a USB4 dock and a Cat6 cable |
| Cameras | 2 × ELP global shutter, USB 3 (`32e4:5234`), on stands |
| Ball | **Orange** ping pong ball, 40 mm |
| Racket | Any standard table tennis racket |
| Holder | Black and white PLA or PETG, 4 × M6×12 screws, 2 × M6×35 screws + nuts, washers, 2 mm rubber sheet, long 5 mm hex key |

## 2. Print and mount

![Holder](fr3/docs/holder.png)

| Print | Two colours | One file for any CAD |
|---|---|---|
| Body (marker 8, front) | [holder_body.3mf](fr3/cad/out/holder_body.3mf) | [holder.step](fr3/cad/out/holder.step) |
| Lid (marker 9, back) | [holder_lid.3mf](fr3/cad/out/holder_lid.3mf) | |

1. Print marker side down, 5 walls, 30 % infill. Support only under the body's ring.
2. Lay rubber in the body, then the handle, then the lid. Tighten the two M6×35.
3. Bolt to the arm with the four M6×12, **never longer**. Facing the flange with its pin hole up, marker 8 points **left**.

## 3. Install

```bash
xcode-select --install
```
```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
```

FAIRINO's arm meshes have no licence, so fetch them yourself:

```bash
git clone --depth 1 https://github.com/FAIR-INNOVATION/frcobot_ros2 /tmp/frcobot
```
```bash
for f in /tmp/frcobot/fairino_description/meshes/fairino3_v6/*.STL; do cp "$f" "fr3/sim/models/meshes/$(basename "$f" .STL).stl"; done
```

## 4. Connect

1. Wire it as in the picture. Use the arm box's **user** port.
2. Give the Mac its address:
   ```bash
   networksetup -setmanual "AX88179A" 192.168.57.10 255.255.255.0
   ```
3. In FAIRINO's web app, set the payload: 0.4 kg, centre 80 mm out from the flange.
4. Read the arm. Nothing moves:
   ```bash
   .venv/bin/python -m fr3.comms.read_state
   ```

## 5. Check

```bash
.venv/bin/python -m fr3.setup_check
```

Nothing moves. It asks you to hide the ball, then show it. Each line says `OK`, or `FAIL` with the fix:

| Line | Passes when |
|---|---|
| Arm | it answers on the network |
| Cameras | both are plugged in |
| Exposure | the automatic exposure is bright enough in this light |
| Frame rate | both run at 80 fps together (79 or more measured) |
| Pictures | none arrive broken |
| No ball | nothing else is mistaken for the ball |
| Ball | both cameras see it in 90 % of pictures |
| Steady | its centre jitters under 0.75 px |

## 6. Play

> **The arm moves from here on.** Keep a hand on the e-stop. First read [the safety rules](fr3/docs/robot-axioms.md).

1. Calibrate. Again whenever a camera moves:
   ```bash
   .venv/bin/python -m fr3.cams.stereo_calib --find --go --confirm "at the e-stop"
   ```
2. Open the dashboard at http://localhost:8800:
   ```bash
   .venv/bin/python -m fr3.dash
   ```
3. Press **Deploy**, pick **Bounce 11**, and put the ball on the racket.

## Code

```
fr3/            everything current
  setup_check.py  step 5
  cad/            printed holder
  cams/  eye/     cameras, ball finder
  comms/          talks to the arm, stops it hitting itself
  balance/  bounce/  rally/   the skills
  policies/       every trained version
  sim/  bench/  sysid/  compute/   simulation and measurements
  dash/  results/ dashboard, what we learned
  docs/  tests/  scripts/
  RULES.md        read before changing anything
so101/          deprecated, see below
```

Tests:

```bash
uv pip install --python .venv/bin/python -r requirements-train.txt
```
```bash
.venv/bin/python -m pytest -q fr3/tests
```

## Deprecated: SO-101

**Don't build this on an SO-101.** We tried. Its joints have about 3° of play its sensors can't see, and
ignore corrections under about 0.5°, so it never controlled the ball reliably. Kept in [`so101/`](so101) for reference only.
