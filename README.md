# robo-ping-pong

A FAIRINO FR3 arm learning to play ping-pong, trained in simulation and moved to the real arm.
Started on two SO-101 arms; that work is kept, frozen, in [`so101/`](so101).

## Layout

```
fr3/            the FAIRINO FR3: everything current
  comms/        talking to the arm: client, read_state, jog, small moves, wave, extend
  sim/          MuJoCo model of the arm, table and ball
  balance/      first policy: keep a ball on the paddle
  eye/          learned ball finder for the camera
  bench/        sim benchmarks (speed, reach, table tipping)
  cad/          racket holder for the flange
  dash/         lab notebook dashboard, http://localhost:8800
  policies/     every trained policy, one folder each
  results/      every conclusion, one file each (never rewritten)
  docs/         specs, comms, compute, robot-axioms.md, sysid-plan.md
  scripts/      training jobs
  tests/
  RULES.md      binding rules for the dashboard
so101/          the SO-101 arms, frozen: hw, lab (dashboard 8801), sim, policies, cad, docs, scripts, tests
out/            generated data, not in git
```

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

FAIRINO publishes no licence for its arm meshes, so they are not in this repo. To run the FR3 sim,
put the seven link meshes from FAIRINO's `frcobot_ros2` repo in `fr3/sim/models/meshes/`
(see [`fr3/sim/models/README.md`](fr3/sim/models/README.md)).

## Run it

```bash
.venv/bin/python -m fr3.dash                     # dashboard on http://localhost:8800
.venv/bin/python -m fr3.dash.check               # rules check, must pass before a push
.venv/bin/python -m pytest -q fr3/tests          # FR3 tests
.venv/bin/python -m fr3.comms.read_state         # the real arm, read only (192.168.57.2)
(cd so101 && ../.venv/bin/python -m pytest -q tests)   # SO-101 tests
```

Before moving the real arm, read [`fr3/docs/robot-axioms.md`](fr3/docs/robot-axioms.md). Every
motion script checks first and moves only with `--go --confirm "at the e-stop"`.
