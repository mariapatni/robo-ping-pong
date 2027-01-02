# Rules for the FR3 dashboard

Read this before you add anything to the dashboard. It applies to every agent and
every person. `python -m fr3.dash.check` enforces it; nothing ships while it fails.

## The five rules

1. **If you trained it, it is on the dashboard.** A policy that is not in
   `fr3/policies/<id>/` does not exist. Publish the card when training *starts*
   (`status: training`), not when it ends.
2. **If it is trained, it can be deployed from the dropdown.** `status: deployable`
   needs a `deploy` block that loads and passes the sim check. Failed or old ideas
   are `retired`: they stay visible, and are locked in the dropdown.
3. **Picture first.** Every policy has two block diagrams: how data flows through
   it, and what is inside the network. Every other claim gets a chart, a photo or
   a clip. Text explains the picture, never replaces it.
4. **Explain it like I'm five.** One line, then at most three short sentences.
   If a word needs a robotics degree, swap it or add it to `glossary`.
5. **Say what is real.** Every number carries a `kind`: `real`, `sim`, `spec` or
   `guess`. Made-up demo content sets `sample: true`, and the page says so.

## Where things go

```
fr3/
  RULES.md               this file
  policies/<id>/
    card.json            what it is (below)
    curves.csv           step,loss[,score]   one row per log point, appended live
    deploy.py            make() -> policy     only needed once deployable
    weights.*            the trained network
    clip.mp4             10-30 s, under 8 MB
  results/<area>/<id>.json   one conclusion each; area: hardware, sim, policy, network
  calibration/
    <session>.json       written by the Calibrate button, never by hand
  dash/                  the dashboard itself
```

`<id>` is lowercase-with-dashes and never reused: `balance-1`, `balance-2`.

## The policy card

```json
{
  "id": "balance-2",
  "name": "Balance, knocked about",
  "task": "balance",
  "robot": "fr3",
  "date": "2026-11-24",
  "status": "training | trained | deployable | retired",
  "parent": "balance-1",
  "sample": false,

  "one_line": "Keeps a ball on the paddle while we push it.",
  "eli5": "Imagine carrying a marble on a plate while a friend nudges it. ...",
  "different": ["Pushes are 3x harder", "It sees the ball 30 ms late, like real life"],
  "glossary": {"latency": "the delay between seeing and moving"},

  "inputs":  [{"name": "Ball position", "size": 3, "unit": "m", "from": "camera"}],
  "outputs": [{"name": "Joint targets", "size": 6, "unit": "rad", "to": "arm"}],

  "flow": {
    "nodes": [{"id": "cam", "label": "Cameras", "sub": "80 fps", "kind": "sense"}],
    "edges": [{"from": "cam", "to": "ball", "label": "pictures"}]
  },
  "network": [
    {"label": "Input", "size": 24},
    {"label": "Hidden", "size": 256, "act": "tanh"},
    {"label": "Output", "size": 6}
  ],

  "training": {"algo": "PPO", "steps": 10000000, "loss_label": "Training loss"},
  "results": [{"label": "Ball stays on", "value": 41, "unit": "s", "kind": "sim"}],

  "deploy": {
    "entry": "deploy:make",
    "weights": "weights.zip",
    "rate_hz": 60,
    "needs_calibration": true,
    "max_joint_speed_deg_s": 60,
    "targets": ["sim", "real"]
  }
}
```

| Field | Limit | Why |
|---|---|---|
| `one_line` | 90 characters | It is the headline in the list |
| `eli5` | 3 sentences, 60 words | Must be readable in ten seconds |
| `different` | 1 to 3 bullets, 12 words each | Compared with `parent`; first versions say what is new |
| `flow.nodes` | 3 to 7 boxes | Labels of 1 to 3 words |
| `flow.edges` | every arrow labelled | An unlabelled arrow says nothing |
| `results` | 1 to 4 numbers | Each with a unit and a `kind` |

Node `kind` sets its colour: `sense` (cameras, encoders), `think` (the network),
`act` (the arm), `guard` (limits and safety). Use no other colours in diagrams.

## The policy page, top to bottom

1. Name, status, one line, **Deploy** button
2. The clip (or the loss curve while it trains)
3. Explain like I'm five
4. Block diagram: inputs, policy, outputs
5. Loss curve, this policy alone, with its parent ghosted behind
6. What is inside the network
7. What is different from the last one
8. Results, each tagged real / sim / spec / guess

Nothing else goes above these. Long notes go at the bottom, folded.

## The results log

The running record of what we believe, across the whole stack. One file per
conclusion in `fr3/results/<area>/<id>.json`. Hardware, sim and networking each
have their own page under **Results**; policy conclusions sit on **Policies**.

Policies are the brains we train. Results are what we learned. A test is not its
own page: it is the evidence under the conclusion it supports.

```json
{
  "id": "paddle-size", "area": "hardware", "robot": "so101",
  "date": "2026-10-18",
  "title": "The 150 mm paddle beats the 110 mm one",
  "status": "current | open | replaced | dead-end",
  "why": "Bigger marker, so the camera sees it better.",
  "kind": "real | sim | spec | guess",
  "carries_over": "yes | no | unknown",
  "options": [{"label": "150 mm", "verdict": "best | ok | no", "note": "marker 94 mm"}],
  "picture": "out/dashboard/prints/paddle_front.jpg",
  "evidence": ["so101/lab/content/research.json#..."],
  "replaces": null
}
```

| Field | Limit |
|---|---|
| `title` | the conclusion itself, 12 words |
| `why` | 40 words, plain |
| `options` | what was compared, 0 to 5, exactly one `best` once decided |
| `picture` or `options` | at least one of the two |

- **Never delete or rewrite a conclusion.** Changed your mind? Add a new one with
  `replaces`, and the old one becomes `replaced`. Failures are `dead-end` and stay.
- Every finished piece of work ends with a conclusion, or with an `open` question.

## To buy

One list of everything the setup still needs: `fr3/dash/static/shopping.json`, shown
under **Results > To buy**. When a conclusion or design needs something bought, add it
there in the same change, under the stage it blocks, with `result` pointing at the
conclusion that explains why. Prices are `quoted` (with source and date), `guess`, or
`not priced`. Never invent a price.

## Live: sim or real

The Live page has one switch, **Sim / Real**. Sim shows what is running in sim now:
the policy being trained, or the one deployed there. Real shows the arm and its
cameras, or says plainly that it is not connected.

**One training at a time.** A training job takes `out/fr3/training/current.json`
(id, pid, step, total, heartbeat, latest frame) and a second job refuses to start
while the first one's heartbeat is under 60 s old.

## Deploying

The Deploy menu has two tabs: **Approved** (cards with an `approved` line saying what it did on the real arm; the user
decides which) and **Drafts** (the rest). Each tab lists its `deployable` policies, and under them, locked, the other FR3 policies with a `deploy` block
(2026-12-19; they cannot be run). A bounce policy's Sim run plays in its own sim, on the Live page's "Bounce (sim, on
loop)". The button unlocks only when:

- [ ] a calibration from **this setup session** passed (if `needs_calibration`)
- [ ] the camera has not moved since
- [ ] the policy passed its sim check for this robot
- [ ] the robot is connected and reports no fault (real target)
- [ ] someone is in the room at the e-stop, confirmed by a tick box (real target)

**Longest bounce** (its own page, and a tab in the Deploy menu; 2026-12-20) runs the bounce policy the user picked
(`POLICY` in fr3/dash/longest.py; Bounce 12 since 2026-12-21 19:40, a fair try with the fixed ball finder) with no time limit
(`fr3.bounce.real --endless`): the same gates, plus both cameras, room on the disk and nothing heavy running on the Mac. Training
and sim runs are refused while any real run is going. It records no camera pictures
(the user's choice): the replay is drawn from the log, the flight the policy expected after each hit beside the one the ball took.

Three optional fields in `deploy`, all checked:

- `beat_ms`: the policy is asked exactly this often, and each answer is used from the
  next beat on, never sooner. Thinking time is measured on every run. A late answer is
  a missed beat; three in a row stop the run. `rate_hz` must be 1000 / `beat_ms`.
- `sim_delay_ms`: the sim's arm is this late for this policy, live and in its sim check, and the policy is told so.
- `needs_ball`: it plays with a ball, so it may touch it. The sim check fails if it drops it.

Streaming commands always go through the limiter on the robot-side computer:
joint limits, speed cap, watchdog. A policy never talks to the arm directly.

## Keep-out: the arm never meets itself or the table

Non-negotiable (2026-12-09: a bounce run drove the arm into itself, fault 1-17).

1. **Every motion goes through `fr3/comms/client.py`.** No tool, runner or policy sends
   ServoJ, MoveJ, StartJOG or any other motion command itself. A test scans the code for it.
2. **The client checks every point with the keep-out guard (`fr3/comms/guard.py`)
   before sending it:** the point, the step to it, and the whole path the limiter would
   brake along from it. Links and racket at least 10 mm from each other and from the
   table, nothing lower than 30 mm over the table top, joints inside their limits. A
   target that fails is refused and ends the run; a point that fails is not sent and the
   arm brakes along the last checked path; if braking itself would fail, StopMotion.
   Nothing turns the guard off: no flag, no config, no subclass.
3. **The sims ask the same guard.** The bounce sim ends a try with cause `guard` (and
   training punishes it twice as hard as a drop); every dashboard sim check fails a
   policy whose command the guard would refuse.
4. **A bounce policy goes to the real arm only with a passing keep-out gate**
   (`python -m fr3.bounce.safety <id>`: 32 tries in each of its worlds, zero refused
   targets), for the `deploy.py` it has now. `python -m fr3.dash.check` enforces it.
5. **`fr3/tests/test_fr3_guard.py` passes** before anything moves the arm: tonight's
   crash commands are stopped clear, random targets at full speed never touch, a run
   left inside the margin may only move out.
6. A change to the arm, racket, holder or table means a change to
   `fr3/sim/models/scene.xml` (and `cams.calibrate.turn_racket`) **first**: the guard
   is only as good as that model.

## Making a new policy: the workflow

Every new policy, and every new version of one, follows these steps in order (added
2026-12-19, from Bounces 1 to 11). Move on only when the step's gate is met. The reasons
are on the **Lessons** tab (http://localhost:8800/#lessons); read it before you start.

| Step | Do | Move on when |
|---|---|---|
| 1. Set a real goal | Write the goal as a real-arm number. Agree the speed, force and space limits with the user first. | One sentence, one number, limits agreed |
| 2. Start from what works | List the parts that already work on the real arm. Build on those; make only the missing part. | Every reused part has a real run behind it |
| 3. Measure before building | Check **Results** and old recordings. Mark every number the sim uses as `real` or `guess`, and replace the guesses that matter. | Delay, limits, contact (such as bounciness) and camera timing are all `real` |
| 4. Make one shared path | Sim and arm use the same limits, the same clock and the same guard. | Same input gives the same commands; zero refusals |
| 5. Make the sim fail like the arm | Replay the last real run in the sim. If the sim does much better, fix the sim, not the policy. | Sim tries end the way real ones do |
| 6. Build the simplest version | Try a planner first, with the real delay and limits from the start. Add a network only where the planner is stuck. | It works with the real delay before any training |
| 7. Test honestly | Use 100 or more new tries. Report the typical try and the share that reach the goal. Watch a clip. | It beats the last version in most worlds |
| 8. Go real early, in rungs | Shadow first, then the smallest real move, then one step more at a time (bouncing: toss, one hit, three hits, no limit). | Each rung looks right before the next |
| 9. One failure, one fix | Read the recording, name the one thing that ended the run, fix only that, give it a new id. Go back to step 3. | The cause is seen in the recording, not guessed |

A first version with no real run to replay meets step 5 by using measured numbers, and
replays its first real run as soon as there is one.

**Stop and rethink, and tell the user, if:**

- two versions in a row have not been on the real arm
- sim scores rise but real ones do not
- we are training past something no training can fix, such as a limit or a delay
- more than one thing changed, so we cannot say what helped

This loosens no other rule here. Step 8 still needs the keep-out gate, the debug recorder
and someone at the e-stop for every real run.

## Every policy ships with its debugger

A policy is not done when it trains. Before its first run on the real arm it needs a
**debug recorder**, built as part of the policy, not after (added 2026-12-06, after the
first real balance: we could not say afterwards what the camera saw at each moment).

1. **Every frame is logged.** For every camera frame: its index and time, what the
   perception saw (the ball's pixel, or nothing), and the state it hands the policy in
   the policy's own frame (for balancing: the ball relative to the paddle centre, mm).
   Where a second, independent estimate exists, log it beside the first (balancing: the
   paddle centre from the arm's joints AND from the tag the camera sees, 8 or 9, which
   also says which side faces the camera) and log the difference.
2. **Every decision is logged.** For every beat: the input the policy was given, its
   answer, the joint command sent, the joints measured, thinking time, and the frame it
   decided from.
3. **The input picture is kept.** Each beat saves the raw picture the decision was made
   from (no overlay), so any line in the log can be looked at.
4. **It never slows the arm.** Files and pictures are written on background threads;
   when they fall behind, pictures are dropped and counted, never waited for. A run that
   misses beats because of its recorder is a failed recorder.
5. **It has a report.** `python -m <policy package>.debuglog <run>` prints found %,
   positions, timing and the independent-estimate difference, and can draw a contact
   sheet or a film. Tests run it on drawn pictures, with no camera and no arm.
6. **Shadow first.** The same runner has a mode that perceives and decides but sends
   nothing to the arm. A new policy runs in shadow, recorded, before it moves the arm.

Where it lives: `out/fr3/<task>/real/<run>/` (`frames.jsonl`, `beats.jsonl`,
`tags.jsonl`, `pictures/`, `summary.json`). Pictures show a private home: they stay in
`out/`, never in the repo or an artifact. The first one: `fr3/balance/debuglog.py`.

**The dashboard shows it.** Every real run, from the dropdown or the command line, gets
a line in the policy's **Runs** list: when, how long it kept going, why it stopped, and
the link to its record. A real result goes on the card (`results`, `kind: real`) and,
when it teaches something, into the results log. Nothing about a real run lives only in
a terminal.

## Calibrating

A new session starts **uncalibrated**. Cameras are assumed to have moved.
A calibration records the marker (family, id, size in mm, where it is mounted),
the lens, the camera's pose relative to the arm base, and the error on views it
was not fitted to. Only calibrations made on this computer count (their pictures are in `out/`,
which is not on GitHub): ours are in the repo and fit nobody else's cameras. Pass: under 2 px and under 5 mm on the held-out views.
Editing the marker, the camera or the mount voids it. Before each picture the arm
rests for the settle time (`settle_s`, 0.5 s, 0 = off); changing that voids nothing.

## Look

- Beige `#f6f2e9` and dark green `#1b4332`, the colours of mariapatni.github.io,
  defined once in `fr3/dash/theme.css`. Use the variables; do not add colours.
- One idea per chart, one axis, the finding as the title.
- A policy keeps its colour everywhere, even when others are hidden.
- Sentence case. Units on every number. No jargon in headings.

## Before you push

```bash
.venv/bin/python -m fr3.dash.check
```

- [ ] the check passes
- [ ] `.venv/bin/python -m pytest -q fr3/tests/test_fr3_guard.py` passes
- [ ] a policy that targets `real` has its debug recorder and a shadow mode, both tested
- [ ] a new policy followed the workflow above, and you can say which gate it is at
- [ ] every real run is on its card and in its Runs list
- [ ] you opened your page at http://localhost:8800 and looked at it
- [ ] both diagrams fit without sideways scrolling
- [ ] a person who does not know the project could say what it does after ten seconds
