# Balance: the first policies for the real FR3

One task, one network, several beats. A policy with a 100 ms beat looks and answers every 100 ms, and
each answer is used from the next beat on. Thinking faster does not make it act sooner; thinking slower
than one beat is a missed beat, and three in a row stop the run.

| File | What |
|---|---|
| `core.py` | the policy as it runs; a frozen copy becomes `deploy.py` next to each policy's weights |
| `env.py` | the sim task: `World` lists everything that is randomised |
| `beats.py` | the beat and the timing, used by the dashboard's runner |
| `ball.py`, `racket.py` | the ball; the racket's numbers, used only if the scene does not have it yet |
| `publish.py`, `train.py` | the card, then PPO: `fr3/scripts/train_fr3_balance.sh 100 200 50` |
| `evaluate.py`, `plot.py` | unseen worlds, against a hand-written controller and a level paddle |
| `timing.py` | how long one answer takes on this computer |
| `clip.py` | the film on the policy's page |

## What is in a beat, and what is not

```
beat k                                        beat k+1
|  picture  |  find ball  |  network  |  wait  |  arm is told  |
   not measured  not measured  measured            + arm's own delay: not measured
```

The sim assumes: pictures 10 to 50 ms old, the arm starting to move 10 to 100 ms after it is told.
Only the network's share is measured so far.

## Two versions

Balance 1 (`fr3-balance-*`) and Balance 2 (`fr3-balance2-*`) share this code. Which world, how many looks and whether
it is told the arm's delay is set by the id in `env.setup()`. Weights say which they need. The draft and reasons: `NEXT.md`.

## Why it is gentle on purpose

Only joints 4 and 6 are ever asked to move, 6 degrees at most, 40 deg/s at most. The shoulder, elbow
and base stay still, so a wrong answer tips the ball off and does little else.

## Before it runs on the real arm

1. Level the paddle's face with a spirit level (adjust home's j4 and j6). Training allows 1.5 degrees.
2. Measure the arm's delay: test 2 in `fr3/docs/comms.md`, on the real arm (results question `fr3-latency`).
   `fr3.comms.latency_test` is not it: that times this computer only, with no arm.
3. Measure the camera and ball-finding time, add it to `timing.py`. It must fit in the beat.
4. The streamer's watchdog (`Config.hold_after`, 0.10 s) must be longer than the beat, or be fed by the
   runner between beats. As written it would hold a 100 or 200 ms policy.
5. The streamer's speed limit (`Limits.vel`, 20 deg/s) is below the 40 deg/s this was trained with.
6. First without a ball: the arm must go home and stay level. Then a ball, with a hand under it.
