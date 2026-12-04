# Draft: Balance 2, a policy for a slow arm

Status: **trained 28 November; 3 of 5 marks met.** It beats Balance 1 with a slow arm, not the hand-written predictor.
The three Balance 1 policies are unchanged. Results: `out/fr3/balance/eval-late.json`, charts `late.png` and `late-predictor.png`.

## The one number it is built around

Arm delay: plan for **280 ms**. It is the top of the only real figure (160 to 280 ms, one FR5 owner, through
extra layers we do not use). The FR3 has not been measured. The direct link should be faster, by an unknown amount.

Where the time goes before the ball answers, at the design point (sim assumptions, not measurements):

| Step | 50 ms beat | 100 ms beat | 200 ms beat |
|---|---|---|---|
| Picture is old | 50 ms | 50 ms | 50 ms |
| Answer waits for its beat | 50 ms | 100 ms | 200 ms |
| Arm delay | 280 ms | 280 ms | 280 ms |
| **Total after a look** | **380 ms** | **430 ms** | **530 ms** |

A push just after a look waits up to one more beat.

## What changes, and why

| | Balance 1 | Balance 2 | Why |
|---|---|---|---|
| Ball | rolled like a solid one | hollow, fixed | the bug of 25 November |
| Arm delay | 10 to 100 ms | 60 to 300 ms, a new one each try | covers the FR5 figure and a faster FR3 |
| Delay wobble inside a try | none | up to 30 ms either way | a guess; the FR5 spread could be this |
| Told the arm's delay | no | **yes, as one input**, wrong by up to 60 ms | measure it, type it in; no retraining |
| Memory | 8 looks | 12 looks | at 50 ms, 8 covers 0.4 s, less than the total |
| Picture age | 10 to 50 ms | 20 to 80 ms | camera and ball finding not measured |
| Looks missed | 2% | 5% | real cameras drop frames |
| Speed cap | 40 deg/s | 20 to 40 deg/s, a new one each try | the streamer's limit is 20 |
| Pushes | 0.06 m/s | 0 to 0.06 m/s, a new one each try | at 280 ms hard pushes leave the model only 64% at best, even at 50 ms |
| Tilt, joints, reward, network shape | | unchanged | 6 deg, joints 4 and 6, 64 + 64 tanh |

Inputs: 12 looks (24), its own last 12 answers (24), tilt now (2), slow average of the ball's place (2),
arm delay (1) = **53**. Outputs: paddle tilt, 2. 7,746 learned numbers.

If the delay is not measured yet, the input is set to 280 ms.

## What the rough model says

`fr3/balance/delay_model.py`: a rough point-ball model with a hand-written predictor, tries kept for 20 s.
Differences under 4 points are noise. The real policies may do better or worse.

Tries kept, %, by arm delay, 40 deg/s:

| Arm delay | 50 ms beat | 100 ms | 200 ms | Pushes |
|---|---|---|---|---|
| 100 ms | 92 | 77 | 45 | hard |
| 160 ms | 86 | 66 | 35 | hard |
| 280 ms | 64 | 44 | 18 | hard |
| 280 ms | 96 | 91 | 59 | gentle (0.03 m/s) |
| 280 ms | 98 | 93 | 68 | none |

- The **beat** matters most, then the **speed cap**: with a look every 20 ms, 280 ms and hard pushes,
  40 deg/s keeps 57 / 44 / 20 and 20 deg/s keeps 46 / 35 / 15.
- **Plans** (several tilts per beat) gained 0 to 3 points, so nothing clear. **More looks per beat** changed
  it by -7 to +6 points: no clear gain either.
- So Balance 2 keeps one tilt per beat. Plans stay a later option.

## Which beats

1. **50 ms**, the main one. The network takes about 0.4 ms, 9 ms at worst on this Mac; camera and ball
   finding must fit too.
2. **100 ms**, the fallback if they do not.
3. **200 ms**, the slow baseline that was asked for. Expect it to drop often when the arm is slow.

## Before training

- `publish.py`, `core.py`, `env.py` get a new version. The old cards keep their frozen `deploy.py`.
- `core.py`: 12 looks, the delay input. `env.py`: the table above, and the delay told to the policy wrong by up to 60 ms.
- New baseline in `evaluate.py`: the hand-written predictor that is told the delay, as in the model.
- Tests: the delay input reaches the network, the cap is drawn, the ball test passes.

## How we will judge it

192 unseen worlds per cell, 20 s each, arm delay fixed at 60, 100, 160, 200, 280, 300 ms:

- [ ] 280 ms, gentle pushes: at least 90% kept at the 50 ms beat. **No: 82%.**
- [ ] beats the hand-written predictor at 280 ms by more than 4 points, for at least one beat.
  **No:** 82 against 82 at 50 ms, 58 against 68 at 100 ms, 35 against 36 at 200 ms.
- [x] told the delay 60 ms wrong either way: loses no more than 5 points. **Yes:** at most 3 (50 ms: 85 / 84 / 81).
- [x] told 280 ms when the real delay is 100 ms: still at least as good as Balance 1.
  **Yes, within noise:** 97 against 98, 90 against 89, 63 against 61.
- [x] at a 20 deg/s cap: numbers written down. 84, 55 and 31% at 280 ms, gentle pushes (40 deg/s: 82, 58, 35).

What we learned: training for the slow arm helped a lot at 100 ms (19% to 58% at 280 ms) and less at 50 ms
(67% to 82%). A hand-written predictor told the delay does as well or better, so the network has not yet earned
its place over plain control at this delay. Most drops come in the first 2 s, from the rolling start. Set down still, Balance 2 keeps 94 / 72 / 46%
and the predictor 99 / 93 / 75% (`eval-start.json`). Next: try the predictor on the real arm first,
or train the network to start from it (residual), once the delay is measured.

If it fails these, we find that out in sim. The real arm's delay still has to be measured first (test 2, `fr3/docs/comms.md`).
