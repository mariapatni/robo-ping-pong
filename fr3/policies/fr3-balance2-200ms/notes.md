## Made for a slow arm

Balance 1 practised with an arm 10 to 100 ms late. The one real figure we have, from one FR5 owner, is 160 to
280 ms. This one practised with 60 to 300 ms, is told the delay as one input, and remembers 12 looks.
The draft and its reasons: `fr3/balance/NEXT.md`.

## How it did, in sim (192 new worlds, 20 s, gentle pushes)

| Arm delay | 60 | 100 | 160 | 200 | 280 | 300 ms |
|---|---|---|---|---|---|---|
| This policy | 70 | 66 | 59 | 51 | 35 | 29 |
| Balance 1, same beat | 70 | 61 | 44 | 34 | 24 | 20 |
| Hand-written predictor, told the delay | 71 | 64 | 51 | 45 | 36 | 34 |

At 280 ms with hard pushes: 22% (predictor 24%).
Told the delay 60 ms too low or too high: 32% and 33% (told exactly: 34%).
Told 280 ms when the arm is really 100 ms: 63% (Balance 1: 61%).
With the streamer's 20 deg/s speed limit, at 280 ms: 31%.

It is better than Balance 1 when the arm is slow, but **not better than the hand-written predictor**. Being told
the delay wrong by 60 ms changes little, which may also mean it uses that input only weakly.

Most drops come in the first 2 s, while the ball is still rolling from where it was put down.
Set the ball down still and near the middle.

## Set down still, not rolling (arm 280 ms late, gentle pushes)

| | Rolling start | Still, near the middle |
|---|---|---|
| This policy | 35 | 46 |
| Hand-written predictor | 36 | 75 |

A still start helps both; it helps the predictor more. `out/fr3/balance/eval-start.json`.

## Sim only for now

It can be deployed in sim, where the arm is made 280 ms late. The real arm stays switched off in its card
until the delay is measured (test 2, `fr3/docs/comms.md`).
