## Made for a slow arm

Balance 1 practised with an arm 10 to 100 ms late. The one real figure we have, from one FR5 owner, is 160 to
280 ms. This one practised with 60 to 300 ms, is told the delay as one input, and remembers 12 looks.
The draft and its reasons: `fr3/balance/NEXT.md`.

## How it did, in sim (192 new worlds, 20 s, gentle pushes)

| Arm delay | 60 | 100 | 160 | 200 | 280 | 300 ms |
|---|---|---|---|---|---|---|
| This policy | 95 | 91 | 86 | 80 | 58 | 50 |
| Balance 1, same beat | 94 | 89 | 76 | 64 | 19 | 14 |
| Hand-written predictor, told the delay | 94 | 92 | 85 | 79 | 68 | 66 |

At 280 ms with hard pushes: 40% (predictor 56%).
Told the delay 60 ms too low or too high: 56% and 55% (told exactly: 56%).
Told 280 ms when the arm is really 100 ms: 90% (Balance 1: 89%).
With the streamer's 20 deg/s speed limit, at 280 ms: 55%.

It is better than Balance 1 when the arm is slow, but **not better than the hand-written predictor**. Being told
the delay wrong by 60 ms changes little, which may also mean it uses that input only weakly.

Most drops come in the first 2 s, while the ball is still rolling from where it was put down.
Set the ball down still and near the middle.

## Set down still, not rolling (arm 280 ms late, gentle pushes)

| | Rolling start | Still, near the middle |
|---|---|---|
| This policy | 58 | 72 |
| Hand-written predictor | 68 | 93 |

A still start helps both; it helps the predictor more. `out/fr3/balance/eval-start.json`.

## Sim only for now

It can be deployed in sim, where the arm is made 280 ms late. The real arm stays switched off in its card
until the delay is measured (test 2, `fr3/docs/comms.md`).
