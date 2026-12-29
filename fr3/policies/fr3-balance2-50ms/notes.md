## Made for a slow arm

Balance 1 practised with an arm 10 to 100 ms late. The one real figure we have, from one FR5 owner, is 160 to
280 ms. This one practised with 60 to 300 ms, is told the delay as one input, and remembers 12 looks.
The draft and its reasons: `fr3/balance/NEXT.md`.

## How it did, in sim (192 new worlds, 20 s, gentle pushes)

| Arm delay | 60 | 100 | 160 | 200 | 280 | 300 ms |
|---|---|---|---|---|---|---|
| This policy | 98 | 97 | 96 | 92 | 82 | 77 |
| Balance 1, same beat | 99 | 98 | 97 | 91 | 67 | 62 |
| Hand-written predictor, told the delay | 97 | 96 | 95 | 92 | 82 | 78 |

At 280 ms with hard pushes: 65% (predictor 70%).
Told the delay 60 ms too low or too high: 85% and 81% (told exactly: 84%).
Told 280 ms when the arm is really 100 ms: 97% (Balance 1: 98%).
With the streamer's 20 deg/s speed limit, at 280 ms: 84%.

It is better than Balance 1 when the arm is slow, but **not better than the hand-written predictor**. Being told
the delay wrong by 60 ms changes little, which may also mean it uses that input only weakly.

Most drops come in the first 2 s, while the ball is still rolling from where it was put down.
Set the ball down still and near the middle.

## Set down still, not rolling (arm 280 ms late, gentle pushes)

| | Rolling start | Still, near the middle |
|---|---|---|
| This policy | 82 | 94 |
| Hand-written predictor | 82 | 99 |

A still start helps both; it helps the predictor more. `out/fr3/balance/eval-start.json`.

## Sim only for now

It can be deployed in sim, where the arm is made 280 ms late. The real arm stays switched off in its card
until the delay is measured (test 2, `fr3/docs/comms.md`).
