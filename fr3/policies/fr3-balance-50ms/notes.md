## Trained on a ball that rolled too fast

Found on 25 November, after training. The ball was meant to be hollow. In this policy's practice it rolled
like a solid one: 5/7 of the slope's pull instead of 3/5, about 19% too quick. Its "weight, give or take 10%"
was really gravity, give or take 10%. The cause was ours: MuJoCo ignores a lone ball's edited mass.

The loss curve on this page is from that too-quick ball. The results above are not: they were repeated on the
fixed one, where it kept the ball in 98 of 100 tries (hand-written: 95). The first, wrong
scores are kept in `out/fr3/balance/eval-solid-ball.json`.

## Trained for an arm that answers in 10 to 100 ms

That range was a guess. The one real figure we have, from one FR5 owner, is 160 to 280 ms.
Measure the arm's delay before trusting this policy on it.

## Sim only for now

It can be deployed in sim. The real arm stays switched off in its card until the delay is measured.
