Checked against fr3/RULES.md on 2026-12-19 (the workflow for a new policy). Rally 1 is at step 3.

1. Set a real goal: NOT MET. There is no real-arm number yet, and two limits are not agreed: the base may turn (it was locked for Bounce 7 to 11), and there are no soft joint walls.
2. Start from what works: PARTLY. The clamper, keep-out guard, calibration and arm model come from Bounce 11. The ball filter and the swing planner are new code with no real run behind them.
3. Measure before building: PARTLY. Arm delay, limits, bounciness and camera timing are real. The person is a guess, and that guess matters most. fr3/rally/lobs.py records real lobs to replace it.
4. One shared path: PARTLY. The strict exam runs through the clamper, the guard and the 10 ms clock, with no refusals in 450 tries. The quick sim used for tuning has neither the clamper nor the guard.
5. Make the sim fail like the arm: WAITING. There is no real run to replay yet; the first one must be replayed.
6. Simplest version: MET. It is a planner with no network, and it worked with the real delay before tuning (67% of fair shots returned).
7. Test honestly: MET. 150 new tries for each kind of player, with the typical try and the share reaching 10, and the clip watched.
8. Go real early: NOT STARTED. It needs a deploy.py, a runner with a debug recorder and shadow mode, and a passing keep-out gate.
9. One failure, one fix: after the first real run.

Other angles, flat shots and spin (quick sim, about 2,200 fresh shots each; fr3/rally/angles.py). Share of fair shots sent back where you can play them: straight on 93%, up to 30 degrees to a side 91%, up to 45 degrees 80%, up to 60 degrees 74%, flat (18 to 28 cm up) 48%, high 98%, spin at 6 turns a second 90%, at 12 turns a second 74%. It was not tuned again for these: that waits for the real lobs, so the next version fixes what really happens.
