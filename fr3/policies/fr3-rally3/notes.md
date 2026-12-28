Trained 2026-12-20 in the sim only. One change from Rally 2: where you sit.

Your seat was measured, not guessed. Both cameras saw you sitting on the couch during the Bounce run of 19 December 13:12 (pictures 4444 and 6664). Matching your hands, face and slippers in the two views gives you at about (0.48, -0.78, 0.33) m from the robot's base; the two cameras agree to about 1 cm, and the robot base and paddle tag come out where the arm says they are. Rally 1 and 2 aimed at a guess, (0.45, -0.95, 0.35). Your hands were about 24 cm past the farthest the paddle can go (y -0.44 with its blade). Your feet were on the floor, 38 cm below the table top.

At the real seat Rally 2's settings already sent back 85% of mixed shots; training took that to 86%, then stopped improving.

Strict exam, 150 tries each, through the clamper and the keep-out guard (Rally 1 -> Rally 3): steady player, rallies reaching 10 returns 74% -> 87%, typical rally 18 -> 37.5 (40 is the most counted); casual player, typical rally 4 -> 5.5, reaching 10 16% -> 33%. Most casual rallies end with your own shot over 20 cm off (77 of 150): that is the guessed you, not the robot. Zero guard refusals in 600.

The clamper's self check steps in sometimes (18 hard stops in 150 wild rallies). The parts stay 72 mm apart or more; it is the clamper's rule that parts already close at the folded home pose may not get 2 mm closer than there. Holding joint 3 above -140 degrees halved these with the same scores.

Quick sim, share sent back: straight on 98%, 45 degrees 96%, 60 degrees 90%, flat 86%, heavy spin 89%, all mixed 93%.

Rules check (fr3/RULES.md): Rally 1, 2 and 3 have all been sim-only. The rules say to stop and tell the user after two versions in a row without a real run, so the next step is not Rally 4. Still needed before any real rally: a real-arm goal number and the user's OK on base turning and no soft joint walls (step 1); deploy.py, a runner with debug recorder and shadow mode, and a passing keep-out gate (step 8). Not measured yet: your reach, aim and spin.
