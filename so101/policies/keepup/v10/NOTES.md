---
title: The ball on a string, everything uncertain made wide
date: 22 Oct 2026
trained: +20M steps from v9's best (training)
---

v9's best (22M steps) trained on the rig the real arm has: the ball hanging on a string, at rest, to be bounced up off it again and again.

## What changed from the previous version
- The string world (KeepUpConfig.string): the ball hangs on a 0.30-0.70 m string, its bottom 5-12 cm above the face's nominal height, and starts at rest. A rope constraint: slack, nothing; taut, the ball is held to it and loses its outward speed. The policy must start every rally itself; a try ends when 3 s pass without a bounce.
- Servos as measured on the real arm (taps on the hanging ball, fitted to the encoder traces at 2.8 mm rms): every command 45-65 ms late, torque 60-80% of the STS3215's 2.94 N m - the motion is torque-limited, the position gains did not matter.
- The ball as the real 30 fps camera delivers it: frames at a random phase, 33-70 ms old, velocity differenced between the last two, 6 mm per-episode bias plus 1.5 mm per-frame jitter.
- Dead paddle as v9: restitution 0.25-0.45, apex band 12-30 cm.
- `--plant wild` (KeepUpConfig.wild): rather than trusting each measured number, every uncertain one is drawn wide, past what the real arm was measured to do on both sides (the user's call): restitution 0.15-0.65, command delay 30-120 ms plus the lift's 75 ms hesitation on half the episodes, torque 40-100%, servo gains 0.5-2x, camera 20-120 ms old with 10 mm bias and 3 mm jitter, string 0.25-0.9 m hanging 4-15 cm above the face.
- The real shoulder lift starts 75 ms late on about half its strokes (55 vs 125-130 ms, measured 22 Oct); the sim does the same.
- Exploration noise reset to 0.3 on start (v9's had shrunk to ~0.02): hitting a ball that hangs still is new and has to be found.
