---
title: The real arm's paddle and camera
date: 22 Oct 2026
trained: +17.5M steps from v5 (stopped at 37.5M for v9; best checkpoint kept)
---

v5 continued on the plant the real arm has now (`KeepUpConfig.real`, `--plant real`).

## What changed from the previous version
- Starts from v5 (the best: 70% of drops kept up 60 s), not v7.
- The printed 150 mm STag paddle, bare PLA, in place of the 110 mm rubber one. Restitution unmeasured: drawn from 0.50-0.75 (was 0.78-0.90).
- Ball as the STag-calibrated camera sees it: 6 mm noise (was 2 mm), 0.10 m/s velocity noise, observed 1-2 decisions late (was 0-1).
- Still not modelled: the ~3 deg hidden joint play and gravity sag the calibration found, and the servo lag measured when mirroring (0.1-0.27 s).
