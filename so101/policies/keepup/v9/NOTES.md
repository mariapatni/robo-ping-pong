---
title: A paddle that barely bounces
date: 22 Oct 2026
trained: +14.7M steps from v5 (stopped at 34.7M; best at 22M kept, mean 172.7 s of 300)
---

v5 fine-tuned for the real printed paddle as it actually behaves: a hanging ball tapped from rest rose only 1-3 cm (hw.string_bounce, 22 Oct), so the bounce has to come from the stroke - speed and follow-through - not the surface.

## What changed from the previous version
- `--plant dead` (KeepUpConfig.dead): restitution 0.25-0.45 (v8: 0.50-0.75), 150 mm printed paddle, camera noise 6 mm and 1-2 decisions late.
- Target apex band 12-30 cm (was 20-35): a 20-35 cm apex off a dead face needs the paddle rising at over 1 m/s at contact.
- Starts from v5 again, not v8: v8's fine-tune only lost ground (its best evaluation was its starting point, v5 on the new plant: mean 94.7 s of 300; after 16M steps at lr 3e-4, ~55 s). Lower learning rate this time, 1e-4 tapering to 1e-5.
