# Pose-free bouncing with a locked joint: exploration (2026-12-12)

Four agents explored this. Nothing in the repo was changed, nothing was trained, and the robot and cameras were not touched.
Scratch scripts: /private/tmp/claude-501/s/228417829248/scratchpad (axes.py, shake*.py, freeze_eval.py, render_bench.py, align.py, mps_bench.py).

## 1. Locking a joint

The FR3 has 6 joints, so there is no joint 7. The joint that "twists the whole arm" is **j1 (base)**. Lock j1, never j6.

- **Joint roles** (measured, IK Jacobian at both homes, racket at -90 deg):
  - j1 and j5 spin the paddle about its own normal.
  - j6 is a pure tilt axis.
  - A round paddle needs 5 DOF. The spare one is a j1/j5 mix.
  - Freezing j6 makes the solve singular (condition ~1e8) and removes one of the balancer's two tilt axes (hybrid.py moves j4 and j6).
- **The shaking is commanded, not the arm.**
  - The arm's own motion between 3 and 20 Hz is smaller than the commanded motion; above 10 Hz it is at most 0.04 deg.
  - Today's runs 20261212-171653 and -171805 (bounce6): on the switch to DONE, the paddle target jumped 52 mm sideways in 50 ms. The base swung about 10 deg at about 200 deg/s, with j5 mirroring it.
  - The cause looks like sideways speed carried into the glide home (core.py ~872). This is inferred from the code.
  - The current IK holds the paddle's spin fixed, so every sideways move swings the base and j5 cancels it (correlation -0.94 to -1.00).
- **Cost of the lock** (sim, measured, 32 tries x 30 s, bounce6, mean/median hits; standard error ~5):

  | World | Baseline | j1 frozen | j5 frozen |
  |---|---|---|---|
  | R5 | 47.5 / 70 | 45.1 / 70 | 55.9 / 71 |
  | R5_OFF | 33.5 / 28 | 34.2 / 26 | not run |

  The differences are within noise. The sideways reach then comes from j5 (~16 deg).
- **To do:**
  1. A 5-DOF IK with j1 removed, keeping `_Jinv` consistent.
  2. A tight j1 box in comms/client.py (home +-2 deg).
  3. Zero the sideways speed on DONE.
  4. Re-run the sim check and `fr3.bounce.safety`.
- **Also seen:**
  - The toss asks for 215-280 deg/s against a 180 deg/s cap.
  - The tick runs 11.4 ms median, not the 10 ms the code assumes.

## 2. A policy that doesn't need the pose

| Option | Verdict |
|---|---|
| (a) Full frames -> diffusion -> joints | Last, probably never. 30-80 ms inference on the M2 on top of ~125 ms of rig latency. No published fast ball task did it zero-shot. Diffusion's strength (several good answers, human demos) buys nothing here: the sim teacher has one answer. |
| (b) Image crops -> student copied from a sim teacher (DAgger) | Second. Needs rendering (works, below), a GPU to train comfortably. |
| **(c) Ball pixel tracks + paddle keypoints from each camera + joints -> small temporal net -> joint chunks** | **First.** No extrinsics, no 3D filter. Reuses the Ball eye finder. Trains on CPU at today's speed, since the sim already projects pixels. This is the Pixel2Catch recipe (2026) extended to 2 cameras. |

- **Prior work.** Every working fast ball system reduces the image to a ball detection first:
  - DeepMind table tennis 2024: ball detector, 50 Hz, ~100 ms latency like ours.
  - Pixel2Catch 2026: one camera, box centre and size only.
- **If diffusion is wanted later:** a one-step distilled version (Consistency Policy, OneDP) with real-time chunking.

**Plan (each stage must pass in sim first):**
- **S0. Lock j1.** Teacher must reach >= 85% of unlocked hits, with 0 guard refusals.
- **S1. Teacher on true state.** This is the ceiling for the student.
- **S2. (c) behaviour cloning, nominal cameras.** Pass at >= 50% of the teacher's hits.
- **S3. (c) + DAgger, cameras randomised (+-10 cm, +-8 deg), noise, gaps.** Pass at >= 80% of the teacher's hits, dropping <= 15% when a camera moves mid-run.
  - Headline test: bounce6 with a 2 cm / 2 deg calibration error collapses; the student shouldn't.
- **S4. Keep-out gate.** 128 tries per world, 0 refusals.
- **S5. Real shadow run.** Compare student and bounce6 targets on the same frames. Repeat after nudging a camera.
- **S6. First live run,** at reduced reach.
- **S7 (optional). (b)** with renders.

**New perception needed:** marks on the paddle rim. Without paddle keypoints the network can't tell a camera move from a ball move.

## 3. Making the sim look like the cameras

- **Measured:**
  - MuJoCo renders from the calibrated camera poses. A ball lands within ~6 px of the controller's projection.
  - Two-camera pairs render at 150-237/s (RGB, no shadows), on a heavily loaded machine.
  - The sim's own physics runs at ~10x real time.
- **Recommended over a room splat:** a still background plate per calibration session (median of recorded frames, stays in out/), with the arm, racket and ball rendered over it.
  - Then add blur (~10 px at 3 m/s), noise and gain jitter.
  - Undistort the real frames to match the pinhole renders (k1 ~ -0.36).
  - Crop around the paddle rather than downscaling; the ball is ~16 px across at full size.
- **Real data on disk:** ~21k bounce frames, ~19k balance frames, 34k two-camera roll-off frames, 2.6k labelled.
- **Compute:**
  - M2, 16 GB, MPS works: ~600 samples/s at 128 px for a toy encoder (measured).
  - ~500 episodes/h per process (guessed).
  - A pixel policy takes ~1 day on the Mac; a rented GPU would be ~10x faster (guessed).
- **Privacy and licence:** room pictures stay in out/. Shared renders use `safe=True` (FAIRINO meshes have no licence).
