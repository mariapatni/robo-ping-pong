# FAIRINO FR3: what it is and what that means for ping pong

Not the Franka FR3. Every number here is in `specs.json` in SI units with its source.
Researched 2026-11-24. Main source: FAIRINO *Collaborative Robot User Manual* V4.0.1 (2026-10-27).
All values are **spec** or computed: nothing has been measured on our arm.

Confidence: **M** official manual, **D** official catalogue, **U** official URDF, **R** reseller, **I** inferred.

## Key numbers (FR3 standard, V6)

| What | Value | Conf. | Source |
|---|---|---|---|
| Payload | 3 kg rated; 5 kg max within 60 mm of the flange | M | [install][i] 3.4.5 |
| Reach | 622 mm to the wrist point (280 + 240 + 102) | M D | [intro][m] |
| Repeatability | +-0.02 mm | M D | [intro][m] |
| Weight | about 15 kg (sample label: 14 kg) | M D | [intro][m] |
| Joint speed | 180 deg/s, all six | M D R | [intro][m], [reseller][r] |
| TCP speed | 1 m/s "typical" (no maximum published) | M D | [intro][m] |
| Joint acceleration | not published. 360 deg/s2 is the manual's load-curve setting | I | [install][i] 3.4.5.1 |
| Joint torque | not published. URDF 150/150/150/28/28/28 N m is a template | U | [URDF][u] |
| Flange | 50 mm circle, 4 x M6, 31.5 H7 bore, 6H7 pin = ISO 9409-1-50-4-M6 | M (ISO name I) | [drawings][d] |
| Tool power | 24 V, 1.5 A; 2 DI, 2 DO, 1 AI, 1 AO, RS485; M12 8-pin + 5-pin | M D | [install][i] 3.5.4 |
| Base | 128 mm dia, 4 x 6.7 mm on 110 mm, M6 8.8 at 10 N m, two 5 mm pins | M | [drawings][d] |
| Protection | IP54, IP65 optional; < 65 dB | M D | [intro][m] |
| Power use | 220 W average, 280 W peak; 48 V DC arm | D | [catalogue][c] p5 |
| Control box | 2 kW MINI, AC or DC, 245 x 180 x 44.5 mm, 2.1 to 2.5 kg | D | [catalogue][c] p6 |
| Network | 3 RJ45: EtherCAT (leave alone), 192.168.58.2 teach, 192.168.57.2 user | M | [install][i] 3.5.3 |
| Fieldbus | Modbus TCP/RTU built in; Profinet, EtherNet/IP, EtherCAT, CC-Link by card | D | [catalogue][c] |
| Servo period | ServoJ default 8 ms, 1 to 16 ms (doc typo, see below); state stream from 1 ms | M, range I | [SDK][s], [CNDE][n] |
| Reducer, motor | harmonic + in-house 48 V motors; ratio and joint mapping not published | I | Company Profile p12 |
| Base cable length | not found | - | - |

## Joints

| | J1 | J2 | J3 | J4 | J5 | J6 |
|---|---|---|---|---|---|---|
| Soft limit, deg | +-175 | -265 / +85 | +-150 | -265 / +85 | +-175 | +-175 |
| Hard limit, deg | +-179 | -269 / +89 | +-152 | -269 / +89 | +-179 | +-179 |
| Max speed, deg/s | 180 | 180 | 180 | 180 | 180 | 180 |
| Cat. 0 stop, rad | 0.47 | 0.60 | 0.56 | 0.29 | 0.10 | 0.06 |
| Cat. 0 stop, ms | 400 | 470 | 450 | 280 | 120 | 90 |

Stop figures: full stretch, full speed, max payload. A +-360 deg J6 is optional. A mirrored dual-arm FR3 flips J2 and J4 to -85 / +265.

## Kinematics

Standard (distal) DH, `T = Rz(theta) Tz(d) Tx(a) Rx(alpha)`, theta offsets 0.

| | a mm | d mm | alpha | mass kg | CoM in the link's own DH frame, mm |
|---|---|---|---|---|---|
| 1 | 0 | 140 | +90 | 2.24 | -0.05, -15.92, 2.26 |
| 2 | -280 | 0 | 0 | 4.94 | 139.49 (URDF 139.39), 0, 99.54 |
| 3 | -240 | 0 | 0 | 2.29 | 58.99, 0.08, 12.99 |
| 4 | 0 | 102 | +90 | 1.56 | 0.05, -2.33, 14.67 |
| 5 | 0 | 102 | -90 | 1.56 | -0.05, 2.33, 14.67 |
| 6 | 0 | 100 | 0 | 0.36 | -0.55, -1.11, -20.05 |

Checked on 2000 random poses: DH vs the official URDF 0.011 mm (the URDF types 240.01 for 240). DH vs `fr3/sim/models/fr3.xml` 0.000 mm.

**The URDF's mass centres are in the wrong frames.** It pastes the DH-frame digits into the near-end joint frames, so the upper arm's CoM lands 139 mm behind the shoulder. The STEP part centroids confirm the DH reading. `fr3/sim/build.py` already converts them. Inertia axes have the same issue (inferred).

Singularities: wrist (j5 = 0), elbow (j3 = 0, arm straight), shoulder (wrist point over the J1 axis). SDK guard defaults 10 deg, 50 mm, 100 mm. For a flat paddle keep j5 near +-90.

## Which FR3 do we own?

Read "Model" and "Disposition" on the arm's label.

| Variant | Label | Reach | Weight | Different |
|---|---|---|---|---|
| FR3 | Model FR3, no Disposition line | 622 | 14 (label) | 180 deg/s everywhere |
| FR3-WMS | Disposition WMS-AL | 622 | 10.5 | J1-3 150 deg/s, J6 +-360 |
| FR3-WML | Disposition WML-AL | 922 | 11.25 | J1-3 150, J6 +-360, +-0.05 mm, max 4 kg |
| FR3-C | Disposition C | 622 | 10 (manual 11) | J1-3 150, J5 0 to 355, +-0.05 mm, IP54, 22 A, connectors on the base |
| FR3MT | no label sample in the manual | - | - | URDF: J1-3 150, J5 0 to 350 |

Old V5 arms: label not documented; compare with the V6 STEP, or read the version in the web app.

## Ping pong

Kinematics only; paddle point 150 mm past the flange; all joints at 180 deg/s.

| | Can do | Needs |
|---|---|---|
| Up/down speed | 2.4 m/s median, 1.4 in the worst 10 % | 0.3 m/s to keep a ball up 0.3 m |
| Sideways | 2.6 median, 1.9 worst 10 % | 0.5 m/s to block a 4 m/s ball back |
| Away from base | 1.3 median, 0.7 worst 10 % | about 2 m/s for a drive |
| Reach | 0.80 m radius at full stretch, say 0.65 usable | table is 1.525 m wide |
| Payload | about 2.75 kg spare with a 0.25 kg paddle | CoG offset under 350 mm keeps full 3 kg |

Needed speed = (v_out - e v_in) / (1 + e), e = 0.8. "Worst 10 %" is the 10th percentile over random poses 0.3 to 0.65 m out and 0.05 to 0.6 m up.

Full speed takes 45 deg and 0.5 s of run-up at 360 deg/s2. A 15 deg flick reaches only 104 deg/s (58 %). **Acceleration is the limit, not top speed.** At that acceleration the joints need about 46/68/30/7/4/0.1 N m (sim inertias, no friction or rotor).

Biggest risks, in order:

1. **Speed caps in the settings.** The manual's screenshot shows 0.8 m/s, 2 m/s2, 360 deg/s2. A reduced-mode screenshot shows 36 deg/s and 0.2 m/s. Safety speed tops out at 1.5 m/s. The manual does not say whether these bind ServoJ.
2. **Joint acceleration is unknown.** Measure it, with supervision.
3. **Collision stop.** Ten levels; levels 1 to 3 want 10 to 30 % speed. Fast moves and a wrong payload setting cause false stops: enter paddle mass and CoG. Keep detection on.
4. **Stopping is slow.** Up to 0.60 rad and 0.47 s at full stretch. Keep people outside the swing.
5. **Reach.** One base covers about 1.2 m of the 1.525 m table width.
6. **Streaming.** In "functional safety" mode plain SDK ports are off by default. Feeding late ServoJ points at 8 ms will stutter.

## Conflicts between sources

- J3: manual +-150 (hard 152), URDF +-162. Use the manual.
- URDF speed 3.15 / 3.2 rad/s vs 3.1416. The WMS, WML and FR3-C URDFs also say 3.15 where the manual says 150 deg/s (2.618).
- URDF torques are identical in FR3, FR5 and FR10; FR3-C's say 110 / 63. Not data.
- Weight: 15 (manual, catalogue), 14 (label), 13.7 kg (sum of masses). FR3-C: 11 vs 10 kg.
- Link 2 CoM x: 139.49 manual, 139.39 URDF. WMS, WML, FR3-C masses differ slightly too.
- Manual DH tables for WMS, WML and FR3-C have columns a and d swapped.
- Flange threads 12.5 mm deep, yet the manual forbids bolts over 8 mm. Use 8 mm or less of engagement.
- ServoJ "recommended 0.001 to 0.0016 s" excludes its own 0.008 default; probably 0.016.
- AC box: narrow (176 to 264 V) and wide (100 to 240 V) look the same. **Check before using 120 V.**
- Fieldbus: built in (manual) or option card (catalogue). IP54 (manual) or IP65 (sample label).

## Check on the arm and controller

Model + Disposition + serial; arm weight and IP on the label; control-box input voltage and model; software line (QX or LA) and version; Safety > Robot speed; Safety > Safety speed; Safety stop mode; reduced mode; collision level per joint; joint soft limits; payload/CoG; base cable length; how many Ethernet ports.

[m]: https://fairino-doc-en.readthedocs.io/latest/CobotsManual/robot_brief_introduction.html
[i]: https://fairino-doc-en.readthedocs.io/latest/CobotsManual/installation.html
[s]: https://fairino-doc-en.readthedocs.io/latest/SDKManual/PythonRobotMovement.html
[n]: https://fairino-doc-en.readthedocs.io/latest/RobotCommunication/cnde_introduction.html
[c]: https://fairino-doc-de.readthedocs.io/3.9.3/_downloads/bd8a0e09a044448752c2d1bc3273832e/FAIRINO%20Product%20Catalogue.pdf
[d]: https://fairino-doc-en.readthedocs.io/latest/_downloads/676bc180d9c94bdd97a18355a4b83ee8/FR3%20Drawings.zip
[u]: https://github.com/FAIR-INNOVATION/frcobot_ros2/blob/eea6fb85abd4f3d6beb5913eaab37bf2161a220b/fairino_description/urdf/fairino3_v6.urdf
[r]: https://top3dshop.com/product/fairino-fr3-robotic-arm
