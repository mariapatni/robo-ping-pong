# FAIRINO FR3 model

`fr3.xml` (arm + paddle) and `scene.xml` (coffee table, room, ball, cameras, keyframes) are generated:

    .venv/bin/python -m fr3.sim.build     # from fr3/sim/spec.py
    .venv/bin/python -m fr3.sim.check     # compare with published numbers

## Source of the meshes and link numbers

| | |
|---|---|
| Repository | https://github.com/FAIR-INNOVATION/frcobot_ros2 (FAIRINO's own organisation) |
| Commit | `eea6fb85abd4f3d6beb5913eaab37bf2161a220b`, read 2026-11-24 |
| Files | `fairino_description/urdf/fairino3_v6.urdf`, `fairino_description/meshes/fairino3_v6/*.STL` (7) |
| Licence | **None stated.** No LICENSE file; `fairino_description/package.xml` says "TODO: License declaration". Fine for our own use, ask FAIRINO before redistributing the meshes. |
| Changes | Welded and decimated in Blender from 113,242 to 16,100 triangles (`fr3/sim/decimate_meshes.py`). Visual only. |

Nothing downloaded was executed. Kinematics, limits, masses and centres of mass come from the manual:
https://fairino-doc-en.readthedocs.io/latest/CobotsManual/robot_brief_introduction.html (tables 2.1-1 and 2.4-1).

## It is the FR3 (3 kg), not its neighbours

DH 140 / 280 / 240 / 102 / 102 / 100 mm gives the datasheet's 622 mm reach, and the link masses
(2.24, 4.94, 2.29, 1.56, 1.56, 0.36 kg) are the manual's FR3 row. FR3-WMS and FR3-C share the geometry but are
lighter and run j1-j3 at 150 deg/s; FR3-WML has 425/395 mm links; FR5 is bigger. Check the nameplate.

## What was corrected

- **Centres of mass.** The URDF copies the manual's numbers, which are in DH frames (far end of each link), into
  URDF frames (near end). The upper arm's then sits 140 mm behind the shoulder, outside the part. `build.py` converts
  them, and the result falls inside each mesh. Anyone using FAIRINO's URDF for dynamics should fix this too. That the
  inertia tensors use the DH axes as well is inferred from this, not stated by FAIRINO.
- **j3 range.** URDF says 162 deg; the manual says 150 (soft) and 152 (hard) for the FR3. The manual is used.
- **Upper arm centre of mass.** Manual 139.49 mm, URDF 139.39 mm. The URDF value is used (0.1 mm apart).
- **Effort 150/28 N m** in the URDF is identical on FR3, FR5 and FR10, so it is not used as a torque rating.

## Not published, so assumed

Rotor inertia, joint damping, ball contact (tuned to the 30 to 23 cm table bounce, used for the paddle too), peak torque, servo bandwidth, the paddle, and how the arm stands at the table. See
`fr3/sim/spec.py`. Gravity is compensated in the model (as on the real arm once its payload is set).

World = the robot's base frame, arm playing towards +x. The base is bolted to the middle of a round coffee table;
the middle window is at +110 deg. Table, room and the `photo` keyframe are read off one private photo
(`fr3/docs/photos`, not to be published): named constants in `fr3/sim/spec.py`, to be replaced by a tape measure.
Textures in `textures/` are procedural. The room is visual only (group 1, no contact). The ball is white because the
arm's orange-red cap rings would fight an orange ball in colour tracking.

Collision uses primitives that the meshes stick out of by at most 6 mm. Geom groups: 1 room, 2 visual, 3 collision.
Site `base_mount` carries a force and a torque sensor (what the table feels). Keyframes: `home` (blade level), `photo`.
