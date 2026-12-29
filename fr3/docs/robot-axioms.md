# Working with our FR3: rules learned the hard way

A running history. **Add to the bottom, never rewrite.** If a rule turns out wrong, add a new
entry that says so and points back. Each rule names its evidence: a conclusion in
`fr3/results/` or raw data in `out/fr3/comms/`.

Our arm: FAIRINO FR3, serial 124024-0012, controller **V3.9.25-QX**, web **v3.9.5**, box label
100-240 V.

---

## 2026-12-03 — first connection to first moves

### Getting connected

1. **The arm is at 192.168.57.2**, on the box's user network port. The Mac's USB adapter
   (AX88179A) is set to 192.168.57.10 / 255.255.255.0, no router. 192.168.58.2 is the teach
   port, where the web app lives. The third socket is EtherCAT: never plug a computer into it.
   *(fr3-robot-address)*
2. **No reply at all from an address means a different subnet, not a dead robot.** A silent
   cable with a good link light: try the other port's subnet before anything else.
   *(fr3-robot-address)*
3. **The box's lights only say the box is on.** The arm itself is powered *and enabled* when
   the LED at the end of the arm is steady green. Dark means no power to the arm.
   *(fr3-arm-powered)*
4. **Fault 5/1 = "active slave count error": the box cannot see the joint motors.** Every joint
   reads exactly 0.0 and joint reads return code 14. It is *not* resettable from software.
   Fix: switch off, reseat every connector (arm cable, button box, safety), switch on.
   *(fr3-fault-5-1, fr3-arm-powered)*
5. **A real restart is off for over a minute**, with the e-stop released *before* power on.
   If the box answers within seconds of a "restart", it never really went off.
   *(FAIRINO quick start; our 3-second observation)*
6. **The box takes 100-240 V**, so a US 120 V outlet is fine. *(fr3-box-120v)*

### Talking to it

7. **Read before you write.** `python -m fr3.comms.read_state` sends no motion and tells you
   versions, faults, mode, joint angles and stream timing. Run it first every session.
8. **This firmware is 3.9, not 4.0.** UDP ServoJ works; `ServoMoveStart()` takes no arguments
   (`legacy_start=True`); there are no per-joint servo gains. *(fr3-firmware-3-9)*
9. **Many SDK getters don't exist on 3.9** (`GetFirmwareVersion`, `GetRobotState`, ...: fault
   -506 "not defined"). `GetSoftwareVersion`, `GetRobotErrorCode`, `GetActualJointPosDegree`,
   `GetActualTCPPose` do work.
10. **The CNDE frame counter doesn't count on this firmware.** Our "lost frames" number is
    meaningless here; judge the stream by the gaps between frames (8 ms, p99 < 10 ms).
11. **Streaming (ServoJ) needs automatic mode, `Mode(0)`.** Put it back to manual, `Mode(1)`,
    when done. Jogging and hand-guiding work in manual. *(fr3-servoj-works)*
12. **Command to arm takes about 80 ms** at default settings, over XML-RPC and UDP alike.
    *(fr3-latency-real)*
13. **Torque, current and driver-torque fields are live but not in N m.** All three read the
    same small numbers (joint 2: about -0.05 folded, -0.2 at full reach, where the sim expects
    about 38 N m). Treat them as a signal with an unknown per-joint scale. Temperature reads 0.

### Faults and how out of them

14. **The arm shipped with joint 3 past its soft limit** (-155.7 vs -150): fault 3/3.
    *(fr3-joint3-past-limit)*
15. **While any joint is out of range, the box refuses streamed moves**, even moves back
    inside. `ResetAllError` does not stick; the fault comes straight back.
    *(fr3-joint3-jog-refused)*
16. **FAIRINO's own jog does work out of range.** `StartJOG(0, joint, dir, max_deg, vel%, acc%)`
    in manual mode (dir 1 = positive), stopped with `ImmStopJOG()`. The soft-limit fault clears
    by itself once the joint is back inside. Script: `fr3/comms/jog_tap.py`. *(fr3-first-move)*
17. **Hand-guiding (`DragTeachSwitch(1)`) is accepted even with a fault active**, and the arm
    holds its own weight. Turn it off with `DragTeachSwitch(0)`. *(fr3-first-move)*
18. **Never widen a soft limit to get out of a fault.** Jog or hand-guide back instead.
19. **Never clear faults in a loop.** Once, then read the code again.

### Moving safely

20. **Joint 5 at 0 deg is the wrist's singular point**: crossing it mid-stream raised fault 10
    ("singular pose") and stopped the move. Keep joint 5 at least 10 deg from 0 when streaming.
    *(fr3-wrist-singular)*
21. **A straight elbow (joint 3 = 0) is singular too.** Stop 10 deg short. *(fr3-full-reach-no-tip)*
22. **The sim's kinematics match the real arm within 0.6 mm** at two very different poses. So
    check every new path in the sim first, for self-contact, the table and singular points.
    *(fr3-zero-pose-matches, fr3-reach-matches-sim)*
23. **In the folded pose, joint 5 past +25 deg drives the hand into the upper arm** (sim).
    Negative joint 5 is open and lifts the hand. *(fr3-wrist-singular)*
24. **The e-stop freezes the arm where it is; it does not fold it back.** If the table starts
    to tip, hold the table first, then fold the arm.
25. **Every motion script checks first and moves only with `--go --confirm "at the e-stop"`.**
    It refuses if the arm isn't where the sim check was done, boxes every other joint to
    +-0.5 deg, and stops on any fault or tracking error.
26. **Slow first, small first.** 2 deg at 5 deg/s before 15 deg at 15 deg/s before full reach
    at 10 deg/s. Every step passed before the next one ran.
27. **With the arm held still at full level reach (hand 653 mm out), the table doesn't tip.**
    Fast moves are untested. *(fr3-full-reach-no-tip)*

### Working with vendor docs

28. **Don't guess argument order for a call that moves the arm.** Find it in FAIRINO's docs.
    If the wire order is still unclear, give the ambiguous arguments the same safe value
    (for `StartJOG`, max distance = speed % = acceleration % = 4), so any order is safe.
29. **FAIRINO's fault table is in the manual's appendix**, keyed by main and sub code:
    https://fairino-doc-en.readthedocs.io/3.9.2/CobotsManual/appendix.html

## 2026-12-03 — calibration step C (delay and servo response)

30. **Every joint answers a streamed target the same way: about 36 ms of pure delay, then a
    smooth first-order lag of about 47 ms**, with no overshoot. That is 80-90 ms to follow, all
    six joints alike, so it is a filter in the controller, not the motors. Model it as
    delay + lag, not as a springy 20 Hz loop. *(fr3-servo-measured)*
31. **The box's own target (`target_joint_pos`) shows a sent point 12-28 ms later**, seen back
    on the Mac; the joint then trails that target by about 63 ms. *(fr3-servo-measured)*
32. **The ServoJ timing stamps (`servoj_time`) read 0 on this firmware**, like temperature.
    The state stream itself is clean at 2 ms (p99 2.7 ms), and its robot clock does count.
33. **Two degrees at up to 20 deg/s, one joint at a time, is safe at the halfway pose** (elbow
    -79): all six joints, 3 minutes, no fault, back within 0.01 deg.
34. **Fit sim parameters by replaying real data through the sim, not by copying a fitted
    model's numbers.** The sim's 8 ms command ramp and 20 Hz loop already lag about 20 ms, so
    the measured 36 ms delay becomes 15.5 ms inside the sim. *(fr3-sim-servo-fitted)*

## 2026-12-03 — probes: late points, speed settings

35. **When streamed points stop coming, the box holds the last one.** The joint coasts to a stop
    through its lag. No fault for gaps up to 1 s. *(fr3-late-points-real)*
36. **When points resume after a gap, the arm lunges to catch up**, with no overspeed fault:
    a 2 deg jump played out at 28 deg/s. So the streamer, not the box, must ease back in after
    a gap. *(fr3-late-points-real)*
37. **The 360 deg/s² safety setting does not limit streamed moves.** Joint 6 reached about
    1800 deg/s². Our limiter is the only acceleration cap, so set it on purpose.
    *(fr3-speed-settings-real)*
38. **Our streamer now pulls its setpoint back when points are being lost** (`resync_after`,
    `resync_deg` in `fr3/comms/client.py`): if the box's own target stands still for 50 ms while
    ours is 0.3 deg away, the setpoint returns to the box's, at rest. Checked on the fake
    controller only; not yet on the real arm.
