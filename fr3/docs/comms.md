# Talking to the FAIRINO FR3

Researched 2026-11-24 against controller software V4.0.2 (SDKs) and V4.0.1 (manuals). The robot was
not connected. Nothing here was measured on an arm unless it says so.

Tags: **[src]** read in vendor source, **[doc]** vendor manual only, **[user]** one user's report,
**[?]** not verified. Sources are numbered at the end.

## The answer

```
 policy 50-100 Hz              one streamer thread, 125 Hz                 controller
+----------------+  newest   +---------------------------+  ServoJ    +------------------------+
| network        |  target   | mailbox -> limiter        |  UDP 20007 | queue -> one point per |
| camera, ball   |---------->| (pos, speed, accel)       |----------->| cmdT -> joint servos   |
+----------------+           | watchdog, fault checks    |  8 ms      +-----------+------------+
        ^                    | caps the queue, no bursts |                        |
        |                    +------^--------------------+                        |
        |  robot state, robot clock |   CNDE state, TCP 20005, 8 ms then 1-4 ms   |
        +---------------------------+---------------------------------------------+
   start, stop, modes, fault reset: XML-RPC 20003, because it returns an error code
   e-stop, joint limits, safety speed, collision stop: in the controller, never in our code
```

**Stream ServoJ over UDP 20007 at 8 ms, bracketed by ServoMoveStart / ServoMoveEnd sent over XML-RPC,
with our own CNDE reader for feedback. Do it with `fr3/comms`, not the vendor Python SDK.** The wire
format is plain text and the code is standard-library Python, so it runs on this Mac.

Why not the obvious alternatives:

- **Forgetting ServoMoveStart costs about 2 s.** An FR5 owner measured 2.113 s from command to motion
  without it and **0.158 to 0.278 s** with it (firmware 3.9.8, ROS 2 at 125 Hz) [user, 12]. An FR20
  owner saw one ServoJ write take 20 s without it [user, 13]. The official ROS 2 driver still
  omits it in V4.0.2 [src, 5].
- **0.16 to 0.28 s is the only latency figure found, and it is too slow for ping-pong.** It includes
  ROS 2, XML-RPC and a trajectory controller, so the arm alone is faster by an unknown amount. Test 2
  below settles this first. If UDP ServoJ cannot get under about 60 ms, the fallback is ServoMIT.
- **The vendor Python SDK retries forever.** Every XML-RPC motion call is `while flag: try ... except
  socket.error: flag = True` with no timeout, so after a network hiccup it can replay an old point
  [src, 1: Robot.py 4142-4147]. Its UDP path prints a line to the terminal per packet
  (Robot.py 1118) and its state reader drops samples (section 3).

## 1. Every way in

| Way | Transport | Period | Blocks? | macOS arm64 | Use it for |
|---|---|---|---|---|---|
| **ServoJ, UDP** | text datagram, UDP 20007, since 3.9.4 [doc 8] | cmdT, see below | no, no ack by default [?] | yes, plain sockets | **the stream** |
| ServoJ, XML-RPC | HTTP POST, TCP 20003 | same | one round trip, returns error code [src] | yes | first tests, as it reports errors |
| ServoJ, TCP | same text, TCP 8080; C++ only (`comType=2`) [src 2] | same | reply per frame [doc 7] | yes | alternative: ordered, and covered by stop-on-disconnect |
| ServoJ, 1-10 points | XML-RPC or UDP, since 3.9.9 [src] | same | as above | yes | replaying a recorded path |
| ServoCart | XML-RPC only in Python and C++ [src] | 1-16 ms [doc] | round trip | yes | no: policy already outputs joints |
| ServoJV (joint speed) | XML-RPC or UDP cmd 1337, since 3.9.6 | 1-16 ms [?] | as ServoJ | yes | maybe; stream-stop behaviour unknown, riskier |
| ServoJT (torque) | XML-RPC or UDP cmd 1200 | 1-8 ms [src] | as ServoJ | yes | not yet, section 2 |
| ServoMIT (PD + torque) | XML-RPC or UDP cmd 1336, since 3.9.6 | 1-8 ms [src] | as ServoJ | yes | fallback if ServoJ is slow |
| MoveJ / MoveL / spline | XML-RPC or 8080 | n/a | MoveJ `blendT=-1` blocks, 0-500 ms blends [doc 7] | yes | going to the start pose |
| CNDE output (state) | binary, TCP 20005 [src]; UDP 20006 also named [doc 9] | 1-200 ms [doc]; SDKs allow 4-1000 ms [src] | stream | yes | **feedback** |
| CNDE input registers + Lua ServoJ | same socket, then a program on the controller | input 1 ms [doc 9] | no | yes | interesting: timing lives on the controller. Lua loop rate unknown [?] |
| Old state port | TCP 20004, replaced by 20005 in the SDK [src 1] | settable | stream | yes | only firmware too old for CNDE |
| C++ SDK | all of the above | | | source is public; CMake has Windows and Unix branches only; not built here [?] | if Python jitter proves too much |
| Python SDK | all of the above | | | **yes on 3.11 and 3.12** (below) | checking our client against it |
| Java / C# SDK | all of the above | | | Java probably; C# targets .NET Framework [?] | no |
| ROS 2 driver | C++ SDK, XML-RPC ServoJ | `update_rate: 100` Hz with `cmdT` 0.008 [src 5] | yes | no, ships a Linux `.so` | no, see below |
| Modbus TCP slave | registers: IO, start/stop, modes [doc] | polling | | yes | buttons, not motion |
| EtherNet/IP, Profinet, EtherCAT, CC-Link | optional mini-PCIe card in the box [doc 11] | card-dependent | | no, needs a PLC master | no |
| Lua / teach program | runs on the controller | | | web page | dead-simple routines |

Port list, plaintext unless TLS is turned on: 20003 XML-RPC, 20005 CNDE, 20007 UDP commands, 8080 TCP
commands, 8082 file upload, 20002/8083/20004 older state ports. Default address 192.168.58.2 on the
button-box port, 192.168.57.2 on the user port [doc 10]. None has a password unless TLS is enabled.

**cmdT.** SDK comments say "recommended 0.001 to 0.0016" for ServoJ and "0.001 to 0.016" for ServoCart,
default 0.008 [src]. Since the ServoJ default is outside its own range, 0.0016 is almost certainly a typo
for 0.016 [?]. Vendor examples use 8 ms, and 16 ms for UDP [doc].

**macOS.** `Robot.py` is readable pure Python; the `.so`/`.pyd` files beside it are only Cython builds of
it, for Linux x86-64 and Windows. Run here: it imports on Python 3.11 and 3.12 on this M2 once
`python-mbedtls` is installed (needed since 4.0.0 even with TLS off). On 3.13 that package failed to build. It
also has one Windows-only bug: the socket-error handler reads `e.winerror`, which does not exist on a Mac
(Robot.py 1856). Its only sign of trouble upstream is an unanswered issue [14].

**ROS 2 driver.** It declares 8 ms per point but runs at 10 ms, so the controller can run out of points
every cycle, and it skips ServoMoveStart. The finite-number check misses joint 6 [src 5; user 13].
The C++ SDK under it opens a new TCP connection per XML-RPC call [src 2]; a user ran out of sockets that way [15].

**The SDKs disagree on the UDP text.** This matters, because a wrong frame may be ignored silently:

| | ServoJ joints | cmd id | decimals | ServoMoveStart |
|---|---|---|---|---|
| C++ 24cb86b | `{..},{..}` | 376 | 3 | `(filter,{gains})` |
| C# f0de92d | `{..},{..}` | 376 | 3 | `()`: arguments dropped |
| Java 6d7f7d7 | `{..},{..}` | **476** | 3 | `(filter, g1, ... g6)` |
| Python ac543e9, one point | flat | 376 | 4 | `()`: **filter and gain arguments are dropped** |
| Python, multi-point | `{..},..,{..}` | 376 | 3 | as above |
| PDF V4.0.1 | flat, no id field | 376 | 3 | |

So: send ServoMoveStart by XML-RPC, try `flat=False` first, confirm with `servoJ_cmd_num`, then `flat=True`.

## 2. What happens to a ServoJ point

| Question | What is known |
|---|---|
| acc, vel, filterT, gain arguments | "not yet open": ignored [src, doc]. Speed is position step divided by cmdT [doc 6] |
| The real tuning knobs | `ServoMoveStart(filtertime ms, gain[6])`, new in 4.0.1; -1 means default, the example uses 20 to 22 [src, doc]. A global filter, 0 to 200 ms, default 0, **adds to** it [doc]. Global acceleration smoothing also exists. Filter time is delay: keep both at 0 for ping-pong |
| Buffering | There is a queue. `motion_queue_len` reports it; the vendor example keeps it under 50 and tops up by at most 10 [src]. Every queued point adds one cmdT of delay. `MotionQueueClear()` empties it. Error 204 = queue full [doc] |
| Interpolation | Not documented. The 1 ms inner loop is inferred from 1 ms CNDE and cmdT minima [?] |
| Late point | Not documented [?]. Expect the arm to stop at the last point and restart: a jerk, not a fault |
| Step too big | Manual: reach the target within cmdT or get joint overspeed [doc 6]. Codes: main 1, sub 23-28 = command speed over limit on axis 1-6 (resettable); sub 29 = measured speed over limit (**not resettable**); sub 30 = command and measurement too far apart (**power cycle**) [doc 16]. At 8 ms the 180 deg/s limit is **1.44 deg per point** |
| Outside joint limits | interface error 29 (ServoJ overrun), 32, or main 3 sub 1-6 (resettable) [doc] |
| Stream stops, no ServoMoveEnd | **Not documented. Test 6.** `SetRobotStopOnComDisc(port, on, 0-5000 ms)` stops the arm when a port drops, but covers only 8080, 8083, 20002 and 20004, not UDP 20007 or XML-RPC [src, doc 7] |
| UDP acknowledgements | `SetServoJRpyEnable(1)` (cmd 1220) turns on a reply saying whether each ServoJ was accepted [doc 7]. Default unknown [?]. Not in the Python SDK |
| Position resolution | 3 decimals over UDP in most SDKs: 0.001 deg per 8 ms is 0.125 deg/s of noise, per 1 ms it is 1 deg/s. We send 4 |
| Speed override | Not known whether it scales ServoJ [?]. On UR arms it does. Keep the pendant at 100 % and limit in our code, or test it |

**Torque (ServoJT) and MIT.** Sequence in the vendor examples: `ServoJTStart` or `ServoMITStart`, then
`DragTeachSwitch(1)`, then send at 1-8 ms, then the reverse [src]. The commands start from `GetJointTorques`, so
they appear to be total torque including gravity [?]. MIT adds position and velocity gains per joint
in the usual `kp*(q-q*) + kd*(v-v*) + tau` form [name implies it; not documented]. Guards: `checkFlag` 1 power, 2 speed,
3 both, with per-joint limits; errors 193/194 [doc]; a "ServoJT power detection" page that exists **only on
QX controllers** [doc 10]. Default `checkFlag` is 0: no guard.
Nothing found excludes the FR3. The SDK has joint-torque-sensor calibration calls but no list of which arms have such
sensors [?]. Nothing says what happens when a torque stream stops. With drag mode on, assume it falls or drifts.
**Not for first use.** Only with a bench support under the arm and after ServoJ is characterised.

## 3. Feedback

CNDE: connect TCP 20005, send a frame `5A5A | count u8 | type u8 | length u16 | data | A5A5`, little-endian. Type 1 sets
period and a comma-separated list of names; the reply carries the types; type 2 starts; type 4 is data [src, doc 9].
Up to 4096 bytes per frame.

| Want | Field | Note |
|---|---|---|
| Joint position, speed | `actual_joint_pos`, `actual_joint_vel` | deg, deg/s |
| Commanded | `target_joint_pos`, `target_joint_vel`, `last_servoJ_target` | latency = target vs actual |
| Torque, current | `actual_joint_torque`, `joint_driver_torque`, `actual_joint_current`, `target_joint_torque` | whether torque is sensed or from current: unknown [?] |
| Queue, count | `motion_queue_len`, `servoJ_cmd_num` (0-10000) | lost points show as a missing count |
| **Robot clock** | **`timestamp_us`** | u64 microseconds |
| **ServoJ timing** | **`servoj_time`** | five u64 ns: command number and issue, enqueue, dequeue, execute times (3.8.0 notes; exact order not given) |
| Health | `main_code`, `sub_code`, `emergency_stop`, `collision_state`, `safety_stop0/1_state`, `rbt_enable_state`, `robot_mode` | |

`servoj_time` is the best instrument on the robot: it splits delay into network, queue and servo. **Neither SDK can
read it**: their field lists omit it and the Python one has no 64-bit type. `fr3/comms` can.

Only `robot_time` (to the millisecond) reaches SDK users, and the one-byte frame counter is unused. The Python reader treats one
`recv` as exactly one frame, so whenever two frames arrive together **both are thrown away**
(Robot.py 104-130, 1864, loop at `_recv_robot_state_thread`). It also copies into a shared struct without a lock, so a
read can mix two samples. Manuals say CNDE data goes by UDP; both SDKs use TCP 20005 for everything.
The box supports PTP time sync (4.0+) [doc 10]; without it, fit offset and drift from `timestamp_us`.

## 4. Safety

| Thing | What the manual says | Set before the first stream |
|---|---|---|
| E-stop | Types 0 (power cut), 1a, 1b, 2. "Shutdown" types need the wide-voltage box [doc 10] | 1a. Press it once with the arm still, then once mid-move at 5 % |
| Protective stop | Category 0, 1, 2 from the safety inputs | category 1; wire a gate or button if there is one |
| Joint soft limits | FR3 default ±175, -265/+85, ±150, -265/+85, ±175, ±175 deg [specs.json] | ±20 deg around the start pose for the first day |
| Safety speed | TCP limit, "all modes", stop and alarm; applies to servo motion since 3.9.4 [doc 11]. `SetVelReducePara` adds per-joint limits, default 45 deg/s, since 3.9.8 | 250 mm/s, joints 45 deg/s, all modes |
| Collision level | 1 (touchy) to 10, per joint; strategy stop / pause / continue / drag / rebound | level 1-3, **stop**. Not rebound or gravity mode: they enter drag |
| Safety wall | plane from 4 points, 8 walls; alarms beyond it | table and the user's side |
| Interference box | cuboid or axis range, "stop" | box around the working volume |
| Reduced mode, joint torque limit | via safety inputs / functional safety | leave default |
| Payload and centre of mass | used for collision detection | **set the paddle's mass**; wrong values cause false trips |
| Robot speed page | caps TCP speed, TCP acceleration, joint acceleration | lowest, raise per test |
| Mode | 0 automatic, 1 manual. Manual is limited to 250 mm/s by default under functional safety | start in automatic at low limits; whether ServoJ runs in manual is unknown [?] |
| Ports | With "functional safety" on, SDK (20003) and CNDE control are **off by default** and must be enabled under Safety > Network security | if 20003 refuses, look here first |
| TLS | SDK and controller must agree, or the SDK refuses to connect [src] | off, on a private cable |
| Reset | `ResetAllError()` clears resettable faults only; 1-29, 1-30, driver and slave faults need a power cycle | never call it in a loop, as the examples do |

The network is unauthenticated: a direct cable only, robot on its own subnet, no Wi-Fi bridge. (The manual asks for an
industrial PC rather than a personal computer.) Our code checks fault flags and limits, and it is not a safety function.

## 5. Architecture, and who owns time

- **The controller owns time.** It eats one point per cmdT on its own clock. The Mac's clock differs by tens of parts per
  million, so the queue slowly fills or empties: 50 ppm is one 8 ms point every 160 s. The streamer watches `motion_queue_len`
  and skips a tick above `queue_max`. It never bursts to catch up. It does not yet prefill or refill a low queue: choose that after
  tests 3 and 4 show what starvation costs.
- **Policy 50-100 Hz, stream 125 Hz.** The policy drops a target in a mailbox; the limiter makes it smooth.
  Try 250 and 500 Hz only after test 3 passes: a shorter period shrinks the wait for the next slot by 4-6 ms on average, no more.
- **Limiter**: position, speed, acceleration (20 deg/s and 200 deg/s² by default), always able to stop at the limit.
- **Watchdog**: no target 100 ms: brake and hold. 500 ms: leave servo mode. Stale feedback 100 ms or 8 deg of tracking error: brake and leave.
  Any controller fault, stop, disable or manual mode: send nothing more.
- **Robot-side computer**: if the Mac's tail (below) causes starved points, move the streamer, not the policy, to a small
  wired Linux PC. Same code.
- **Ethernet cable, not Wi-Fi.** One dropped UDP point is one starved 8 ms slot; there is no resend.

## 6. Experiments on the real arm

Before each: someone at the e-stop, people out of reach, section 4 set, paddle mass set, joint 6 clear to turn,
start pose reached by MoveJ at 10 %. Joint 6 only until a test says otherwise. Stop on any fault and write down main/sub codes.
Use `timestamp_us` and `servoj_time` throughout, CNDE at 4 ms, then at 1-2 ms if accepted.

| # | Do | Amplitude | Pass | Fail means |
|---|---|---|---|---|
| 0 | Connect only. Read state for 60 s. Record software and controller versions (QX or LA), which CNDE fields and periods are accepted | none | 0 lost frames, p99 gap < 2 periods | wrong port, TLS, functional-safety lockout, or old firmware |
| 1 | ServoMoveStart by XML-RPC. Send the **current** position for 5 s by XML-RPC, then UDP braces, then UDP flat | 0 | rc 0; `servoJ_cmd_num` advances; joints move < 0.02 deg | frame shape not accepted |
| 2 | **Latency.** 30 steps of joint 6, random gaps 0.5-1 s, ramped at 20 deg/s. Cross-correlate commanded with measured; read the split from `servoj_time` | 2 deg | median < 60 ms, spread (p95-p5) < 15 ms | 60-100 ms: filter 0, gain up, smaller queue, 4 ms. Over 100: plan ServoMIT. Near 2 s: ServoMoveStart did not take |
| 3 | **Rate and jitter.** 0.5 Hz sine at 16, 8, 4, 2, 1 ms, 60 s each, UDP and XML-RPC | 2 deg | lost < 0.01 %, queue 1-4 with no drift, no speed dips to zero in `target_joint_vel` | use the fastest period that passes, one step back |
| 4 | **Dropped and late points.** Skip 1, 2, 5, 10 points on purpose; delay one by 10, 20, 50 ms; duplicate; swap two | 2 deg, 5 deg/s | no fault, peak measured acceleration < 2x normal | need a longer queue, or TCP 8080 |
| 5 | **Bandwidth**, one joint at a time: chirp 0.2-8 Hz. Amplitude falls so that speed stays < 30 deg/s. Six joints, three gains (-1, 15, 22), filter 0 and 8 ms | 3 deg, falling | -3 dB above 3 Hz on joints 4-6 and 2 Hz on 1-3; no audible buzz; delay flat | keep the default gain |
| 6 | **Stream stops.** While turning at 5 deg/s: stop sending (a) keep the sockets, (b) kill the process, (c) pull the cable, then (d) the same with the queue at 10 | 5 deg/s | arm stops within 100 ms and stays; record hold, fault or code; note whether ServoMoveStart is needed again | if it coasts or hums: add a Lua or 8080 stop-on-disconnect guard **before** any policy runs |
| 7 | **Our watchdog.** Kill the policy, freeze it, feed NaN, feed a 90 deg jump | 5 deg/s | hold at 100 ms, leave at 500 ms, jump shaped to 20 deg/s | do not run policies |
| 8 | **Edges, slowly.** Speed override 50 %; reach a soft limit at 2 deg/s; touch a foam block at 5 deg/s; e-stop mid-sine | 5 deg/s | each gives the documented code and stops | fix settings before going faster |
| 9 | **Clock.** Log `timestamp_us` against the Mac for 30 min | none | drift < 100 ppm, fit residual p99 < 2 ms | turn on PTP |
| 10 | Repeat 2, 3, 6 with two joints, then six, then at 60 deg/s | 5 deg | as above | stay at the last pass |

Then, and only then, a balance policy at 20 deg/s.

**Before the robot arrives**: the vendor's SimMachine (Docker or VMware, Google Drive link in [17]) runs the real
controller software and would answer tests 0, 1, part of 4 and 6. It was not downloaded: several GB from a file share, needs `--privileged`, and the
host requirement is x86 Ubuntu, so on an M2 it would run emulated with meaningless timing.

## 7. Code in `fr3/comms`

| File | What |
|---|---|
| `wire.py` | frames and fields, each tied to a vendor file |
| `client.py` | `Client`: limiter, watchdog, three transports, dry run by default. A non-loopback host needs `dry_run=False` **and** `confirm="at the e-stop"` |
| `fake_controller.py` | **mock**, 127.0.0.1 only. Verified and guessed parts are listed at the top |
| `latency_test.py` | the numbers below |

```bash
python3 -m fr3.comms.latency_test --quick                 # about 40 s, no dependencies
python3 -m fr3.comms.latency_test --out results.json      # about 3 min
uv run --isolated --no-project --python 3.12 --with python-mbedtls \
  python -m fr3.comms.latency_test --sdk /path/to/fairino-python-sdk/linux
python3 -m fr3.comms.fake_controller --verbose            # play with it
```

Check of the mock: the official Python SDK 4.0.2, unmodified, connects to it, decodes its state and streams ServoJ both ways.
That shows the mock matches the client side. It says nothing about how the arm behaves.

### Mac software ceiling on loopback, not the robot

M2 MacBook, macOS 15.6, Python 3.12.8, mock in a second process, 2026-11-24. **The Mac was never idle**: other jobs held the
load average at 16 (run A) and 100 and rising (run B) on 8 cores. These are numbers for a busy Mac, worse than its ceiling. Rerun alone. All
times ms, `p50 / p99 / max`. Raw: `fr3/comms/loopback_results.json`.

| One command, wait for the answer | Run A Hz | Run A | Run B Hz | Run B |
|---|---|---|---|---|
| UDP 20007 text | 3831 | 0.11 / 2.8 / 18 | 4048 | 0.11 / 2.3 / 30 |
| TCP 8080 text, kept open | 5184 | 0.10 / 2.0 / 20 | 7909 | 0.08 / 0.5 / 64 |
| XML-RPC, connection kept | 1134 | 0.56 / 6.0 / 16 | 2130 | 0.27 / 4.5 / 34 |
| XML-RPC, new connection each call (C++ SDK) | 489 | 1.51 / 9.7 / 22 | 662 | 1.28 / 4.4 / 126 |

| Fixed rate, run A, 10 s | Sent | Lost | Ticks missed | Gap between points as received |
|---|---|---|---|---|
| UDP 125 Hz | 1233 | 0 | 1.4 % | 7.98 / 15.9 / 20 |
| UDP 250 Hz | 2433 | 0 | 2.7 % | 4.01 / 10.8 / 18 |
| UDP 500 Hz | 4693 | 0 | 6.1 % | 2.01 / 6.7 / 23 |
| UDP 1000 Hz | 9103 | 0 | 9.0 % | 1.00 / 3.9 / 15 |
| XML-RPC 125 Hz | 1242 | 0 | 0.6 % | 8.02 / 12.0 / 19 |
| XML-RPC 250 Hz | 2301 | 0 | 8.0 % | 4.06 / 11.2 / 46 |
| XML-RPC 500 Hz | 4220 | 0 | 15.6 % | 2.08 / 6.2 / 20 |

- Flat out: 22511 UDP ServoJ/s sent, none refused, but only 16875 of 25000 reached the mock: an unpaced sender overruns the receiver
  without any error. Never stream unpaced.
- Official Python SDK, same mock: XML-RPC ServoJ 0.99 / 4.5 / 11; UDP ServoJ 0.04 / 1.4 / 4 with output captured. It prints
  135 bytes per point, so a slow terminal would be slower.
- CNDE from the mock: 8, 4 and 1 ms asked, 0 frames lost, p50 gap 7.96, 3.99, 0.98. The mock's own timer is in these.
- Watchdog, as coded: silent policy ended in 0.51 s, dead feedback 0.10 s, fault, manual mode or disable within 0.02 s. With the Mac at load 100 it
  once tripped on stale feedback: the Mac was late, not the mock. That is the right reaction.
- The limiter held 180 deg/s, 1500 deg/s² and the joint limits exactly over 90,000 random steps.

**What it means.** The transport is not the bottleneck: UDP manages thousands of commands a second against the 125 needed. The **scheduler** is:
on this busy Mac about 1.4 % of 8 ms ticks were missed and the gap between points reached 20 ms, which drains a queue of 1-2 points. Run
nothing else on the Mac, keep 2-3 points queued (16-24 ms of delay; not coded yet), or put the streamer on a small wired Linux PC. Going faster than 125 Hz from a busy Mac misses more
ticks (2.7 % at 250, 6 % at 500, 9 % at 1000).

## Not known until the arm is on the bench

1. True command-to-motion delay, and how much of it is queue, filter and servo.
2. What the arm does when points are late, missing, or stop.
3. Which UDP text this firmware accepts, whether it acknowledges, and the smallest cmdT it really honours.
4. Which software version and controller type (QX or LA) this FR3 has. UDP ServoJ needs 3.9.4; gains and filter 4.0.1.
   The manuals never define QX and LA.
5. Per-joint bandwidth, and whether the gain argument is safe at 22 on an FR3 (the example is not model-specific).
6. Whether speed override scales ServoJ, and whether ServoJ runs in manual mode.
7. Torque and MIT: gravity convention, stream-stop behaviour, FR3 availability.

## Sources

1. Python SDK, [Robot.py at ac543e9](https://github.com/FAIR-INNOVATION/fairino-python-sdk/blob/ac543e974e9a622ee22f3b1a86242ba09d64c7cc/linux/fairino/Robot.py) (V4.0.2, 2026-11-24; line numbers are in this file): FrUdpClient 747, send_data 1117, FRCNDEClient 1731, period check 2405, ServoMoveStart 3991, ServoJ 4100, multi-point 4218, ServoJT 4415, SetRobotStopOnComDisc 18028, ServoMIT 18896, SetVelReducePara 19663. [Examples](https://github.com/FAIR-INNOVATION/fairino-python-sdk/tree/ac543e974e9a622ee22f3b1a86242ba09d64c7cc/linux/example): servo_Time_test, ServoJMultiPos_test, ServoMITtest
2. C++ SDK, [robotMotion.cpp at 24cb86b](https://github.com/FAIR-INNOVATION/fairino-cpp-sdk/blob/24cb86bc1b5868357c6277761c48f21e3d87954b/libfairino/src/src/Robot/robotMotion.cpp), [robot.cpp](https://github.com/FAIR-INNOVATION/fairino-cpp-sdk/blob/24cb86bc1b5868357c6277761c48f21e3d87954b/libfairino/src/src/Robot/robot.cpp) 1450-1505, [robot.h](https://github.com/FAIR-INNOVATION/fairino-cpp-sdk/blob/24cb86bc1b5868357c6277761c48f21e3d87954b/libfairino/src/include/Robot-EN/robot.h) 354-413, [FRCNDEClient.cpp](https://github.com/FAIR-INNOVATION/fairino-cpp-sdk/blob/24cb86bc1b5868357c6277761c48f21e3d87954b/libfairino/src/src/CNDE/FRCNDEClient.cpp)
3. Java SDK, [Robot.java at 6d7f7d7](https://github.com/FAIR-INNOVATION/fairino-java-sdk/blob/6d7f7d711b6936d725d7bc8160e94f3849e9cad7/fairino_Java_SDK-maven/src/main/java/fairino/Robot.java) 2024-2061
4. C# SDK, [FRRobot.cs at f0de92d](https://github.com/FAIR-INNOVATION/fairino-csharp-sdk/blob/f0de92d3f7474e3668a96ebce80f30c8a8f7abb0/src/FRRobot/FRRobot.cs) 2280-2310
5. ROS 2, [fairino_hardware_interface.cpp at eea6fb8](https://github.com/FAIR-INNOVATION/frcobot_ros2/blob/eea6fb85abd4f3d6beb5913eaab37bf2161a220b/fairino_hardware_v4_0_2/src/fairino_hardware_interface.cpp) line 196, [ros2_controllers.yaml](https://github.com/FAIR-INNOVATION/frcobot_ros2/blob/eea6fb85abd4f3d6beb5913eaab37bf2161a220b/fairino3_v6_moveit2_config/config/ros2_controllers.yaml)
6. [Manual 4.0.1, coding](https://fairino-doc-en.readthedocs.io/latest/CobotsManual/coding.html) (Servo motion in joint space); [base](https://fairino-doc-en.readthedocs.io/latest/CobotsManual/base.html) (filter time and position gain, 7.13)
7. [Command protocol PDF V4.0.1](https://fairino-doc-en.readthedocs.io/latest/_downloads/8111110bc2f62d9fc04a4a9c346359b9/Collaborative%20Robot%20Controller%20Communication%20Command%20Protocol%20User%20Manual.pdf): 1.1, 2.1, 2.5, 2.32-2.46, 5.1.37, 9.2.2
8. [Python SDK version notes](https://fairino-doc-en.readthedocs.io/latest/SDKManual/PythonVersionIntro.html), [C++](https://fairino-doc-en.readthedocs.io/latest/SDKManual/CPPVersionIntro.html), [Python movement](https://fairino-doc-en.readthedocs.io/latest/SDKManual/PythonRobotMovement.html), [C++ movement](https://fairino-doc-en.readthedocs.io/latest/SDKManual/CPPRobotMovement.html), [interface error codes](https://fairino-doc-en.readthedocs.io/latest/SDKManual/errcode.html)
9. CNDE [introduction](https://fairino-doc-en.readthedocs.io/latest/RobotCommunication/cnde_introduction.html), [protocol](https://fairino-doc-en.readthedocs.io/latest/RobotCommunication/cnde_protocol.html), [functions](https://fairino-doc-en.readthedocs.io/latest/RobotCommunication/cnde_func.html), [registers](https://fairino-doc-en.readthedocs.io/latest/RobotCommunication/cnde_register.html)
10. [Safety](https://fairino-doc-en.readthedocs.io/latest/CobotsManual/safety.html), [installation](https://fairino-doc-en.readthedocs.io/latest/CobotsManual/installation.html) (ports)
11. [Software release notes](https://fairino-doc-en.readthedocs.io/latest/CobotsManual/version_intro.html): 3.8.0 ServoJ timestamps, 3.9.4 safety speed on servo, 4.0.1 filter and gain
12. [frcobot_ros2 issue 39](https://github.com/FAIR-INNOVATION/frcobot_ros2/issues/39), 2026-08-26, FR5; no replies, not confirmed by anyone else
13. [frcobot_ros2 issue 32](https://github.com/FAIR-INNOVATION/frcobot_ros2/issues/32), 2026-06-10, FR20, software 3.9.5, V3.9.25-QX
14. [python-sdk issue 19](https://github.com/FAIR-INNOVATION/fairino-python-sdk/issues/19) (macOS)
15. [cpp-sdk issue 5](https://github.com/FAIR-INNOVATION/fairino-cpp-sdk/issues/5) (sockets used up by ServoJ)
16. [Manual appendix 1, fault table](https://fairino-doc-en.readthedocs.io/latest/CobotsManual/appendix.html)
17. [SimMachine Docker](https://fairino-doc-en.readthedocs.io/latest/VMMachine/controller_docker_machine.html), [downloads](https://fairino-doc-en.readthedocs.io/latest/download.html)
