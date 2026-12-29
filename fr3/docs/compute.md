# Where the FR3 control code should run

Measured and researched 2026-11-24. The robot was not connected, so no robot-side number here is measured.
How to talk to the controller is in `comms.md`; this page is only about which computer does it.

## Verdict

1. **This week: plug the FR3 into the MacBook.** Use it for bring-up and first tests, with you beside the arm.
   The Mac is fast enough, but **only if the servo thread asks for real-time scheduling**. That is
   a dozen lines of Python (`go_realtime` in `fr3/compute/jitter.py`), no root.
2. **Buy a small Linux box before the robot lives somewhere you don't.** Pick a refurbished
   **Dell OptiPlex 7080 Micro, about $296**, plus a $15-25 USB Ethernet adapter.
   The reason is not timing. It is cameras, sleep, the lid, two USB ports, and you being elsewhere.
3. **Never run the servo loop, the policy or the cameras' control path over Wi-Fi, Tailscale or the internet.**
   From afar you may watch, copy files and train. **The arm must not move unless a person is in the room at the e-stop.**

Not a Jetson, Pi or N150, and no GPU: see section 4.

## 1. What I measured on this Mac

13-inch MacBook Pro M2 (Mac14,7, 8 cores, 16 GB), macOS 15.6, on battery, low-power mode off, 20 s per run. Lateness = how long after
the ideal time the loop woke. *Lost* = late by a whole period, so that command never had a slot.

![jitter](../../out/fr3/compute/mac_jitter.png)

All times in microseconds, as p50 / p99 / p99.9 / max, then lost commands.

| Rate | Loop | As found (load 7-15) | Every core busy |
|---|---|---|---|
| 125 Hz | Python sleep | 1606 / 3680 / 9688 / 47002, **5** | 1544 / 12439 / 32446 / 62412, **64** * |
| | Python sleep+spin | 104 / 3670 / 15197 / 46922, **8** | 96 / 3567 / 23249 / 84570, **11** * |
| | C sleep | 1604 / 3127 / 7346 / 9478, **2** | 1650 / 12196 / 21125 / 45603, **93** * |
| | C sleep+spin | 1104 / 9204 / 20871 / 41722, **32** | 1103 / 8763 / 22833 / 72767, **31** * |
| | Python real-time sleep | 15 / 32 / 110 / 393, **0** | 6 / 13 / 17 / 43, **0** |
| | C real-time sleep | 5 / 22 / 31 / 53, **0** | 4 / 8 / 10 / 12, **0** * |
| 250 Hz | Python sleep | 803 / 997 / 3129 / 7021, **5** | 907 / 11200 / 21547 / 37865, **373** * |
| | Python sleep+spin | 0 / 784 / 11055 / 31174, **19** | 0 / 11669 / 43345 / 79312, **247** * |
| | C sleep | 803 / 1086 / 4487 / 7835, **6** | 853 / 10952 / 17039 / 26150, **370** * |
| | C sleep+spin | 302 / 383 / 2624 / 12719, **4** | 368 / 7743 / 14544 / 19689, **208** * |
| | Python real-time sleep | 4 / 11 / 18 / 39, **0** | 4 / 9 / 13 / 16, **0** |
| | C real-time sleep | 5 / 18 / 29 / 34, **0** | 3 / 8 / 48 / 133, **0** * |
| 500 Hz | Python sleep | 406 / 3122 / 9631 / 22405, **258** | 412 / 8296 / 17448 / 129259, **357** * |
| | Python sleep+spin | 0 / 1339 / 6238 / 32744, **66** | 0 / 7751 / 16071 / 30865, **282** * |
| | C sleep | 403 / 4609 / 14093 / 64285, **335** | 435 / 6781 / 13400 / 20741, **704** * |
| | C sleep+spin | 0 / 2034 / 9471 / 63808, **98** | 8 / 6839 / 14474 / 45909, **757** * |
| | Python real-time sleep | 4 / 21 / 32 / 117, **0** | 4 / 8 / 11 / 89, **0** |
| | C real-time sleep | 2 / 6 / 10 / 109, **0** | 3 / 7 / 11 / 23, **0** * |
| 1000 Hz | Python sleep | 208 / 1798 / 5032 / 41803, **355** | 221 / 2243 / 6926 / 15184, **1220** |
| | Python sleep+spin | 0 / 5 / 654 / 51295, **16** | 0 / 2677 / 9037 / 43341, **796** |
| | C sleep | 206 / 1267 / 3862 / 45326, **254** | 207 / 5572 / 12322 / 19392, **749** |
| | C sleep+spin | 0 / 36 / 2820 / 79680, **47** | 0 / 2830 / 9236 / 13689, **614** |
| | Python real-time sleep | 3 / 10 / 95 / 166, **0** | 4 / 10 / 86 / 140, **0** |
| | C real-time sleep | 6 / 18 / 37 / 109, **0** | 3 / 7 / 9 / 36, **0** |

Real-time sleep+spin: p99.9 at or under 2 us, max 12 us, 0 lost in every run, Python and C.
**All real-time runs together: 300,000 loops, 0 lost, worst 393 us.**

Reading it:

- Plain `time.sleep` is late by about 20 % of the sleep at the median (1.6 ms at 125 Hz): macOS groups timers to save power.
- Spinning does not help. The thread still gets pushed off the core. The language does not matter either.
- The real-time loops were at most 393 us late in these 20 s runs. macOS gives no guarantee, and 20 s cannot show a once-an-hour stall.

**Caveats.** *"As found"* was not idle: Chrome, other agents and a camera stream were running. *"Every core busy"* = my load
(`load.py`: renderer + 4-thread torch + 4 physics). Rows marked * also had other people's benchmarks running: load average 40-322, so
they are harsher than my load alone. The real-time Python rows ran later, at load 11-21. I re-ran plain Python at load 16-40 to compare fairly:
125 Hz 20 and 10 lost (sleep, spin), 250 Hz 113 and 41, 500 Hz 1180 and 690. The conclusion holds. My load also slowed their benchmarks.

**Network round trip on loopback (no cable, no robot), us, p50 / p99 / p99.9 / max**

| | As found | Busy (load 161) |
|---|---|---|
| UDP, 128 bytes, Python both ends | 202 / 696 / 3607 / 4862 | 411 / 5755 / 12936 / 28344 |
| XML-RPC `ServoJ` to a fake local server | 945 / 3340 / 7788 / 14291 | 1301 / 15145 / 28935 / 69647 |

Neither end was real-time here, so this is mostly scheduling again. It still says: don't send the stream by XML-RPC,
which agrees with `comms.md` (UDP 20007).

**Policy inference, one thread, us, p50 / p99 / p99.9 / max**

| Network | | Back to back | Once every 8 ms, as found | Once every 8 ms, busy |
|---|---|---|---|---|
| 24-256-256-6 | numpy | 8 / 9 / 15 / 34 | 86 / 567 / 1922 / 2142 | 76 / 371 / 845 / 849 |
| | torch | 20 / 35 / 220 / 29207 | 38 / 299 / 1160 / 1531 | 211 / 1006 / 2122 / 2851 |
| 64-512-512-512-6 | numpy | 24 / 60 / 150 / 495 | 34 / 215 / 889 / 3030 | 247 / 1027 / 2634 / 4284 |
| | torch | 46 / 57 / 85 / 214 | 131 / 1109 / 2296 / 2866 | 379 / 2037 / 4176 / 7629 |

Inference is far below an 8 ms period except in the worst busy case. **Compute power is not the problem. Put the network in its own thread,
and let the servo thread read its newest answer.** (The last load process may have ended before the final rows of "busy".)

## 2. What the vendor says that decides this

- **SDK platforms.** The GitHub repo has only `linux/` and `windows/` folders [1]; the repo description says Windows and Linux [2]. macOS is unsupported. In
  practice `Robot.py` is mostly plain Python, and `python-mbedtls` 2.10.1 has macOS arm64 wheels for Python 3.10-3.12 [3]. `comms.md` reports it imports on this M2.
  We use `fr3/comms` instead, which is plain sockets, so the Mac works.
- **Ports.** 192.168.58.2 is the button-box / pendant port (`ETH1` in the distributor guide); 192.168.57.2 is the user port on the box
  (`ETH0`) [4][5]. The SDK examples connect to **192.168.58.2** [6], and the manual suggests PC address 192.168.58.10 [4]. Whether the SDK
  ports answer on 57.2 too: not stated, test it. A third "robot" RJ45 must be left alone [4].
- **The manual contradicts itself about a PC.** Its cybersecurity section (7.4.2.1.1) says the controller port is "only used to connect to an industrial computer" and
  forbids a personal computer or a switch [7]. Its installation section (3.5.3) tells you to cable a computer, set to 192.168.58.10, to the **button-box port** (192.168.58.2),
  and never to use the robot's own default port. Read as: laptop on the button-box port is the documented setup path; a dedicated box is what they want for operation. *(Checked against the manual text 2026-11-24.)*
- **Servo timing.** `cmdT` default 8 ms, all vendor examples 8 ms; the "recommended 0.001-0.0016" is probably a typo for 0.016 [6]. **Tolerance to a late point is
  not documented.** There is a queue, so each spare point buys 8 ms of jitter cover and costs 8 ms of delay.
- **Losing the link mid-stream is not documented** [6][7]. Treat it as "the arm may not stop" until the unplug test.
- Remote mode can be entered and left only by hand at the controller [7]. Good: keep it that way.

## 3. Mac or node

| | Mac on a cable | Linux node beside the robot |
|---|---|---|
| Timing at 125-500 Hz | 0 lost, real-time thread, 20 s tests | Expected better; measure with the same `jitter.c` |
| Worst case guarantee | none | PREEMPT_RT, one isolated core |
| Ports | **2 USB-C total, one is also the charger**; robot, cameras and power share a hub | 6 USB 3.2 + Ethernet |
| Lid, sleep, updates, battery | each can stop the stream | none of these |
| You elsewhere | robot unreachable | watch and log in over Tailscale |
| Vendor rules | against the operating manual | matches "industrial computer, with a password" |
| Cost, time | $0-50, an hour | about $330, half a day |

**PREEMPT_RT, typical published figures** (wake-up latency, different machines, not ours):

| Machine | Max | Conditions |
|---|---|---|
| Intel N100, 6.12-rt, isolated core, 1 kHz | 29 us (p99.9 12) | one 60 s run [8] |
| Intel N100, LinuxCNC | 17 us | one user, power saving off in BIOS (search result only) [9] |
| Raspberry Pi 5, 250 Hz, FIFO, stressed | 160-225 us with RT, 472-1848 without | paper; normal-priority threads reach 4-9 ms **even with RT** [10] |
| i5-10500T (my pick) | not found | run `jitter.c` before trusting it |

RT pays only if the thread asks for it, exactly as on the Mac. At 8 ms you could use a stock kernel; use RT because Debian 13 ships it as a package [11].
Franka, stricter than us at 1 kHz, wants a direct cable, not a switch, a good network card and the `performance` governor [12]. Copy that.

**Wi-Fi:** no for anything that moves the arm. I found no like-for-like p99.9 study; a ROS test found much wider jitter than Ethernet [13]. Wi-Fi is fine for the node's
internet link and your Mac, where a stall costs a video frame.

**Tailscale:** Expect a few ms direct; every connection starts relayed, and Tailscale's own relay example shows 50-280 ms [14]. Check with `tailscale ping`; measure, don't assume.
Allowed over it: SSH, the dashboard page, video, logs, deploying weights, an *optional stop request*. Never: ServoJ, policy output, ball positions, the only
stop, "start motion" without a local person.

- **Tailscale SSH**: node runs Linux, so it can be the SSH server; your Mac is only a client. It accepts whoever is logged in to the tailnet, with no SSH key, so use
  **check mode** (re-login, e.g. `checkPeriod` "always") and a non-root user. Tagged devices cannot use check mode, so don't tag the node. Keep one normal SSH key as a fallback: updates to `tailscaled` drop sessions [15].
- **Do not make it a subnet router.** Advertising 192.168.58.0/24 hands every allowed tailnet device the controller's ports, which have no password unless TLS is on.
  Access rules are separate from route approval and the example grant allows everything [16]. Reach the WebApp by `ssh -L 8081:192.168.58.2:80 fr3-node` instead, and leave IP forwarding off.
- No port forwarding, no Funnel. Personal plan is free, non-commercial [17].

**Dashboard:** runs on the node, bound to `127.0.0.1:8800`; open it with `ssh -L 8800:localhost:8800 fr3-node`. Own process, normal
priority. Stream at most 10-15 fps of small JPEG; the tracker gets full-rate frames first. Training and rendering stay off the node.

## 4. Which machine

Prices are dated quotes from the pages cited; check again, memory prices are moving.

| Machine | Price (date) | Good | Bad | |
|---|---|---|---|---|
| **Dell OptiPlex 7080 Micro**, 16/256 GB, refurbished; the price page does not name the CPU, insist on i5-10500T (6 cores) or better | about **$296** (20 Oct 2026) [18] | Intel i219-LM NIC, 6 USB 3.2 (4 at 10 Gb/s) [19]; 64 GB max; x86 so MuJoCo and torch just install | one NIC; used; weak iGPU | **buy this** |
| HP EliteDesk 800 G6 Mini, 16/256, refurbished | $289-293 (20 Oct 2026) [18] | same class | ports and NIC depend on the unit, check | same, if cheaper |
| GMKtec K8 Plus, Ryzen 7 8845HS, barebone | EUR 360, date unclear [20] | two Intel i226-V NICs, USB4 | add RAM and SSD, dear now | **buy this if 3+ cameras or a CPU vision network** |
| Same CPU class, 32 GB / 1 TB | $829-939 (1 Nov 2026) [21] | ready made | price | |
| Intel N150, 16/500 | $281-550, median $349 (1 Nov 2026) [21] | 6-10 W, new | 4 small cores for more money | no |
| ASUS NUC 14 Essential, barebone | $235 (1 Nov 2026) [21] | small | needs RAM and SSD; small cores | no |
| Jetson Orin Nano Super | $399, was $249 (22 Jul 2026) [22] | GPU for a neural detector | 8 GB; 4 USB ports share one 10 Gb/s root, forum says one USB 2 device drops them all to 480 Mb/s [23]; ARM and vendor kernel | only for a GPU detector over 60 fps |
| Raspberry Pi 5 8 GB | about $130 (Oct 2026); 16 GB $385 (2 Nov 2026) [24] | cheap | slow torch and JPEG decode; RT max 160-225 us | no |
| Used tower + NVIDIA card | not priced | PCIe NIC and USB cards | size, noise | later, for vision only |

**USB budget.** Our tracker runs 1280x720 at about 80 fps. Raw YUYV is 1280 x 720 x 2 x 80 = **147 MB/s, 1.2 Gb/s** per camera, so about two per 5 Gb/s bus before headroom
(my arithmetic). MJPEG is far smaller but costs CPU to decode. Two warnings: an ELP AR0234 global-shutter listing says *USB 2.0* with 90 fps only as MJPEG [25], so check ours with
`lsusb -t`; and on Linux a second UVC camera may fail with "No space left on device" because cameras over-reserve bandwidth, fixed by a different controller or hub [26]. Test two cameras before buying a third.

### Shopping list (nothing has been bought)

| Item | For | About |
|---|---|---|
| USB-C hub with Ethernet, 100 W charging, USB-A 10 Gb/s (Anker 555) | Mac now, as it has no spare port | $50 [27] |
| *or* plain USB-C Ethernet, RTL8153 (Plugable, Anker) | Mac, if cameras stay off it | $23-26 [28] |
| 2x Cat6, 3 m, shielded, one latching at the robot | robot, uplink | $15 (guess) |
| OptiPlex 7080 Micro, 16/256 | node | $296 |
| USB 3 Ethernet, TP-Link UE306 | node's **uplink**; onboard Intel goes to the robot | $15-25 [29] |
| Small UPS | node only | $60-80 (guess) |
| 5-port switch (TL-SG105) | only for uplink side, **never** between node and robot | $20 [29] |

## 5. Decision rule

**Buy the node when any one is true:**

1. You will not be within reach of the arm for a session, or someone else will run it there. *(Expected; it alone settles it.)*
2. Two or more cameras.
3. `link_test.py` for 10 min at 125 Hz on the Mac with everything on: **p99.9 round trip over 2 ms, any over 8 ms, or any error**, while a borrowed Linux PC on the same cable passes.
4. The controller faults, or the queue empties, on the Mac at 8 ms.
5. The good rate turns out to be 2 ms or faster.

**If the Linux PC fails test 3 too, buy nothing:** the controller or cable is the problem.

| Real-robot result | New answer |
|---|---|
| Mac passes 1 h at 125 Hz, 1 camera, always in the room | stay on the Mac; $23-50 total |
| Robot needs 1-2 ms or torque commands | node, RT kernel, C/C++ loop, isolated core, onboard NIC |
| Two spare queue points hide all jitter and delay is fine | even plain Linux is enough; jitter stops mattering |
| Delay over 60 ms whatever computer (see `comms.md`) | no computer fixes it; change command mode or game |
| Three cameras drop frames on the OptiPlex | K8 Plus, or USB card |
| Unplug test: the arm keeps moving | no ball games until a controller-side stop works |

## 6. Network

Examples, not settings I changed. Check first that your own network is not 192.168.57.x or 58.x.

```mermaid
flowchart LR
  subgraph ROOM["Robot room: person at the e-stop"]
    ES["E-stop + enable, hard-wired"] --> BOX
    BOX["FR3 control box<br/>192.168.58.2/24"]
    ARM["FR3 arm"]
    CAM["ELP + other cameras"]
    NODE["fr3-node, Debian 13 RT<br/>NIC 1 (i219) 192.168.58.10/24, no gateway<br/>NIC 2 (USB) DHCP, e.g. 192.168.1.40<br/>servo + limiter + watchdog, policy, tracker, dashboard on 127.0.0.1:8800"]
    BOX --- ARM
    NODE ---|"direct cable, no switch: UDP 20007, TCP 20005, 20003"| BOX
    CAM ---|"USB 3"| NODE
  end
  NODE ---|"home network"| RT["Router"]
  RT ---|"Tailscale: SSH, dashboard, logs"| MAC["MacBook, anywhere<br/>e.g. 100.x.y.z"]
```

Option A is the same picture with the Mac in the node's place: Ethernet 192.168.58.10, Wi-Fi for internet.

## 7. Safety when a link drops

- **The hardware e-stop stops the arm. Software is extra.** It stays within arm's reach of a person who is watching, with no duty other than watching.
- **Remote motion is not allowed.** A remote browser tick proves nothing, so "someone is in the room" should be an act *in the room*: a held USB button or key on the node,
  needed throughout motion. Letting go stops the stream. Not safety-rated; it decides who may start.
- **Layers on the node**, all local: policy silent 50 ms: hold, then ramp to stop; controller state (CNDE) stale 50 ms: stop; servo thread late 3 periods in a row:
  stop and need a new arm; a second process watches the servo process and calls the stop. Numbers are starting guesses. Plus limits, speed cap and collision stop **in the controller**.
- **Tailscale or uplink drops:** local session continues only while the local button is held. A remote-stop message is welcome, and never required.
- **Robot cable drops:** commands cannot reach the arm, so nothing on the node helps. **Only the controller can stop it. Find out how:** test at under 5 deg/s, empty workspace, hand on
  e-stop, pull the cable (`comms.md` test 6; `SetRobotStopOnComDisc` does not cover UDP 20007). Until it stops by itself every time, no play.
- **Never** auto-resume after a reconnect. The SDK's XML-RPC `ServoJ` retries without limit and waits for a reconnect [30], so it could send an old point.
  Clear the queue, read the real position, ramp.
- Change the WebApp default passwords; use TLS on the controller if it keeps up.

## 8. Set up

**A. Mac, this week (free if you can borrow an adapter)**

1. Power off and cable the box per the quick-start; plug Ethernet into the button-box port (ETH1). E-stop in hand.
2. System Settings > Network > the USB Ethernet: Configure IPv4 *Manually*, 192.168.58.10, mask 255.255.255.0, **router empty**. Wi-Fi stays the internet.
3. `ping 192.168.58.2`, then open `http://192.168.58.2`.
4. Charger in, lid open, `caffeinate -dims` in a terminal. Close Chrome.
5. `.venv/bin/python fr3/compute/measure.py` (about 40 min), then
   `.venv/bin/python fr3/compute/link_test.py 192.168.58.2 --hz 125 --secs 600` (read-only, no motion). Repeat with cameras and dashboard on.
6. Servo loop: own process, `go_realtime(8_000_000)` in the sending thread, `gc.disable()`, nothing blocking, no printing.
7. `comms.md` safety tests, slow first. Unplug test before anything fast.

**B. Node**

1. BIOS: latest, C-states and SpeedStep off, wake on power on. Install Debian 13, no desktop, user with password, disk encryption if it sits in a shared room.
2. `sudo apt install linux-image-rt-amd64 rt-tests ethtool git build-essential`; reboot; `uname -v` must say `PREEMPT_RT`.
3. Kernel line: `isolcpus=5,11 nohz_full=5,11 rcu_nocbs=5,11` (one core and its hyperthread; confirm the pair with `lscpu -e`); governor `performance`. Put `@realtime - rtprio 95` and `memlock unlimited` in `/etc/security/limits.d/`.
4. NIC 1: 192.168.58.10/24, no gateway, no DNS, `never-default`. NIC 2: DHCP. `net.ipv4.ip_forward=0`. Firewall: allow SSH in on `tailscale0` (and LAN as a fallback), deny other inbound; leave NIC 1 open to 192.168.58.2 only.
5. Accept the node: `sudo cyclictest -m -S -p 80 -i 1000 -D 1h` with `stress-ng` and cameras on. **Pass: max under 200 us.** Then `jitter.c` at 125/500/1000 `rtsleep`, taskset to core 5, and `link_test.py`.
6. You install Tailscale, sign in, run `tailscale set --ssh`, set an SSH *check* rule, decide on key expiry. Not subnet router, not exit node.
7. Clone the repo, `uv venv`, CPU torch, MuJoCo. Two systemd services: `fr3-servo` (FIFO 80, core 5, **not** started at boot) and `fr3-dash` (normal).
8. Cameras on separate rear USB controllers where `lsusb -t` shows them; lock exposure; two at once for 10 min, count drops.
9. Repeat the unplug test from the node. It is not inherited from the Mac.

## Files

`fr3/compute/`: `measure.py` (whole study), `jitter.c` and `jitter.py` (loops, also run on Linux), `load.py`, `latency.py`, `link_test.py` (robot, read-only; checked only against a fake server), `plot.py`.
Results: `out/fr3/compute/results.json`, `raw.npz`, `mac_jitter.png`.

## Sources (read 2026-11-24)

1. [fairino-python-sdk](https://github.com/FAIR-INNOVATION/fairino-python-sdk)
2. [Gitee mirror](https://gitee.com/smeagle/fairino-python-sdk)
3. [python-mbedtls wheels](https://pypi.org/simple/python-mbedtls/)
4. [FAIRINO manual, installation, RJ45 group](https://fairino-doc-en.readthedocs.io/latest/CobotsManual/installation.html)
5. [Distributor quick start guide 2026 (PDF)](https://a.storyblok.com/f/298593/x/c84608b365/full_quick_start_guide_fairino_2026.pdf)
6. [FAIRINO Python movement docs](https://fairino-doc-en.readthedocs.io/latest/SDKManual/PythonRobotMovement.html)
7. [FAIRINO manual, safety and cybersecurity 7.4.2.1.1, SF26, SF27](https://fairino-doc-en.readthedocs.io/latest/CobotsManual/safety.html)
8. [LinuxCNC forum, N100 + I226-V 1 kHz](https://www.forum.linuxcnc.org/ethercat/59136-igh-1-6-9-measure-timing-1-khz-on-debian-13-rt-n100-i226-v-ec-igc-isolcpus)
9. [LinuxCNC forum, Intel N100](https://www.forum.linuxcnc.org/18-computer/51678-linuxcnc-2-9-2-live-on-the-intel-n100-cpu) (from a search summary)
10. [PREEMPT_RT on Raspberry Pi 5, arXiv 2604.19275](https://arxiv.org/html/2604.19275)
11. [Debian trixie linux-image-rt-amd64](https://packages.debian.org/da/trixie/amd64/linux-image-rt-amd64)
12. [Franka troubleshooting](https://frankarobotics.github.io/docs/troubleshooting.html)
13. [Pound, arXiv 1707.07540](https://arxiv.org/pdf/1707.07540) (from a search summary)
14. [Tailscale connection types](https://tailscale.com/docs/reference/connection-types)
15. [Tailscale SSH](https://tailscale.com/kb/1193/tailscale-ssh)
16. [Tailscale subnet routers](https://tailscale.com/kb/1019/subnets)
17. [Tailscale free plan](https://tailscale.com/docs/account/manage-plans/free-plans-discounts.md) (from a search summary)
18. [Used tiny PCs, prices 20 Oct 2026](https://computingforgeeks.com/best-used-tiny-pc-homelab/)
19. [ServeTheHome, OptiPlex 7080 Micro](https://www.servethehome.com/dell-optiplex-7080-micro-review-the-evolution/)
20. [GMKtec K8 Plus](https://de.gmktec.com/en/products/gmktec-nucbox-k8-plus-amd-ryzen%E2%84%A2-7-8845hs) (from a search summary)
21. [Mini PC prices, 1 Nov 2026](https://computingforgeeks.com/mini-pc-prices/)
22. [Jetson price rise, CNX 22 Jul 2026](https://www.cnx-software.com/2026/07/22/nvidia-increases-the-price-of-jetson-modules-and-devkits-by-up-to-101/) (from a search summary; current price not confirmed)
23. [NVIDIA forum, Orin Nano USB bandwidth](https://forums.developer.nvidia.com/t/what-is-total-usb-bandwith-of-the-4-usb-ports/250485) (from a search summary)
24. [Pi 5 16 GB at $385](https://phoronix.com/news/Raspberry-Pi-5-16GB-385), [Tom's Hardware, Pi prices](https://www.tomshardware.com/raspberry-pi/component-shortages-drive-raspberry-pi-prices-up-by-up-to-23-percent-escalating-lpddr4-lpddr5-costs-trigger-the-third-price-hike-of-the-year) (from search summaries)
25. [Newegg ELP listing](https://www.newegg.com/p/1EF-0223-000U4) (one of several in the search summary)
26. [linux-media, UVC bandwidth cap](https://lore.kernel.org/linux-media/CALqELGy_mwGQDn=bumogLf4H7ZVS4F+axpEyGSwEL4dYYWDKvA@mail.gmail.com/T/) (from a search summary)
27. [Anker 555](https://anker.com/products/a8383) (undated price)
28. [Plugable USBC-TE1000](https://plugable.com/products/USBC-TE1000) (undated price)
29. [UE306, Newegg](https://www.newegg.com/tp-link-ue306/p/2WG-00T5-000B5), [TL-SG105, CDW](https://cdw.com/product/tp-link-tl-sg105-5-port-gigabit-ethernet-switch/3187939) (undated prices)
30. [Robot.py, ServoJ](https://raw.githubusercontent.com/FAIR-INNOVATION/fairino-python-sdk/main/linux/fairino/Robot.py); matches `comms.md`, which read the source
