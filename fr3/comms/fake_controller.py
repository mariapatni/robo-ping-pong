"""MOCK of a FAIRINO controller, on 127.0.0.1 only. It is not the robot.

    python -m fr3.comms.fake_controller                 # vendor port numbers
    python -m fr3.comms.fake_controller --ephemeral     # any free ports

Copied from vendor source or manuals (see wire.py):
  - XML-RPC over HTTP on 20003: method names, argument shapes, return shapes
  - text frames on UDP 20007 and TCP 8080, reply content "1" on success
  - CNDE state frames on TCP 20005
  - fault codes: main 1 sub 23..28 joint command overspeed, main 3 sub 1..6 soft
    limit, interface error 29 joint overrun, 101 not enabled, 204 queue full

GUESSED, so that there is something to run against. Measure these on the arm:
  - one queued point is consumed every cmdT; the queue holds 50
  - an empty queue holds the last point without a fault (--on-starve fault to flip)
  - the joints follow with a 30 ms first-order lag
  - ServoJ without ServoMoveStart starts 2.1 s late (frcobot_ros2 issue 39, FR5)
  - speed override does not scale ServoJ; nothing about torque mode is mocked
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import signal
import socket
import socketserver
import struct
import sys
import threading
import time
from xmlrpc.server import SimpleXMLRPCRequestHandler, SimpleXMLRPCServer

from . import wire

LO = (-175, -265, -150, -265, -175, -175)      # FR3 soft limits, user manual 4.0.1
HI = (175, 85, 150, 85, 175, 175)
VMAX = 180.0                                   # deg/s, FR3 joint maximum
QUEUE_MAX = 50                                 # guess, from the SDK example's "50 - mc_queue_len"
LOOPBACK = "127.0.0.1"


class Arm:
    def __init__(self, tau=0.030, no_start_delay=2.1, on_starve="hold"):
        self.lock = threading.Lock()
        self.q = [0.0, -90.0, 90.0, -90.0, -90.0, 0.0]
        self.qd = [0.0] * 6
        self.cmd = list(self.q)                # where the commanded path is now
        self.seg = None                        # (start, end, t0, duration)
        self.queue: collections.deque = collections.deque()
        self.last = list(self.q)
        self.tau, self.no_start_delay, self.on_starve = tau, no_start_delay, on_starve
        self.servo = False
        self.enabled, self.mode = 1, 0
        self.main = self.sub = self.estop = 0
        self.num = 0
        self.reply = True                      # SetServoJRpyEnable; real default unknown
        self.ignore_until = 0.0
        self.stamps = [0] * 5                  # id, issue, enqueue, dequeue, execute (order is a guess)
        self.arrivals: collections.deque = collections.deque(maxlen=200_000)
        self.counts: collections.deque = collections.deque(maxlen=200_000)
        self.starved = 0

    def servoj(self, points, cmd_t, ident=0) -> int:
        now = time.perf_counter()
        with self.lock:
            self.arrivals.append(now)
            if not self.enabled:
                return 101
            if self.main:
                return 14
            if not self.servo and not self.queue and self.seg is None and self.ignore_until < now - 5:
                self.ignore_until = now + self.no_start_delay
            for p in points:
                if len(p) != 6 or not all(math.isfinite(v) for v in p):
                    return 4
                if any(v < a or v > b for v, a, b in zip(p, LO, HI)):
                    return 29
                if len(self.queue) >= QUEUE_MAX:
                    return 204
                self.num = (self.num + 1) % 10000
                self.stamps[0], self.stamps[1], self.stamps[2] = ident, time.time_ns(), time.time_ns()
                self.queue.append((list(p), max(cmd_t, 0.001)))
                self.last = list(p)
        return 0

    def tick(self, dt):
        now = time.perf_counter()
        with self.lock:
            while not self.main and now >= self.ignore_until:
                if self.seg and now >= self.seg[2] + self.seg[3]:
                    self.cmd, end = list(self.seg[1]), self.seg[2] + self.seg[3]
                    self.seg = None
                    if not self.queue and self.servo:
                        self.starved += 1
                        if self.on_starve == "fault":
                            self.main, self.sub = 1, 1
                else:
                    end = now
                if self.seg or not self.queue:
                    break
                p, t = self.queue.popleft()
                over = [j for j in range(6) if abs(p[j] - self.cmd[j]) / t > VMAX + 0.5]
                if over:
                    self.main, self.sub = 1, 23 + over[0]
                    self.queue.clear()
                    break
                self.stamps[3] = self.stamps[4] = time.time_ns()
                self.seg = (list(self.cmd), p, max(end, now - 0.002), t)
            if self.main:
                self.queue.clear()
                self.seg = None
            if self.seg:
                a, b, t0, t = self.seg
                f = min(max((now - t0) / t, 0.0), 1.0)
                self.cmd = [x + (y - x) * f for x, y in zip(a, b)]
            k = 1 - math.exp(-dt / self.tau) if self.tau > 0 else 1.0
            new = [x + (c - x) * k for x, c in zip(self.q, self.cmd)]
            self.qd = [(n - x) / dt for n, x in zip(new, self.q)]
            self.q = new

    def clear(self):
        with self.lock:
            self.queue.clear()
            self.seg = None
            self.cmd = list(self.q)

    def state(self) -> dict:
        with self.lock:
            return {
                "timestamp_us": time.time_ns() // 1000, "servoj_time": tuple(self.stamps),
                "actual_joint_pos": tuple(self.q), "actual_joint_vel": tuple(self.qd),
                "target_joint_pos": tuple(self.cmd), "last_servoJ_target": tuple(self.last),
                "servoJ_cmd_num": self.num, "motion_queue_len": len(self.queue),
                "robot_mode": self.mode, "robot_state": 2 if self.seg else 1,
                "rbt_enable_state": self.enabled, "main_code": self.main, "sub_code": self.sub,
                "emergency_stop": self.estop, "speed_scaling_auto": 100.0,
                "collision_level": (1,) * 6,
            }


class FakeController:
    """start() binds and runs everything; `ports` holds the numbers actually used."""

    def __init__(self, ephemeral=False, verbose=False, **arm):
        self.arm = Arm(**arm)
        self.verbose = verbose
        pick = (lambda p: 0) if ephemeral else (lambda p: p)
        self.stop_evt = threading.Event()

        self.udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.udp.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
        self.udp.bind((LOOPBACK, pick(wire.PORT_UDP)))
        self.tcp = self._listen(pick(wire.PORT_TCP))
        self.cnde = self._listen(pick(wire.PORT_CNDE))

        class Handler(SimpleXMLRPCRequestHandler):
            protocol_version = "HTTP/1.1"       # keep-alive, as XmlRpc++ does
            rpc_paths = ("/", "/RPC2")

        class Server(socketserver.ThreadingMixIn, SimpleXMLRPCServer):
            daemon_threads = True
            allow_reuse_address = True
            request_queue_size = 64

        self.rpc = Server((LOOPBACK, pick(wire.PORT_XMLRPC)), Handler, logRequests=False, allow_none=True)
        for name, fn in self._methods().items():
            self.rpc.register_function(fn, name)
        self.ports = {"xmlrpc": self.rpc.server_address[1], "udp": self.udp.getsockname()[1],
                      "tcp": self.tcp.getsockname()[1], "cnde": self.cnde.getsockname()[1]}

    @staticmethod
    def _listen(port):
        s = socket.socket()
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((LOOPBACK, port))
        s.listen(8)
        return s

    # ---- XML-RPC
    def _methods(self):
        a = self.arm

        def setv(**kw):
            def f(*_):
                for k, v in kw.items():
                    setattr(a, k, v)
                return 0
            return f

        def servo_end(*_):
            a.servo = False
            return 0

        def servoj(q, ax, acc, vel, cmd_t, filt, gain, ident=0):
            if len(q) % 6 or not 6 <= len(q) <= 60:
                return 4
            return [a.servoj([q[i:i + 6] for i in range(0, len(q), 6)], cmd_t, ident), a.num]

        def stop(*_):
            a.clear()
            return 0

        def enable(on):
            a.enabled = int(on)
            return 0

        def mode(m):
            a.mode = int(m)
            return 0

        def stats():
            """Mock-only: arrival times and frame counters, then reset."""
            t, c = list(a.arrivals), list(a.counts)
            a.arrivals.clear()
            a.counts.clear()
            s, a.starved = a.starved, 0
            return {"arrivals": t, "counts": c, "starved": s, "main": a.main, "sub": a.sub}

        return {"ServoMoveStart": setv(servo=True, ignore_until=0.0), "ServoMoveEnd": servo_end,
                "ServoJ": servoj, "StopMotion": stop, "MotionQueueClear": stop,
                "ResetAllError": setv(main=0, sub=0), "RobotEnable": enable, "Mode": mode,
                "GetControllerIP": lambda *_: [0, LOOPBACK], "GetTLSEnableState": lambda *_: [0, 0],
                "GetSoftwareVersion": lambda *_: [0, "FAKE", "FAKE", "FAKE"], "mock_stats": stats}

    # ---- text frames
    def _handle(self, frame: bytes) -> bytes | None:
        try:
            count, cmd, content = wire.unpack(frame)
        except (ValueError, UnicodeDecodeError):
            return None
        a, rc = self.arm, 0
        if cmd == wire.CMD_SERVOJ:
            a.counts.append(count)
            try:
                rc = a.servoj(*wire.parse_servoj(content))
            except ValueError:
                rc = 3
            if not a.reply:
                return None
        elif cmd == wire.CMD_SERVO_START:
            a.servo, a.ignore_until = True, 0.0
        elif cmd == wire.CMD_SERVO_END:
            a.servo = False
        elif cmd == wire.CMD_STOP:
            a.clear()
        elif cmd == wire.CMD_SERVOJ_REPLY:
            a.reply = content.endswith("(1)")
        if self.verbose:
            print("MOCK", cmd, content, rc, file=sys.stderr)
        # Success replies carry "1" (PDF examples). A bare error code is a guess.
        return wire.pack(count, cmd, "1" if rc == 0 else str(rc))

    def _udp_loop(self):
        while not self.stop_evt.is_set():
            try:
                data, who = self.udp.recvfrom(65535)
            except OSError:
                return
            for f in wire.split(data)[0]:
                r = self._handle(f)
                if r:
                    self.udp.sendto(r, who)

    def _accept(self, sock, fn):
        while not self.stop_evt.is_set():
            try:
                c, _ = sock.accept()
            except OSError:
                return
            c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            threading.Thread(target=fn, args=(c,), daemon=True).start()

    def _tcp_client(self, c):
        buf = b""
        try:
            while data := c.recv(65536):
                frames, buf = wire.split(buf + data)
                for f in frames:
                    r = self._handle(f)
                    if r:
                        c.sendall(r)
        except OSError:
            pass

    def _cnde_client(self, c):
        buf, layout, period = bytearray(), [], 0.008
        gate, send = threading.Lock(), threading.Event()
        done = threading.Event()

        def push():
            n, nxt = 0, time.perf_counter()
            while not done.is_set() and not self.stop_evt.is_set():
                if not send.is_set():
                    time.sleep(0.005)
                    nxt = time.perf_counter()
                    continue
                st = self.arm.state()
                body = b"".join(s.pack(*(v if isinstance(v, tuple) else (v,))) for v, s in
                                ((st.get(name, (0,) * (s.size // struct.calcsize("<" + s.format[-1]))), s)
                                 for name, s in layout))
                try:
                    with gate:
                        c.sendall(wire.cnde(wire.OUT_DATA, body, n))
                except OSError:
                    return
                n, nxt = n + 1, nxt + period
                time.sleep(max(nxt - time.perf_counter(), 0))

        threading.Thread(target=push, daemon=True).start()
        try:
            while data := c.recv(8192):
                buf += data
                for kind, count, body in wire.cnde_split(buf):
                    ok, text = True, ""
                    if kind == wire.OUT_CONFIG:
                        period = struct.unpack_from("<H", body)[0] / 1000
                        names = body[2:].decode().split(",")
                        bad = [x for x in names if x not in wire.FIELDS]
                        # The official SDK asks for fields this mock has no types for; take
                        # them from its own table when the caller supplied one.
                        bad = [x for x in bad if x not in EXTRA_FIELDS]
                        if bad:
                            ok, text = False, f"NOT_FOUND {bad[0]}"
                        else:
                            types = [wire.FIELDS.get(x) or EXTRA_FIELDS[x] for x in names]
                            layout = [(x, wire.field_struct(t)) for x, t in zip(names, types)]
                            text = ",".join(types)
                    elif kind == wire.OUT_START:
                        send.set()
                    elif kind == wire.OUT_STOP:
                        send.clear()
                    else:
                        continue
                    with gate:
                        c.sendall(wire.cnde(wire.MESSAGE, bytes([0 if ok else 3]) + text.encode(), count))
        except OSError:
            pass
        finally:
            done.set()

    def _sim(self):
        last = time.perf_counter()
        while not self.stop_evt.is_set():
            time.sleep(0.001)
            now = time.perf_counter()
            self.arm.tick(max(now - last, 1e-5))
            last = now

    def start(self):
        for fn, args in ((self._sim, ()), (self._udp_loop, ()), (self.rpc.serve_forever, ()),
                         (self._accept, (self.tcp, self._tcp_client)),
                         (self._accept, (self.cnde, self._cnde_client))):
            threading.Thread(target=fn, args=args, daemon=True).start()
        return self

    def close(self):
        self.stop_evt.set()
        self.rpc.shutdown()
        for s in (self.udp, self.tcp, self.cnde):
            s.close()
        self.rpc.server_close()


# Names the official SDK requests by default and their CNDE types; filled by --sdk.
EXTRA_FIELDS: dict[str, str] = {}


def main():
    ap = argparse.ArgumentParser(description="MOCK FAIRINO controller on 127.0.0.1. Not the robot.")
    ap.add_argument("--ephemeral", action="store_true", help="use free ports instead of the vendor's")
    ap.add_argument("--on-starve", choices=("hold", "fault"), default="hold")
    ap.add_argument("--fields", help="JSON file of extra CNDE name -> type (for the official SDK)")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    if a.fields:
        EXTRA_FIELDS.update(json.load(open(a.fields)))
    f = FakeController(a.ephemeral, a.verbose, on_starve=a.on_starve).start()
    print(json.dumps({"MOCK": True, "host": LOOPBACK, "ports": f.ports}), flush=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        signal.pause()
    except (KeyboardInterrupt, SystemExit):
        pass
    f.close()


if __name__ == "__main__":
    main()
