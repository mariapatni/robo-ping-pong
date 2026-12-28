"""Stream joint targets to a FAIRINO controller, with limits and a watchdog.

    with Client("127.0.0.1", ports=...) as c:      # dry run: nothing is sent
        c.connect()
        c.start()
        c.set_target([0, -90, 90, -90, -90, 0])    # degrees, any thread, any rate

The policy calls set_target() whenever it likes. One thread here owns time: every
`period` it moves a setpoint towards the newest target under position, speed and
acceleration limits, and sends exactly one ServoJ point. It never sends a burst to
catch up after a late wake.

Stopping, in order of urgency:
  - no new target for `hold_after` s: brake to rest, keep streaming the hold point
  - no new target for `end_after` s, or a tracking error, or stale feedback: brake,
    ServoMoveEnd, refuse further targets
  - any fault, stop, disable or mode flag from the controller: send nothing more,
    ServoMoveEnd
  - halt(): StopMotion now
  - the keep-out guard (guard.py) on every point, before it is sent: the point, the step to it and the path the
    arm would brake along must keep the arm and racket clear of themselves and the table. A point that fails is not
    sent; the client brakes along the last path that passed (guard fault), and if a braking point fails too it
    stops the controller (StopMotion). Targets that fail are refused in set_target. Nothing turns this off.
This is software on a laptop. It is not a safety function; the e-stop is.
"""

from __future__ import annotations

import http.client
import math
import socket
import threading
import time
import xmlrpc.client
from collections import deque
from dataclasses import dataclass, field

from . import wire
from .guard import shared as _guard

SOFT_LO = (-175, -265, -150, -265, -175, -175)     # FR3 user manual 4.0.1
SOFT_HI = (175, 85, 150, 85, 175, 175)
CONFIRM = "at the e-stop"
STALE = "feedback is stale"
LOCAL = ("127.0.0.1", "localhost", "::1")


class CommsError(RuntimeError):
    pass


@dataclass
class Limits:
    lo: tuple = tuple(v + 5 for v in SOFT_LO)
    hi: tuple = tuple(v - 5 for v in SOFT_HI)
    vel: float = 20.0          # deg/s. The arm allows 180; raise this on purpose.
    acc: float = 200.0         # deg/s^2


class Limiter:
    """Moves a setpoint towards a target. Never exceeds lo/hi, vel or acc."""

    def __init__(self, q, lim: Limits):
        self.q, self.v, self.lim = list(q), [0.0] * 6, lim

    def step(self, target, dt: float) -> list[float]:
        L, a = self.lim, self.lim.acc
        for j in range(6):
            t = min(max(target[j], L.lo[j]), L.hi[j])
            d = t - self.q[j]
            # Fastest speed from which this joint can still stop at the target, planned
            # with 0.8 of the braking so whole-tick rounding never needs more than `acc`.
            b = 0.8 * a
            s = math.sqrt((b * dt / 2) ** 2 + 2 * b * abs(d)) - b * dt / 2
            want = math.copysign(min(s, L.vel, abs(d) / dt), d)
            self.v[j] += min(max(want - self.v[j], -a * dt), a * dt)
            q = self.q[j] + self.v[j] * dt
            if not L.lo[j] <= q <= L.hi[j]:
                q = min(max(q, L.lo[j]), L.hi[j])
                self.v[j] = min(max((q - self.q[j]) / dt, -L.vel), L.vel)  # a start outside the box is no speed
            self.q[j] = q
        return list(self.q)

    def rest(self) -> list[float]:
        """Where the joints end up if they brake now."""
        return [q + math.copysign(v * v / (2 * self.lim.acc), v) for q, v in zip(self.q, self.v)]


class _Timeout(xmlrpc.client.Transport):
    def __init__(self, t):
        super().__init__()
        self.t = t

    def make_connection(self, host):
        c = super().make_connection(host)
        c.timeout = self.t
        return c


def rpc_proxy(host, port, timeout=0.5):
    return xmlrpc.client.ServerProxy(f"http://{host}:{port}/RPC2", transport=_Timeout(timeout))


# ---- feedback ----------------------------------------------------------------------

class StateStream:
    """CNDE reader. `latest` is (local perf_counter_ns at receipt, fields)."""

    def __init__(self, host, port, names, period_ms=8):
        self.latest: tuple[int, dict] | None = None
        self.frames = self.lost = 0
        self.on_frame = None
        self.s = socket.create_connection((host, port), 2)
        self.s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.buf = bytearray()
        self.s.sendall(wire.cnde_config(names, period_ms))
        text = self._reply()
        types = text.split(",") if text else [wire.FIELDS[n] for n in names]
        if len(types) != len(names):
            raise CommsError(f"CNDE: asked for {len(names)} fields, got types {text!r}")
        self.layout = [(n, wire.field_struct(t.strip())) for n, t in zip(names, types)]
        self.s.sendall(wire.cnde(wire.OUT_START))
        self._reply()
        self.s.settimeout(0.5)
        self.alive = True
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _reply(self) -> str:
        end = time.monotonic() + 2
        while time.monotonic() < end:
            for kind, _, data in wire.cnde_split(self.buf):
                if kind == wire.MESSAGE:
                    text = data[1:].decode(errors="replace")
                    if data[:1] != b"\x00":
                        raise CommsError(f"CNDE refused: {text}")
                    return text
                if kind == wire.OUT_DATA:
                    return ""                 # already streaming
            self.buf += self.s.recv(8192)
        raise CommsError("CNDE: no reply")

    def _run(self):
        prev = None
        while self.alive:
            try:
                data = self.s.recv(65536)
            except socket.timeout:
                continue
            except OSError:
                return
            if not data:
                return
            t = time.perf_counter_ns()
            self.buf += data
            for kind, n, body in wire.cnde_split(self.buf):
                if kind != wire.OUT_DATA:
                    continue
                if prev is not None:
                    self.lost += (n - prev - 1) & 0xFF
                prev = n
                self.frames += 1
                st = wire.cnde_decode(self.layout, body)
                self.latest = (t, st)
                if self.on_frame:
                    self.on_frame(t, st)

    def close(self):
        self.alive = False
        try:
            self.s.sendall(wire.cnde(wire.OUT_STOP))
        except OSError:
            pass
        self.s.close()


# ---- the streamer --------------------------------------------------------------------

@dataclass
class Config:
    period: float = 0.008          # also sent as cmdT; the two must match
    transport: str = "udp"         # udp | xmlrpc | tcp
    flat: bool = False             # ServoJ text shape, see wire.servoj
    filter_ms: int = 0             # ServoMoveStart filter (controller >= 4.0.1)
    gain: tuple = (-1.0,) * 6      # -1 is the SDK default
    legacy_start: bool = False     # ServoMoveStart() with no arguments, before 4.0.1
    hold_after: float = 0.10
    end_after: float = 0.50
    stale_state: float = 0.10
    track_deg: float = 8.0         # commanded minus measured
    queue_max: int = 4             # skip a tick rather than build up delay
    # Lost points: the box holds its last one, then lunges to whatever arrives next (2026-12-03,
    # fr3-late-points-real). If the box's own target stands still for `resync_after` while our
    # setpoint is more than `resync_deg` away, pull the setpoint back to the box's, at rest, so
    # the next point that gets through starts from where the arm really is. 0 turns it off.
    resync_after: float = 0.05
    resync_deg: float = 0.3
    state_ms: int = 8
    limits: Limits = field(default_factory=Limits)


STATE_NAMES = ["actual_joint_pos", "target_joint_pos", "actual_joint_vel", "servoJ_cmd_num",
               "motion_queue_len", "robot_mode", "rbt_enable_state", "main_code", "sub_code",
               "emergency_stop", "collision_state", "safety_stop0_state", "safety_stop1_state"]


class Client:
    def __init__(self, host="127.0.0.1", ports=None, dry_run=True, confirm="", cfg: Config | None = None):
        self.host, self.dry, self.cfg = host, dry_run, cfg or Config()
        self.ports = {"xmlrpc": wire.PORT_XMLRPC, "udp": wire.PORT_UDP,
                      "tcp": wire.PORT_TCP, "cnde": wire.PORT_CNDE} | (ports or {})
        if not dry_run and host not in LOCAL and confirm != CONFIRM:
            raise CommsError(f"refusing to drive {host}: pass confirm={CONFIRM!r} when someone is")
        if self.cfg.transport not in ("udp", "xmlrpc", "tcp"):
            raise CommsError(f"transport {self.cfg.transport!r}")
        if not 0.001 <= self.cfg.period <= 0.016:
            raise CommsError("period outside 1-16 ms")
        self.state: StateStream | None = None
        self.target, self.t_target = None, 0.0
        self.fault, self.hard = "", False
        self.sent = self.skipped = self.overruns = self.resyncs = 0
        self._bt, self._bt_t = None, 0.0
        self.lateness: deque[float] = deque(maxlen=100_000)
        self.log: deque[tuple[float, list[float]]] = deque(maxlen=100_000)   # (perf_counter, point)
        self._n = 0
        self.guard = _guard()  # always: no argument, config or subclass hook turns it off
        self.guard_why = ""
        self._run = False
        self._thread = None
        self._sock = None

    # ---- lifecycle
    def connect(self):
        """Dry run opens no sockets at all."""
        if self.dry:
            return self
        self.rpc = rpc_proxy(self.host, self.ports["xmlrpc"])
        self.state = StateStream(self.host, self.ports["cnde"], STATE_NAMES, self.cfg.state_ms)
        end = time.monotonic() + 2
        while not self.state.latest:
            if time.monotonic() > end:
                raise CommsError("no state from the controller")
            time.sleep(0.005)
        bad = self._bad_state()
        if bad:
            raise CommsError(f"not ready: {bad}")
        return self

    def start(self, q0=None):
        if self._run:
            return self
        self.fault, self.hard = "", False
        if self.dry:
            q = list(q0 or (0, -90, 90, -90, -90, 0))
        else:
            q = list(self.state.latest[1]["actual_joint_pos"])
            L = self.cfg.limits
            out = [j + 1 for j in range(6) if not L.lo[j] <= q[j] <= L.hi[j]]
            if out:
                raise CommsError(f"joints {out} are outside the limits; jog them in first")
            if max(abs(v) for v in self.state.latest[1]["actual_joint_vel"]) > 1.0:
                raise CommsError("the arm is moving")
        self.guard_why, self.guard_loosened = "", self.guard.begin(q)
        if not self.dry:
            c = self.cfg
            # XML-RPC, not UDP: it returns an error code, and the Python SDK's UDP
            # version of this call drops the filter and gains.
            rc = self.rpc.ServoMoveStart() if c.legacy_start else \
                self.rpc.ServoMoveStart(int(c.filter_ms), *map(float, c.gain))
            if rc != 0:
                raise CommsError(f"ServoMoveStart returned {rc}")
            if c.transport == "udp":
                self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                self._sock.connect((self.host, self.ports["udp"]))
                self._sock.setblocking(False)
            elif c.transport == "tcp":
                self._sock = socket.create_connection((self.host, self.ports["tcp"]), 1)
                self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self._sock.settimeout(0.05)
        self.lim = Limiter(q, self.cfg.limits)
        self._brake_to = list(q)
        self.target, self.t_target = list(q), time.perf_counter()
        self._run = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def set_target(self, q_deg):
        q = [float(v) for v in q_deg]
        if len(q) != 6 or not all(math.isfinite(v) for v in q):
            raise ValueError("need six finite angles in degrees")
        if self.fault or not self._run:
            raise CommsError(self.fault or "not running")
        why = self.guard.why(q)
        if why:
            self.guard_why = why
            self.fault = f"guard: target refused: {why}"
            raise CommsError(self.fault)
        self.target, self.t_target = q, time.perf_counter()

    def stop(self):
        """Brake, let the last points drain, leave servo mode."""
        if self._run:
            self.fault = self.fault or "stopped"
            self._thread.join(3)
        self._close()

    def halt(self):
        """StopMotion at once. Use when braking along the path is not good enough."""
        self.fault, self._run = "halted", False
        if not self.dry:
            try:
                rpc_proxy(self.host, self.ports["xmlrpc"], 0.3).StopMotion()
            finally:
                self._close()

    def _close(self):
        if self._sock:
            self._sock.close()
            self._sock = None
        if self.state:
            self.state.close()
            self.state = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()

    # ---- checks
    def _bad_state(self) -> str:
        t, s = self.state.latest
        if (time.perf_counter_ns() - t) / 1e9 > self.cfg.stale_state:
            return STALE
        if s["main_code"]:
            return f"controller fault {s['main_code']}-{s['sub_code']}"
        for k in ("emergency_stop", "collision_state", "safety_stop0_state", "safety_stop1_state"):
            if s[k]:
                return k
        if not s["rbt_enable_state"]:
            return "not enabled"
        if s["robot_mode"] != 0:
            return "not in automatic mode"
        return ""

    def _check(self) -> str:
        if self.dry:
            return ""
        bad = self._bad_state()
        if bad:
            self.hard = bad != STALE         # no news: the arm may still be moving, so brake
            return bad
        err = max(abs(a - b) for a, b in zip(self.lim.q, self.state.latest[1]["actual_joint_pos"]))
        return f"tracking error {err:.1f} deg" if err > self.cfg.track_deg else ""

    def _resync(self, now):
        """Points are being lost: put the setpoint back where the box's target stands."""
        bt = list(self.state.latest[1]["target_joint_pos"])
        if bt != self._bt:
            self._bt, self._bt_t = bt, now
            return
        c = self.cfg
        if now - self._bt_t > c.resync_after and max(abs(a - b) for a, b in zip(self.lim.q, bt)) > c.resync_deg:
            self.lim.q, self.lim.v = list(bt), [0.0] * 6
            self.resyncs += 1
            self._bt_t = now

    # ---- the loop that owns time
    def _send(self, q):
        if self.dry:
            return
        c = self.cfg
        if c.transport == "xmlrpc":
            # Plain call, one try. Re-sending a late point would replay the past.
            r = self.rpc.ServoJ(list(q), [0.0] * 4, 0.0, 0.0, c.period, 0.0, 0.0, 0)
            rc = r[0] if isinstance(r, (list, tuple)) else r
            if rc != 0:
                raise CommsError(f"ServoJ returned {rc}")
            return
        self._n = (self._n + 1) & 0xFFFF
        frame = wire.pack(self._n, wire.CMD_SERVOJ, wire.servoj(q, c.period, 0, c.flat))
        if c.transport == "udp":
            self._sock.send(frame)
            try:                            # throw replies away so the buffer never fills
                while True:
                    self._sock.recv(4096)
            except BlockingIOError:
                pass
        else:
            self._sock.sendall(frame)
            self._sock.recv(4096)

    def _braking(self, dt):
        """Where the limiter stops if it brakes from its present state, and every point it sends on the way
        (the limiter itself, run ahead: box edges and its own braking curve included)."""
        L = self.lim
        sim = Limiter(L.q, L.lim)
        sim.v = list(L.v)
        to, path = sim.rest(), []
        for _ in range(int(5.0 / dt)):
            path.append(sim.step(to, dt))
            if max(abs(v) for v in sim.v) < 1e-9:
                break
        return to, path

    def _guarded_step(self, target, dt):
        """The limiter's next point, if the guard passes it and the whole way the limiter would brake from it.
        Else the point is not sent: brake to where the last passed point would have stopped (and fault).
        None if a braking point fails too: stop the controller."""
        L = self.lim
        q0, v0 = list(L.q), list(L.v)
        braking = self.fault or target is None
        q = L.step(self._brake_to if braking else target, dt)
        if braking:
            if self.guard.segment_why(q0, q):
                L.q, L.v = q0, [0.0] * 6
                return None
            return q
        to, path = self._braking(dt)
        why = self.guard.segment_why(q0, q) or self.guard.path_why(q, path)
        if not why:
            self._brake_to = to
            return q
        self.guard_why = self.guard_why or why
        self.fault = f"guard: {why}"
        L.q, L.v = q0, v0
        return self._guarded_step(None, dt)

    def _loop(self):
        c, dt = self.cfg, self.cfg.period
        nxt = time.perf_counter() + dt
        done_at = None
        try:
            while self._run:
                slack = nxt - time.perf_counter()
                if slack > 0.0005:
                    time.sleep(slack - 0.0004)
                while time.perf_counter() < nxt:
                    pass
                now = time.perf_counter()
                late = now - nxt
                self.lateness.append(late)
                nxt += dt
                if now > nxt:                # missed whole ticks: drop them, never burst
                    n = int((now - nxt) / dt) + 1
                    self.overruns += n
                    nxt += n * dt
                if not self.fault:
                    self.fault = self._check()
                    if self.hard:            # the controller has stopped already
                        break
                age = now - self.t_target
                if not self.fault and age > c.end_after:
                    self.fault = f"no target for {age:.2f} s"
                if self.fault:
                    target = None  # brake to the stop the guard checked
                elif age > c.hold_after:
                    target = self.lim.rest()
                else:
                    target = self.target
                if self.state and c.resync_after > 0 and not self.fault:
                    self._resync(now)
                if self.state and self.state.latest[1]["motion_queue_len"] > c.queue_max:
                    self.skipped += 1        # setpoint stands still, queue drains
                    continue
                q = self._guarded_step(target, dt)
                if q is None:  # even braking would leave the clear space: the controller stops the arm itself
                    self.hard = True
                    if not self.dry:
                        rpc_proxy(self.host, self.ports["xmlrpc"], 0.3).StopMotion()
                    break
                self._send(q)
                self.sent += 1
                self.log.append((now, q))
                if self.fault:
                    if max(abs(v) for v in self.lim.v) < 0.5:
                        done_at = done_at or now
                        if now - done_at > 0.1:
                            break
        except (OSError, CommsError, xmlrpc.client.Error, http.client.HTTPException) as e:
            self.fault = self.fault or f"send failed: {e}"
        except Exception as e:  # anything else (the guard included) ends the stream; never a silent thread death
            self.fault = self.fault or f"stream stopped: {type(e).__name__}: {e}"
        finally:
            self._run = False
            if not self.dry:
                try:
                    rpc_proxy(self.host, self.ports["xmlrpc"]).ServoMoveEnd()
                except (OSError, xmlrpc.client.Error, http.client.HTTPException) as e:
                    self.fault += f"; ServoMoveEnd failed: {e}"
