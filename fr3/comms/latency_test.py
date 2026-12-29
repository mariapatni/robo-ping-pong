"""How fast can this computer push commands? Loopback, against the mock.

    python -m fr3.comms.latency_test [--quick] [--out results.json] [--sdk DIR]

Every number is a SOFTWARE CEILING ON LOOPBACK. There is no Ethernet, no controller,
no arm: it says what this computer costs, not what the robot does. --sdk also times
the official Python SDK (the directory holding fairino/Robot.py; needs python-mbedtls).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import platform
import random
import re
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import client, wire

ROOT = Path(__file__).resolve().parents[2]
Q = (0.0, -90.0, 90.0, -90.0, -90.0, 0.0)
now = time.perf_counter


def pct(x, p):
    s = sorted(x)
    return s[min(int(len(s) * p), len(s) - 1)]


def ms(x):
    return {"p50_ms": round(pct(x, .5) * 1e3, 4), "p99_ms": round(pct(x, .99) * 1e3, 4),
            "p999_ms": round(pct(x, .999) * 1e3, 4), "max_ms": round(max(x) * 1e3, 4)}


@contextlib.contextmanager
def mock(*args):
    p = subprocess.Popen([sys.executable, "-m", "fr3.comms.fake_controller", *args],
                         cwd=ROOT, stdout=subprocess.PIPE, text=True)
    try:
        yield json.loads(p.stdout.readline())["ports"]
    finally:
        p.terminate()
        p.wait(5)


# ---- one command, wait for its answer, repeat ------------------------------------------

class Udp:
    def __init__(self, ports):
        self.s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.s.connect(("127.0.0.1", ports["udp"]))
        self.s.settimeout(0.5)
        self.n = 0

    def send(self, ct=0.008):
        self.n = (self.n + 1) & 0xFFFF
        self.s.send(wire.pack(self.n, wire.CMD_SERVOJ, wire.servoj(Q, ct)))

    def call(self):
        self.send()
        self.s.recv(4096)


class Tcp(Udp):
    def __init__(self, ports):
        self.s = socket.create_connection(("127.0.0.1", ports["tcp"]))
        self.s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.n = 0


class Rpc:
    def __init__(self, ports):
        self.port = ports["xmlrpc"]
        self.p = client.rpc_proxy("127.0.0.1", self.port)

    def call(self, ct=0.008):
        self.p.ServoJ(list(Q), [0.0] * 4, 0.0, 0.0, ct, 0.0, 0.0, 0)

    send = call


class RpcFresh(Rpc):
    """A new TCP connection per command, as the C++ SDK does."""

    def call(self, ct=0.008):
        p = client.rpc_proxy("127.0.0.1", self.port)
        p.ServoJ(list(Q), [0.0] * 4, 0.0, 0.0, ct, 0.0, 0.0, 0)
        p("close")()


def round_trips(dev, n):
    for _ in range(50):
        dev.call()
    out, t0 = [], now()
    for _ in range(n):
        t = now()
        dev.call()
        out.append(now() - t)
    return {"n": n, "achieved_hz": round(n / (now() - t0)), **ms(out)}


# ---- fixed rate, as a servo stream would be ----------------------------------------------

def paced(dev, ports, hz, secs):
    stats = client.rpc_proxy("127.0.0.1", ports["xmlrpc"], 10)
    stats.mock_stats()
    dt, n = 1 / hz, int(hz * secs)
    late, cost, skipped = [], [], 0
    nxt = now() + dt
    i = 0
    while i < n:
        slack = nxt - now()
        if slack > 0.0005:
            time.sleep(slack - 0.0004)
        while now() < nxt:
            pass
        t = now()
        late.append(t - nxt)
        dev.send(dt)
        cost.append(now() - t)
        i += 1
        nxt += dt
        while nxt <= now():
            nxt += dt
            skipped += 1
            i += 1
    time.sleep(0.2)
    got = stats.mock_stats()
    gap = [b - a for a, b in zip(got["arrivals"], got["arrivals"][1:])]
    return {"asked_hz": hz, "sent": len(late), "received": len(got["arrivals"]),
            "lost": len(late) - len(got["arrivals"]), "missed_ticks": skipped,
            "wake_late": ms(late), "send_call": ms(cost), "gap_at_receiver": ms(gap)}


def firehose(ports, n):
    stats = client.rpc_proxy("127.0.0.1", ports["xmlrpc"], 10)
    stats.mock_stats()
    u = Udp(ports)
    t = now()
    errs = 0
    for _ in range(n):
        try:
            u.send()
        except OSError:              # ENOBUFS
            errs += 1
    hz = n / (now() - t)
    time.sleep(0.5)
    return {"n": n, "send_hz": round(hz), "send_errors": errs,
            "received": len(stats.mock_stats()["arrivals"])}


def feedback(ports, period_ms, secs):
    t = []
    s = client.StateStream("127.0.0.1", ports["cnde"], client.STATE_NAMES, period_ms)
    s.on_frame = lambda a, _: t.append(a / 1e9)
    time.sleep(secs)
    s.close()
    gap = [b - a for a, b in zip(t, t[1:])]
    return {"asked_ms": period_ms, "frames": s.frames, "lost": s.lost, **ms(gap)}


# ---- client.py, end to end ---------------------------------------------------------------

def stream_once(ports, transport, secs, flat=False):
    cfg = client.Config(transport=transport, flat=flat)
    c = client.Client("127.0.0.1", ports, dry_run=False, cfg=cfg).connect().start()
    q0, t0, qlen = list(c.target), now(), []
    rng = random.Random(0)
    while now() - t0 < secs and not c.fault:
        q = list(q0)
        q[5] = q0[5] + 5 * (1 if int((now() - t0) * 2) % 2 else -1) + rng.uniform(-.5, .5)
        with contextlib.suppress(client.CommsError):
            c.set_target(q)
        qlen.append(c.state.latest[1]["motion_queue_len"])
        time.sleep(1 / 60)
    fault, lost = c.fault, c.state.lost
    c.stop()
    log = list(c.log)
    v = [abs(b[1][j] - a[1][j]) / cfg.period for a, b in zip(log, log[1:]) for j in range(6)]
    return {"transport": transport, "flat": flat, "fault_while_running": fault, "sent": c.sent,
            "skipped": c.skipped, "overruns": c.overruns, "state_frames_lost": lost,
            "queue_len_max": max(qlen), "max_speed_sent_deg_s": round(max(v), 3), "wake_late": ms(c.lateness)}


def watchdogs(ports):
    """Each way of going wrong must end the stream by itself."""
    out = {}
    rpc = client.rpc_proxy("127.0.0.1", ports["xmlrpc"])
    other = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    other.connect(("127.0.0.1", ports["udp"]))

    def run(name, cfg=None, act=None, keep=True, secs=1.5):
        rpc.ResetAllError(), rpc.RobotEnable(1), rpc.Mode(0)
        time.sleep(0.05)
        c = client.Client("127.0.0.1", ports, dry_run=False, cfg=cfg or client.Config()).connect().start()
        q, t0, acted, ended = list(c.target), now(), False, None
        t1 = t0
        while now() - t0 < secs:
            if act and not acted and now() - t0 > 0.3:
                act(c)
                acted, t1 = True, now()
            if not act and not acted and now() - t0 > 0.3:
                acted, t1, keep = True, now(), False
            if keep and c._run and not c.fault:
                with contextlib.suppress(client.CommsError):
                    c.set_target([q[0] + 3] + q[1:])
            if c.fault and ended is None:
                ended = now() - t1
            time.sleep(0.004)
        out[name] = {"fault": c.fault, "seconds_to_react": ended and round(ended, 3), "ended": not c._run}
        c.stop()

    run("policy goes silent")
    run("controller fault (overspeed point)", act=lambda c: other.send(wire.pack(
        1, wire.CMD_SERVOJ, wire.servoj([Q[0] + 60, *Q[1:]], 0.008))))
    run("switched to manual", act=lambda c: rpc.Mode(1))
    run("arm disabled", act=lambda c: rpc.RobotEnable(0))
    run("feedback link dies", act=lambda c: c.state.s.shutdown(socket.SHUT_RDWR))
    run("arm does not follow", cfg=client.Config(track_deg=0.01))
    rpc.ResetAllError(), rpc.RobotEnable(1), rpc.Mode(0)
    return out


# ---- the official SDK, unmodified ----------------------------------------------------------

def official(sdk, n):
    src = (Path(sdk) / "fairino" / "Robot.py").read_text(encoding="utf-8")
    extra = {}
    for names, types in re.findall(r'RobotState\.\w+:\s*\(\s*"([^"]+)",\s*"[^"]+",\s*"[^"]+",\s*"([^"]+)"\)', src):
        ts = types.split(",")
        for k, name in enumerate(names.split(",")):
            extra[name] = ts[k] if len(ts) > 1 else types
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(extra, f)
    out = {}
    try:
        with mock("--fields", f.name) as _:
            sys.path.insert(0, str(sdk))
            quiet = io.StringIO()
            with contextlib.redirect_stdout(quiet):
                from fairino import Robot
                r = Robot.RPC("127.0.0.1")
                time.sleep(0.3)
                out["connected"] = bool(Robot.RPC.is_connect)
                out["ServoMoveStart"] = r.ServoMoveStart()
                out["state_ok"] = [round(v, 3) for v in r.robot_state_pkg.jt_cur_pos] == list(Q)
                for name, ct in (("xmlrpc", 0), ("udp", 1)):
                    t, t0 = [], now()
                    for _ in range(n):
                        a = now()
                        rc = r.ServoJ(list(Q), [0] * 4, cmdT=0.008, cmdType=ct)
                        t.append(now() - a)
                    hz = n / (now() - t0)
                    out[f"ServoJ {name}"] = {"rc_last": rc, "calls_per_s": round(hz), **ms(t)}
            out["stdout_bytes_per_udp_call"] = round(quiet.getvalue().count("[send_data]") and
                                                     sum(len(x) + 1 for x in quiet.getvalue().splitlines()
                                                         if "[send_data]" in x) / n)
            with contextlib.redirect_stdout(io.StringIO()):
                with contextlib.suppress(Exception):
                    r.CloseRPC()
    finally:
        os.unlink(f.name)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--sdk")
    a = ap.parse_args()
    n, secs = (500, 2) if a.quick else (5000, 10)
    res = {"what": "Mac software ceiling on loopback, not the robot",
           "machine": f"{platform.machine()} {platform.platform()} python {platform.python_version()}",
           "load_average": [round(x, 2) for x in os.getloadavg()]}
    with mock("--ephemeral") as ports:
        rpc = client.rpc_proxy("127.0.0.1", ports["xmlrpc"])
        rpc.ServoMoveStart(0, *[-1.0] * 6)
        res["round_trip"] = {"udp": round_trips(Udp(ports), n), "tcp_8080": round_trips(Tcp(ports), n),
                             "xmlrpc_keepalive": round_trips(Rpc(ports), n),
                             "xmlrpc_new_connection": round_trips(RpcFresh(ports), min(n, 2000))}
        res["paced_udp"] = [paced(Udp(ports), ports, hz, secs) for hz in (125, 250, 500, 1000)]
        res["paced_xmlrpc"] = [paced(Rpc(ports), ports, hz, secs) for hz in (125, 250, 500)]
        res["udp_flat_out"] = firehose(ports, 5 * n)
        res["cnde_feedback"] = [feedback(ports, p, secs) for p in (8, 4, 1)]
    with mock("--ephemeral") as ports:
        res["client_stream"] = [stream_once(ports, t, secs, f) for t, f in
                                (("udp", False), ("udp", True), ("tcp", False), ("xmlrpc", False))]
        res["watchdogs"] = watchdogs(ports)
    if a.sdk:
        res["official_python_sdk"] = official(a.sdk, min(n, 2000))
    text = json.dumps(res, indent=1)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
