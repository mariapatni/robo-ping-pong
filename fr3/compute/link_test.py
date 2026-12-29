"""First-day link test: how late are replies from the FR3 control box? READ ONLY, sends no motion command.
It opens the SDK's XML-RPC port and calls one read-only getter. Works on macOS and Linux, no SDK needed.

    .venv/bin/python fr3/compute/link_test.py 192.168.58.2 --hz 125 --secs 600

Run it once over the cable on the Mac and once on a Linux node, with the cameras and dashboard running.
Method names vary by firmware: if GetActualJointPosDegree is refused, pass --method."""
import argparse, http.client, json, pathlib, socket, sys, time, xmlrpc.client
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from jitter import go_realtime

class T(xmlrpc.client.Transport):
    def make_connection(self, host):
        if not self._connection or host != self._connection[0]:
            c = http.client.HTTPConnection(host, timeout=0.5); c.connect()       # never hang longer than 0.5 s
            c.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1); self._connection = host, c
        return self._connection[1]

p = argparse.ArgumentParser(); p.add_argument("ip"); p.add_argument("--port", type=int, default=20003)
p.add_argument("--hz", type=float, default=125); p.add_argument("--secs", type=float, default=600)
p.add_argument("--method", default="GetActualJointPosDegree"); p.add_argument("--no-rt", action="store_true")
a = p.parse_args()
if not a.method.startswith("Get"): sys.exit("read-only test: the method name must start with Get")
rpc = getattr(xmlrpc.client.ServerProxy(f"http://{a.ip}:{a.port}", transport=T()), a.method)
period = int(1e9 / a.hz)
if not a.no_rt: go_realtime(period)
rtt, late, errs, end, nxt = [], [], 0, time.perf_counter_ns() + int(a.secs * 1e9), time.perf_counter_ns() + period
while nxt < end:
    time.sleep(max(0, nxt - time.perf_counter_ns()) / 1e9)
    t = time.perf_counter_ns(); late.append((t - nxt) / 1e3)
    try: rpc(0); rtt.append((time.perf_counter_ns() - t) / 1e3)
    except Exception as e:
        errs += 1; print("error:", e)
        if errs > 20: break
    nxt += period
    while nxt < time.perf_counter_ns(): nxt += period
q = lambda v: dict(zip(("p50", "p99", "p99_9", "max"), np.round(np.percentile(v, [50, 99, 99.9, 100]), 1).tolist())) if v else None
print(json.dumps(dict(round_trip_us=q(rtt), loop_late_us=q(late), calls=len(rtt), errors=errs,
                      over_1_period=int(sum(r > period / 1e3 for r in rtt))), indent=1))
