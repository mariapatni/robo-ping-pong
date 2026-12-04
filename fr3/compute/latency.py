"""Loopback UDP, loopback XML-RPC (the FAIRINO SDK's protocol) and small-MLP inference. usage: latency.py OUT.json"""
import json, os, socket, subprocess, sys, threading, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

def stats(us):
    a = np.asarray(us); return dict(n=len(a), **{k: round(float(np.percentile(a, p)), 1) for k, p in
                                    (("p50", 50), ("p99", 99), ("p99_9", 99.9), ("max", 100))})

def timed(f, n, pace=0.0):
    out = []
    for _ in range(n):
        t = time.perf_counter_ns(); f(); out.append((time.perf_counter_ns() - t) / 1e3)
        if pace: time.sleep(pace)
    return stats(out)

ECHO = """
import socket,sys
s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); s.bind(('127.0.0.1',0)); print(s.getsockname()[1],flush=True)
while True:
    d,a=s.recvfrom(2048); s.sendto(d,a)
    if d==b'quit': break
"""
RPC = """
from xmlrpc.server import SimpleXMLRPCServer as S, SimpleXMLRPCRequestHandler as H
class K(H): protocol_version='HTTP/1.1'; disable_nagle_algorithm=True
s=S(('127.0.0.1',0),requestHandler=K,logRequests=False); s.register_function(lambda *a:0,'ServoJ')
print(s.server_address[1],flush=True); s.serve_forever()
"""

def main(out):
    r = {"load_avg": os.getloadavg()}
    p = subprocess.Popen([sys.executable, "-c", ECHO], stdout=subprocess.PIPE, text=True); port = int(p.stdout.readline())
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.connect(("127.0.0.1", port)); s.settimeout(1)
    msg = bytes(128)
    def ping(): s.send(msg); s.recv(2048)
    r["udp_rtt_us_paced_2ms"] = timed(ping, 5000, .002)
    s.send(b"quit"); p.wait(3)

    p = subprocess.Popen([sys.executable, "-c", RPC], stdout=subprocess.PIPE, text=True); port = int(p.stdout.readline())
    import xmlrpc.client
    c = xmlrpc.client.ServerProxy(f"http://127.0.0.1:{port}"); j = [0.1] * 6
    r["xmlrpc_servoj_us_paced_4ms"] = timed(lambda: c.ServoJ(j, [0.] * 4, 0., 0., .008, 0., 0.), 2500, .004)
    p.terminate(); p.wait(3)

    import torch; torch.set_num_threads(1)
    rng = np.random.default_rng(0)
    for name, sz in (("24-256-256-6", (24, 256, 256, 6)), ("64-512-512-512-6", (64, 512, 512, 512, 6))):
        W = [(rng.normal(size=(b, a)).astype("f4") / a**.5, np.zeros(b, "f4")) for a, b in zip(sz, sz[1:])]
        x = rng.normal(size=sz[0]).astype("f4")
        def f():
            h = x
            for i, (w, b) in enumerate(W):
                h = w @ h + b
                if i < len(W) - 1: h = np.tanh(h)
            return h
        layers = []
        for i, (a, b) in enumerate(zip(sz, sz[1:])): layers += [torch.nn.Linear(a, b)] + ([torch.nn.Tanh()] if i < len(sz) - 2 else [])
        net = torch.nn.Sequential(*layers); tx = torch.from_numpy(x)
        def g():
            with torch.inference_mode(): return net(tx)
        for k, fn in (("numpy", f), ("torch", g)):
            timed(fn, 200); r[f"mlp_{name}_{k}_us"] = timed(fn, 20000)
            r[f"mlp_{name}_{k}_us_paced_8ms"] = timed(fn, 1000, .008)
    json.dump(r, open(out, "w"), indent=1); print(json.dumps(r, indent=1))

if __name__ == "__main__": main(sys.argv[1])
