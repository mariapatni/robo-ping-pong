"""Run the whole timing study and write out/fr3/compute/results.json (+ raw .npz).
usage: .venv/bin/python fr3/compute/measure.py [SECONDS=20] [--python-rt]
--python-rt adds only the real-time Python rows to an existing results.json."""
import json, os, pathlib, subprocess, sys, tempfile, time, platform
import numpy as np
HERE = pathlib.Path(__file__).parent; OUT = HERE.parents[1] / "out/fr3/compute"; OUT.mkdir(parents=True, exist_ok=True)
SECS = float(sys.argv[1]) if len(sys.argv) > 1 else 20
EXTRA = "--python-rt" in sys.argv
TMP = pathlib.Path(tempfile.mkdtemp()); BIN = TMP / "jitter"
subprocess.check_call(["cc", "-O2", "-o", str(BIN), str(HERE / "jitter.c")])

def summarise(late_ns, skipped, hz):
    us = late_ns / 1e3; per = 1e6 / hz
    q = lambda p: round(float(np.percentile(us, p)), 1)
    return dict(n=len(us), p50=q(50), p99=q(99), p99_9=q(99.9), max=q(100), skipped_slots=int(skipped),
                missed=int((us >= per).sum()), late_half=int((us >= per / 2).sum()), over_1ms=int((us > 1000).sum()), over_4ms=int((us > 4000).sum()))

def c(hz, mode):
    r = subprocess.run([str(BIN), str(hz), str(SECS), mode], capture_output=True)
    if r.returncode: raise RuntimeError(r.stderr.decode())
    return np.frombuffer(r.stdout, np.int64), int(r.stderr)

def py(hz, mode):
    f = TMP / "l.npy"; r = subprocess.run([sys.executable, str(HERE / "jitter.py"), str(hz), str(SECS), mode, str(f)], capture_output=True, text=True, check=True)
    return np.load(f), int(r.stderr)

CASES = [("Python sleep", py, "sleep"), ("Python sleep+spin", py, "spin"), ("C sleep", c, "sleep"),
         ("C sleep+spin", c, "spin"), ("C real-time sleep", c, "rtsleep"), ("C real-time spin", c, "rtspin")]
PY_RT = [("Python real-time sleep", py, "rtsleep"), ("Python real-time spin", py, "rtspin")]
CASES = PY_RT if EXTRA else CASES + PY_RT
res, raw = (json.load(open(OUT / "results.json")), dict(np.load(OUT / "raw.npz"))) if EXTRA else ({"machine": platform.platform(), "seconds": SECS, "started": time.strftime("%F %T"), "rows": [], "latency": {}}, {})
for cond in ("idle", "load"):
    for hz in (1000, 500, 250, 125):
        for name, fn, mode in CASES:
            ld = None
            if cond == "load":
                ld = subprocess.Popen([sys.executable, str(HERE / "load.py"), str(SECS + 6)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); time.sleep(5)
            l0 = os.getloadavg()[0]
            late, sk = fn(hz, mode)
            res["rows"] = [r for r in res["rows"] if (r["cond"], r["hz"], r["case"]) != (cond, hz, name)]
            row = dict(cond=cond, hz=hz, case=name, load_avg_1m=round(l0, 1), **summarise(late, sk, hz)); res["rows"].append(row); raw[f"{cond}|{hz}|{name}"] = late
            print(row, flush=True)
            if ld: ld.wait()
    if EXTRA:
        json.dump(res, open(OUT / "results.json", "w"), indent=1); np.savez_compressed(OUT / "raw.npz", **raw); continue
    ld = subprocess.Popen([sys.executable, str(HERE / "load.py"), "90"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) if cond == "load" else None
    if ld: time.sleep(5)
    subprocess.run([sys.executable, str(HERE / "latency.py"), str(TMP / "lat.json")], check=True, stdout=subprocess.DEVNULL)
    res["latency"][cond] = json.load(open(TMP / "lat.json"))
    if ld: ld.wait()
    res["finished"] = time.strftime("%F %T")
    json.dump(res, open(OUT / "results.json", "w"), indent=1); np.savez_compressed(OUT / "raw.npz", **raw)
