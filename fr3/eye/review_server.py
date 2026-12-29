"""The label review page, on this Mac, saving every edit to disk at once.

    out/fr3/eye/venv/bin/python -m fr3.eye.review_server        http://localhost:8877

Serves out/fr3/eye/review/. Edits: out/fr3/eye/edits.json (the newest of each picture, replaced
atomically) and out/fr3/eye/edits.jsonl (every save ever made, only appended to). Listens on this
machine only, and takes edits only from its own page.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

EYE = Path(__file__).resolve().parents[2] / "out" / "fr3" / "eye"
EDITS, LOG, PORT = EYE / "edits.json", EYE / "edits.jsonl", 8877
IDS = {r["id"] for r in json.loads((EYE / "draft.json").read_text())}
HOSTS = {f"localhost:{PORT}", f"127.0.0.1:{PORT}"}
lock = threading.Lock()


def read() -> dict:
    return json.loads(EDITS.read_text()) if EDITS.exists() else {}


def clean(v) -> dict:
    num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
    c = [{k: o[k] for k in "xyrk"} for o in v["c"]]
    if v["s"] not in ("", "ok", "drop") or not all(num(o["x"]) and num(o["y"]) and num(o["r"]) and o["r"] > 0 and o["k"] in ("orange", "white", "black") for o in c):
        raise ValueError
    return {"c": c, "s": v["s"]}


class H(SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.headers.get("Host") not in HOSTS:
            return self.send(403, {})
        if self.path == "/edits":
            with lock:
                return self.send(200, read())
        super().do_GET()

    def do_POST(self):
        if self.path != "/edits" or self.headers.get("Host") not in HOSTS or self.headers.get("Origin") not in {f"http://{h}" for h in HOSTS}:
            return self.send(403, {})
        try:
            n = int(self.headers.get("Content-Length", 0))
            new = {k: clean(v) for k, v in json.loads(self.rfile.read(min(n, 4_000_000))).items() if k in IDS}
        except Exception:
            return self.send(400, {})
        with lock:
            with open(LOG, "a") as f:
                f.write(json.dumps({"t": time.time(), "edits": new}) + "\n")
                f.flush()
                os.fsync(f.fileno())
            all_ = {**read(), **new}
            tmp = EDITS.with_suffix(".tmp")
            tmp.write_text(json.dumps(all_, indent=0))
            os.replace(tmp, EDITS)
        self.send(200, {"saved": len(new), "total": len(all_)})


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", PORT), partial(H, directory=str(EYE / "review"))).serve_forever()
