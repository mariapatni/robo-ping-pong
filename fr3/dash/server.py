"""The FR3 dashboard server.

    .venv/bin/python -m fr3.dash                http://localhost:8800
    .venv/bin/python -m fr3.dash --port 8810

Local only. It binds 127.0.0.1, answers only to a local Host name, accepts
POSTs only as JSON from its own pages, and serves files from a short list of
folders. It never opens a camera or a serial port itself: the hardware watcher
(hardware.py) starts and stops the camera's own stream process as cameras come and go.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
import time
from concurrent.futures import TimeoutError as FutureTimeout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from . import cards, check, longest, paths, results, training
from .world import SIZES, World

MAX_BODY = 64 * 1024
FILE_TYPES = {".png", ".jpg", ".jpeg", ".webp", ".mp4"}  # all that /files/ ever serves
FILE_ROOTS = {"policies": lambda: paths.POLICIES, "bench": lambda: paths.BENCH}
LOCAL = {"localhost", "127.0.0.1", "[::1]"}
CSP = "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    world: World = None  # set by make_server
    longest: longest.Longest = None

    def log_message(self, *a):
        pass

    # -- sending ---------------------------------------------------------------

    def _send(self, code, body: bytes, ctype: str, extra: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", CSP)
        h = {"Cache-Control": "no-store", **(extra or {})}
        for k, v in h.items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, default=float).encode(), "application/json")

    def _no(self, code, why):
        self._json({"error": why}, code)

    # -- who may ask -------------------------------------------------------------

    def _host_ok(self) -> bool:
        host = self.headers.get("Host", "")
        name, _, port = host.rpartition(":") if re.search(r":\d+$", host) else (host, "", "")
        return name in LOCAL and port in ("", str(self.server.server_address[1]))

    def _origin_ok(self) -> bool:
        if self.headers.get("Sec-Fetch-Site", "same-origin") not in ("same-origin", "none"):
            return False
        o = self.headers.get("Origin")
        return o is None or o in {f"http://{h}:{self.server.server_address[1]}" for h in LOCAL}

    def _refuse(self, code, why):
        """Say no, after reading what was sent so that the answer gets through."""
        try:
            n = min(max(int(self.headers.get("Content-Length", 0)), 0), 1 << 20)
        except ValueError:
            n = 0
        self.rfile.read(n)
        self.close_connection = True
        self._no(code, why)

    # -- GET -------------------------------------------------------------------------

    def do_GET(self):
        try:
            if not self._host_ok():
                return self._no(403, "only on this computer")
            u = urlparse(self.path)
            path, query = unquote(u.path), parse_qs(u.query)
            if path in ("/", "/index.html"):
                return self._static(paths.STATIC / "index.html")
            if path == "/theme.css":
                return self._static(paths.THEME)
            if path.startswith("/static/"):
                p = paths.inside(paths.STATIC, path[len("/static/"):])
                return self._static(p) if p else self._no(404, "not found")
            if path == "/api/state":
                return self._json({**self.world.state(), "training": training.status()})
            if path == "/api/cameras":
                return self._json(self._cameras())
            if path == "/api/policies":
                return self._json(cards.policies())
            if path == "/api/curve":
                c = cards.curve_of(query.get("id", [""])[0])
                return self._json(c) if c is not None else self._no(404, "no curve")
            if path == "/api/results":
                return self._json(results.view())
            if path == "/api/rules":
                return self._json({"markdown": paths.RULES.read_text()})
            if path == "/api/check":
                return self._json(check.run(sim_result=self.world.check_policy))
            if path == "/api/longest":
                return self._json(self.longest.view(query.get("person", ["0"])[0] == "1"))
            if path == "/api/longest/arcs":
                d = longest.replay(query.get("run", [""])[0])
                return self._json(d) if d is not None else self._no(404, "no such run")
            if path == "/api/checklist":
                return self._checklist(query)
            m = re.fullmatch(r"/stream/([a-z0-9\-]+)/(main|thumb)\.jpg", path)
            if m:
                return self._frame(m.group(1), m.group(2), query)
            m = re.fullmatch(r"/picture/([a-z0-9\-]+)", path)
            if m:
                return self._picture(m.group(1))
            if path.startswith("/files/"):
                return self._file(path[len("/files/"):])
            self._no(404, "not found")
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as e:
            self._no(500, f"{type(e).__name__}: {e}")

    do_HEAD = do_GET

    def _static(self, p: Path):
        if not p.is_file():
            return self._no(404, "not found")
        ctype = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype.endswith("javascript"):
            ctype += "; charset=utf-8"
        self._send(200, p.read_bytes(), ctype)

    def _cameras(self):
        w, now, out = self.world, time.time(), []
        for c in w.cameras():
            row = {k: c.get(k) for k in ("id", "name", "kind", "note")}
            row["calibrate"] = c["id"] == w.settings["camera"]
            if c.get("kind") == "sim":
                ok = w.arm is not None and w.arm.camera(c.get("camera", "")) >= 0
                row.update(live=ok, empty=None if ok else (w.error or "the sim has no camera by this name"))
            elif c.get("kind") == "file":
                p = self._stream_file(c)
                made = p.stat().st_mtime if p else None
                live = made is not None and now - made < float(c.get("stale_s", 10))
                # An old picture would pass for a live one, so it is not shown.
                row.update(live=live, empty=None if live else "No picture yet" if made is None else
                           f"Stalled, last picture {time.strftime('%d %b', time.localtime(made)).lstrip('0')}")
            else:
                row.update(live=False, empty="Not connected")
            out.append(row)
        t = training.status()
        if t and t["frame"]:  # the job being trained shows itself, while it runs
            out.insert(0, {"id": "training", "name": "Training", "kind": "training", "note": t["name"], "calibrate": False,
                           "live": t["state"] == "running", "empty": None})
        return out

    @staticmethod
    def _stream_file(c):
        """A file-backed camera may only be a picture under out/."""
        p = paths.inside(paths.ROOT / "out", str(c.get("path", "")).removeprefix("out/"))
        return p if p and p.suffix in (".jpg", ".jpeg", ".png") and p.is_file() else None

    def _frame(self, cam, size, query):
        try:
            after = int(query.get("after", ["-1"])[0])
        except ValueError:
            after = -1
        if cam == "training":
            p = training.frame_path()
            return self._poll_file(p, size, after) if p else self._no(404, "no picture")
        c = next((c for c in self.world.cameras() if c["id"] == cam), None)
        if c is None:
            return self._no(404, "no such camera")
        if c.get("kind") == "sim":
            got = self.world.frame(cam, size, after, wait=1.5 if size == "main" else 0.0)  # thumbs never hold a connection
            if got is None:
                return self._send(204, b"", "image/jpeg")
            return self._send(200, got[1], "image/jpeg", {"X-Frame": str(got[0])})
        p = self._stream_file(c) if c.get("kind") == "file" else None
        if p is None:
            return self._no(404, "no picture")
        return self._poll_file(p, size, after)

    def _poll_file(self, p, size, after):
        for _ in range(30 if size == "main" else 1):
            stamp = p.stat().st_mtime_ns // 1_000_000
            if stamp != after:
                return self._send(200, p.read_bytes(), mimetypes.guess_type(p.name)[0], {"X-Frame": str(stamp)})
            time.sleep(0.05)
        self._send(204, b"", "image/jpeg")

    def _checklist(self, query):
        card = self._card(query.get("id", [""])[0])
        if card is None:
            return self._no(404, "no such policy")
        target = query.get("target", ["sim"])[0]
        person = query.get("person", ["0"])[0] == "1"
        rows = self.world.checklist(card, target, person)
        allowed = target in (card.get("deploy") or {}).get("targets", []) and card.get("status") == "deployable" and \
            all(r["ok"] for r in rows if r["needed"])
        self._json({"rows": rows, "allowed": allowed})

    @staticmethod
    def _card(pid):
        c = cards.load_policy(pid)
        return None if c is None or c.get("broken") else {**c, "id": pid}

    def _file(self, rel):
        root, _, rest = rel.partition("/")
        base = FILE_ROOTS[root]() if root in FILE_ROOTS else None
        p = paths.inside(base, rest) if base and rest else None
        if p is None or p.suffix.lower() not in FILE_TYPES or not p.is_file():
            return self._no(404, "not found")
        ctype, size = mimetypes.guess_type(p.name)[0], p.stat().st_size
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if m and (m.group(1) or m.group(2)):
            a = int(m.group(1)) if m.group(1) else max(0, size - int(m.group(2)))
            b = min(int(m.group(2)), size - 1) if m.group(1) and m.group(2) else size - 1
            if a > b:
                return self._send(416, b"", ctype, {"Content-Range": f"bytes */{size}"})
            with open(p, "rb") as f:
                f.seek(a)
                data = f.read(b - a + 1)
            return self._send(206, data, ctype, {"Content-Range": f"bytes {a}-{b}/{size}", "Accept-Ranges": "bytes"})
        self._send(200, p.read_bytes(), ctype, {"Accept-Ranges": "bytes"})

    def _picture(self, rid):
        """A conclusion's picture, read where it lies. Only a result's own id gets you one."""
        e = results.find(rid)
        p = results.picture_path(e) if e else None
        if p is None:
            return self._no(404, "no picture")
        self._send(200, p.read_bytes(), mimetypes.guess_type(p.name)[0])

    # -- POST ----------------------------------------------------------------------------

    def do_POST(self):
        try:
            if not self._host_ok() or not self._origin_ok():
                return self._refuse(403, "only from this dashboard")
            if self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
                return self._refuse(415, "send JSON")
            try:
                n = int(self.headers.get("Content-Length", ""))
            except ValueError:
                n = -1
            if not 0 <= n <= MAX_BODY:
                return self._refuse(413, "too big")
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._no(400, "not JSON")
            if not isinstance(body, dict):
                return self._no(400, "send an object")
            w = self.world
            routes = {
                "/api/session": lambda: w.new_session(),
                "/api/settings": lambda: w.set_settings(body),
                "/api/calibrate": lambda: w.calibrate(str(body.get("target", "sim")), body.get("person") is True, body.get("find") is True),
                "/api/calibrate/stop": lambda: w.cancel_calibration(),
                "/api/move-camera": lambda: w.move_camera(),
                "/api/deploy": lambda: w.deploy(self._card(body.get("id")), str(body.get("target", "sim")),
                                                body.get("person") is True),
                "/api/longest": lambda: self.longest.start(body.get("person") is True),
                "/api/stop": lambda: w.stop_policy(),
                "/api/ball": lambda: w.ball(str(body.get("do"))),
                "/api/camera/start": lambda: w.hw.start_now(),
            }
            go = routes.get(urlparse(self.path).path)
            if go is None:
                return self._no(404, "not found")
            go()
            self._json({"ok": True, "state": w.state()})
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except PermissionError as e:
            self._no(409, str(e))
        except ValueError as e:
            self._no(400, str(e))
        except FutureTimeout:
            self._no(503, "the sim is busy, try again")
        except Exception as e:
            self._no(500, f"{type(e).__name__}: {e}")


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 64


def make_server(port: int, world: World) -> Server:
    handler = type("BoundHandler", (Handler,), {"world": world, "longest": longest.Longest(world, Handler._card)})
    return Server(("127.0.0.1", port), handler)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="The FR3 dashboard.")
    p.add_argument("--port", type=int, default=8800)
    a = p.parse_args(argv)
    world = World()
    srv = make_server(a.port, world)  # take the port before starting anything
    world.start()
    world.hw.start()  # robot and cameras are noticed as they are turned on and plugged in
    print(f"FR3 dashboard on http://localhost:{a.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        world.hw.stop()
        world.close()
    return 0
