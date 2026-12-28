"""Record both cameras, every frame, as video with exact frame times, and the arm's joints: for experiments whose
pictures are studied afterwards (e.g. the ball rolled off the paddle's rim, 2026-12-09).

    .venv/bin/python -m fr3.cams.record_pair --name rolloff --seconds 600      # tmux, fr3.cams.stream stopped

Writes out/fr3/cams/record/<time>-<name>/: elp-a/000000.jpg ..., elp-b/..., frames.jsonl (cam, n, recv, pts: one line per
frame written, in the video's order), joints.jsonl (Mac time, joints deg, every 20 ms), notes.json. Keeps the
dashboard's live pictures (out/fr3/cams/live/<label>.jpg) updating. The pictures show a private home: out/ only.
Ctrl-C stops it cleanly. Every frame is its own JPEG: nothing to close, so a crash loses nothing already written
(2026-12-09: two cv2.VideoWriter encoders died silently after 90 s and left unreadable mp4s).
"""

from __future__ import annotations

import argparse
import json
import queue
import threading
import time

import cv2

from fr3.dash import paths

from .avcam import AvCam

OUT = paths.ROOT / "out" / "fr3" / "cams" / "record"
LIVE = paths.ROOT / "out" / "fr3" / "cams" / "live"


class Writer(threading.Thread):
    def __init__(self, cam, label, folder, log):
        super().__init__(daemon=True)
        self.cam, self.label, self.log, self.q, self.on = cam, label, log, queue.Queue(maxsize=240), True
        self.dir = folder / label
        self.dir.mkdir(parents=True, exist_ok=True)
        self.n = self.dropped = 0

    def run(self):
        while self.on or not self.q.empty():
            try:
                recv, pts, img = self.q.get(timeout=0.2)
            except queue.Empty:
                continue
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if ok:
                (self.dir / f"{self.n:06d}.jpg").write_bytes(buf.tobytes())
                self.log.put({"cam": self.label, "n": self.n, "recv": recv, "pts": pts})
                self.n += 1


def main(argv=None) -> int:
    from .stereo_calib import present_uids
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--seconds", type=float, default=600)
    ap.add_argument("--host", default="192.168.57.2")
    a = ap.parse_args(argv)
    folder = OUT / f"{time.strftime('%Y%m%d-%H%M%S')}-{a.name}"
    folder.mkdir(parents=True, exist_ok=True)
    uids = present_uids()
    cams = {lab: AvCam("id:" + uids[lab], 1280, 720, 80.0, label=lab).start() for lab in ("elp-a", "elp-b")}
    end = time.time() + 15
    while min(len(c.recv) for c in cams.values()) < 20:
        if time.time() > end:
            for c in cams.values():
                c.stop()
            raise SystemExit("a camera sent no pictures: stop fr3.cams.stream; run in tmux")
        time.sleep(0.05)
    log = queue.Queue()
    writers = {lab: Writer(c, lab, folder, log) for lab, c in cams.items()}
    for w in writers.values():
        w.start()
    stop = threading.Event()

    def joints():
        from fr3.comms.jog_in import read
        ports = {"xmlrpc": 20003, "cnde": 20005, "udp": 20007, "tcp": 8080}
        with open(folder / "joints.jsonl", "w") as fh:
            while not stop.is_set():
                try:
                    s = read(a.host, ports)
                    fh.write(json.dumps({"t": time.monotonic(), "q_deg": s["actual_joint_pos"]}) + "\n")
                except Exception as e:  # noqa: BLE001 - the arm may be off: keep recording pictures
                    fh.write(json.dumps({"t": time.monotonic(), "error": str(e)[:80]}) + "\n")
                    time.sleep(1.0)
                time.sleep(0.1)
    threading.Thread(target=joints, daemon=True).start()
    (folder / "notes.json").write_text(json.dumps({"name": a.name, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                                                   "clock": "recv: time.monotonic at arrival; pts: AVFoundation host clock",
                                                   "uids": uids}, indent=1))
    print("recording to", folder.relative_to(paths.ROOT), flush=True)
    last = {lab: None for lab in cams}
    t0, shown = time.time(), 0.0
    fh = open(folder / "frames.jsonl", "w")
    try:
        while time.time() - t0 < a.seconds:
            for lab, c in cams.items():
                n = len(c.recv)
                if last[lab] is None:
                    last[lab] = n
                    continue
                if n > last[lab]:
                    t, img = c.latest()
                    skipped = n - last[lab] - 1  # frames that came in while we were busy: counted, not written
                    writers[lab].dropped += max(skipped, 0)
                    last[lab] = n
                    try:
                        writers[lab].q.put_nowait((t, c.pts_list[n - 1] if len(c.pts_list) >= n else None, img))
                    except queue.Full:
                        writers[lab].dropped += 1
            while not log.empty():
                fh.write(json.dumps(log.get()) + "\n")
            fh.flush()
            if time.time() - shown > 0.25:
                shown = time.time()
                for lab, c in cams.items():
                    _, img = c.latest()
                    if img is not None:
                        LIVE.mkdir(parents=True, exist_ok=True)
                        tmp = LIVE / f".{lab}.tmp.jpg"
                        cv2.imwrite(str(tmp), cv2.resize(img, (640, 360)))
                        tmp.replace(LIVE / f"{lab}.jpg")
                el = time.time() - t0
                if int(el) % 10 == 0 and el - int(el) < 0.25:
                    print(f"{el:5.0f} s  written {[w.n for w in writers.values()]}  dropped {[w.dropped for w in writers.values()]}", flush=True)
            time.sleep(0.002)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        for w in writers.values():
            w.on = False
        for w in writers.values():
            w.join(timeout=30)
        while not log.empty():
            fh.write(json.dumps(log.get()) + "\n")
        fh.close()
        for c in cams.values():
            c.stop()
        summ = {lab: {"written": w.n, "dropped": w.dropped} for lab, w in writers.items()}
        (folder / "summary.json").write_text(json.dumps(summ, indent=1))
        print("done:", summ, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
