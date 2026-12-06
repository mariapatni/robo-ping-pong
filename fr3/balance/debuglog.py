"""A per-frame debug record of Balance 3 on the real FR3: what the camera saw, where we thought the ball was, what
the policy chose, and the picture it chose from.

    rec = Recorder(new_run_dir(), paddle, home_rad=pol.home)
    rec.frame(idx, t_cam, img, q_rad, res)                     # every camera frame, after Tracker.step
    rec.beat(t, k, idx, q_rad, goal_rad, answer, think_s)      # every beat, after the policy answers
    rec.close()                                                # flush, then summary.json

    .venv/bin/python -m fr3.balance.debuglog out/fr3/balance/real/<run>               # numbers
    .venv/bin/python -m fr3.balance.debuglog out/fr3/balance/real/<run> --sheet --mp4 # pictures, drawn on

A run directory (out/fr3/balance/real/<run>/) holds:
  frames.jsonl     one line per camera frame: index, camera time, ball pixel (u, v, r) or null, the ball in the face
                   frame from the arm's kinematics (x, y, height, mm), tracker mode, find time
  beats.jsonl      one line per beat: time, beat, the ball the policy was given, its answer, the joints commanded and
                   measured (deg), think time, the frame index of the input picture, the picture's file name
  tags.jsonl       one line per tag look (a few a second, on a crop around the paddle): which STag is seen (8 = hitting
                   side faces the camera, 9 = lid side), where that tag alone puts the paddle face centre, where the
                   kinematics put it, the difference, and the ball relative to the tag's own face
  pictures/beat-NNNNN.jpg   the raw input frame of each beat (sensor orientation, no overlay)
  summary.json     written by close(): counts, drops, found %, timing medians

The control loop never waits on this: lines and pictures go to background threads through queues; when the picture
queue is full the picture is dropped (and counted), never waited for. The tag thread takes only the newest frame,
and only when it is idle.

The pictures show a private home: they stay in out/ (git-ignored). Never put them in the repo or an artifact.
"""

from __future__ import annotations

import argparse
import json
import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from fr3.cams import ball as B

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out" / "fr3" / "balance" / "real"
TAG_GROW = 120          # px grown around the paddle's outline: the tags sit on the holder beside the blade
TAG_PERIOD = 0.10       # s: at most this often a frame is handed to the tag thread
REFINE_MIN_SIDE = 60.0  # px: smaller tags take their distance from STag's own corners (see look_for_tags)
PICTURE_QUEUE = 32      # beat pictures waiting for the JPEG writer before new ones are dropped
LINE_QUEUE = 200_000    # JSON lines waiting (never full in practice; counted if it is)
JPEG_QUALITY = 90
SIDES = {8: "hitting", 9: "lid"}
_STOP = object()


def new_run_dir(label: str = "") -> Path:
    return OUT / (time.strftime("%Y%m%d-%H%M%S") + (f"-{label}" if label else ""))


def _r(x, k=2):
    return None if x is None else [round(float(v), k) for v in x]


def _mm(x, k=1):
    return None if x is None else [round(1e3 * float(v), k) for v in x]


# -- the tags' geometry ---------------------------------------------------------------------------------------------

def load_marks(calib_file: Path) -> dict:
    """{tag id: {"size": m, "T_ft": tag in flange, "side": ...}} from a calibration json."""
    d = json.loads(Path(calib_file).read_text())
    r, s = d["result"], d.get("settings", {})
    out = {}
    for tid, key, size in [(int(s.get("id", 8)), "marker_on_flange", s.get("size_mm", 70.0)),
                           (int(s.get("back_id", 9)), "back_marker_on_flange", s.get("back_size_mm", 56.0))]:
        if r.get(key):
            out[tid] = {"size": float(size) / 1000, "T_ft": B._T(r[key]["position_m"], r[key]["quat_xyzw"]),
                        "side": SIDES.get(tid, "?")}
    return out


def face_from_tag(paddle: B.Paddle, T_ft, T_cm) -> np.ndarray:
    """The paddle face frame in the base frame as one tag alone sees it: T_bc @ T_cm @ inv(T_ft) @ face_in_flange."""
    return paddle.T_bc @ T_cm @ np.linalg.inv(T_ft) @ paddle.geo.face


def ray_on_plane(paddle: B.Paddle, uv, F) -> np.ndarray | None:
    """Where the pixel's line of sight meets the plane BALL_R above face frame F (base frame), like Paddle.to_base."""
    from fr3.cams.calibrate import undistort
    f, cx, cy = paddle.lens[:3]
    u, v = undistort(paddle.lens, np.array([uv[:2]], float))[0]
    ray = paddle.T_bc[:3, :3] @ np.array([(u - cx) / f, (v - cy) / f, 1.0])
    o = paddle.T_bc[:3, 3]
    n, p0 = F[:3, 2], F[:3, 3] + B.BALL_R * F[:3, 2]
    den = ray @ n
    if abs(den) < 1e-6:
        return None
    s = ((p0 - o) @ n) / den
    return o + s * ray if s > 0 else None


def tag_view(paddle: B.Paddle, marks: dict, tid: int, corners, q, ball_px=None, depth_corners=None) -> dict:
    """One seen tag (full-frame corners, detect()'s convention): which side faces the camera, the face centre it
    implies, the kinematics' face centre, their difference, and the ball relative to the tag's face.
    depth_corners: if given, the tag's distance from the camera comes from these corners instead (direction and
    tilt still from `corners`)."""
    from fr3.cams.calibrate import marker_in_camera, side_px
    m = marks[tid]
    T_cm = marker_in_camera(paddle.lens, np.asarray(corners, float), m["size"])
    if depth_corners is not None:
        t = marker_in_camera(paddle.lens, np.asarray(depth_corners, float), m["size"])[:3, 3]
        T_cm[:3, 3] *= np.linalg.norm(t) / np.linalg.norm(T_cm[:3, 3])
    F_tag = face_from_tag(paddle, m["T_ft"], T_cm)
    F_fk = paddle.geo.face_T(q)
    d = F_tag[:3, 3] - F_fk[:3, 3]
    cosang = float(np.clip(F_tag[:3, 2] @ F_fk[:3, 2], -1, 1))
    # a wrong distance slides the tag and the face with it along the line of sight to the TAG: split along that
    ray = (paddle.T_bc @ T_cm)[:3, 3] - paddle.T_bc[:3, 3]
    ray /= np.linalg.norm(ray)
    out = {"id": tid, "side": m["side"], "side_px": round(side_px(np.asarray(corners, float)), 1),
           "dist_m": round(float(np.linalg.norm(T_cm[:3, 3])), 3),
           "centre_tag_mm": _mm(F_tag[:3, 3]), "centre_fk_mm": _mm(F_fk[:3, 3]),
           "diff_mm": round(1e3 * float(np.linalg.norm(d)), 1),
           # along the line of sight to the tag (depth, from the tag's size: weak for a small tag) and across it
           "diff_along_ray_mm": round(1e3 * float(d @ ray), 1),
           "diff_across_ray_mm": round(1e3 * float(np.linalg.norm(d - (d @ ray) * ray)), 1),
           "diff_face_mm": _mm(F_fk[:3, :3].T @ d),  # along the FK face's x, y and its normal
           "normal_diff_deg": round(float(np.degrees(np.arccos(cosang))), 2),
           "ball_tag_face_mm": None, "ball_fk_face_mm": None}
    if ball_px is not None:
        b = ray_on_plane(paddle, ball_px, F_tag)
        if b is not None:
            out["ball_tag_face_mm"] = _mm(F_tag[:3, :3].T @ (b - F_tag[:3, 3]))
        b = ray_on_plane(paddle, ball_px, F_fk)
        if b is not None:
            out["ball_fk_face_mm"] = _mm(F_fk[:3, :3].T @ (b - F_fk[:3, 3]))
    return out


def tag_box(paddle: B.Paddle, q, grow=TAG_GROW, shape=(B.H, B.W)):
    """(x0, y0, x1, y1): the paddle's outline grown by `grow` px, clipped to the picture."""
    poly = paddle.outline(q, 0.0, n=24)
    x0, y0 = np.floor(poly.min(0)).astype(int) - grow
    x1, y1 = np.ceil(poly.max(0)).astype(int) + grow
    return max(int(x0), 0), max(int(y0), 0), min(int(x1), shape[1]), min(int(y1), shape[0])


def look_for_tags(paddle: B.Paddle, marks: dict, crop, off, q, ball_px=None, corners=None) -> list[dict]:
    """Every one of our tags in a crop whose top-left is at `off` (x, y) of the full frame.

    Which corners give the pose (corners="raw" | "refined" | "mixed"; None picks by size). On the first real run
    (20261206-012912-shadow: tag 8, 36 px across, 1.51 m away, 300 frames) the two corner readings fail differently:
      refined (calibrate.refine_corners)  every edge ~0.5 px inside STag's own: the tag reads 3% small, 54 mm too
                                          far along the line of sight; but across it steady, 3.2 mm (p95 3.8)
      raw (STag's corners)                depth right to 3 mm (median), but across the line of sight 8 mm (p95 12)
    So below REFINE_MIN_SIDE px the pose is "mixed": direction and tilt from the refined corners, distance from
    STag's. Above it the refined corners alone (as the calibration uses). All three readings are logged under
    "raw" / "refined" / "mixed" so this can be judged on more runs. Depth from a 36 px tag stays the weak part
    (0.5 px per edge is ~50 mm): diff_across_ray_mm is the number to trust most."""
    from fr3.cams.calibrate import detect, refine_corners, side_px
    seen = []
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    o = np.array(off, float)
    keep = ("side_px", "dist_m", "diff_mm", "diff_along_ray_mm", "diff_across_ray_mm", "normal_diff_deg")
    for tid, px in detect(gray):
        if tid not in marks:
            continue
        raw = np.asarray(px, float) + o
        ref = np.asarray(refine_corners(gray, np.asarray(px, float)), float) + o
        how = corners or ("refined" if side_px(raw) >= REFINE_MIN_SIDE else "mixed")
        args = {"raw": (raw, None), "refined": (ref, None), "mixed": (ref, raw)}
        try:
            v = tag_view(paddle, marks, tid, args[how][0], q, ball_px, args[how][1])
            v["corners"] = how
            v["px_raw"], v["px_refined"] = _r(raw.ravel()), _r(ref.ravel())
            for name, (c, dc) in args.items():
                w = v if name == how else tag_view(paddle, marks, tid, c, q, None, dc)
                v[name] = {k: w[k] for k in keep}
            seen.append(v)
        except Exception as e:  # noqa: BLE001 - a bad reading is logged, never fatal
            seen.append({"id": tid, "error": repr(e)})
    return seen


# -- the recorder ---------------------------------------------------------------------------------------------------

class Recorder:
    """Per-frame and per-beat debug files for one run. frame()/beat() return at once; close() flushes."""

    def __init__(self, run_dir, paddle: B.Paddle | None = None, home_rad=None, tags=True, jpeg_quality=JPEG_QUALITY,
                 picture_queue=PICTURE_QUEUE, tag_period=TAG_PERIOD):
        run_dir = Path(run_dir)
        if not run_dir.is_absolute() and len(run_dir.parts) == 1:
            run_dir = OUT / run_dir
        self.dir = run_dir
        (self.dir / "pictures").mkdir(parents=True, exist_ok=True)
        self.p = paddle
        self.home = None if home_rad is None else np.asarray(home_rad, float)
        self.q_jpeg, self.tag_period = int(jpeg_quality), float(tag_period)
        self.t0 = time.perf_counter()
        self.n = {"frames": 0, "found": 0, "beats": 0, "pictures": 0, "pictures_dropped": 0, "lines_dropped": 0,
                  "tag_looks": 0, "tag_errors": 0, "seen_8": 0, "seen_9": 0}
        self.find_ms, self.think_ms, self.jpeg_ms, self.tag_ms, self.diff_mm = [], [], [], [], []
        self.across_mm, self.along_mm = [], []
        self._last = None  # (idx, t_cam, img, q, res) of the newest frame
        self._auto_idx = 0
        self._lines: queue.Queue = queue.Queue(LINE_QUEUE)
        self._pics: queue.Queue = queue.Queue(max(1, int(picture_queue)))
        self._files = {k: open(self.dir / f"{k}.jsonl", "w") for k in ("frames", "beats", "tags")}
        self._threads = [threading.Thread(target=self._write_lines, daemon=True, name="debuglog-lines"),
                         threading.Thread(target=self._write_pictures, daemon=True, name="debuglog-pictures")]
        self._tag_slot, self._tag_lock, self._tag_wake = None, threading.Lock(), threading.Event()
        self._tag_busy, self._tag_next, self._closing = False, 0.0, False
        self.marks = load_marks(paddle.file) if (tags and paddle is not None) else {}
        if self.marks:  # imports here, before the run: a first import on the tag thread would hold the GIL mid-run
            import stag  # noqa: F401
            from fr3.cams.calibrate import detect
            detect(np.zeros((64, 64), np.uint8))
            self._threads.append(threading.Thread(target=self._tag_loop, daemon=True, name="debuglog-tags"))
        for th in self._threads:
            th.start()
        self._line("frames", {"kind": "start", "wall": time.strftime("%Y-%m-%d %H:%M:%S"),
                              "calibration": None if paddle is None else paddle.file.name,
                              "home_deg": None if self.home is None else _r(np.degrees(self.home), 3)})

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- hooks (control thread) --------------------------------------------------------------------------------
    def frame(self, idx, t_cam, img, q_rad, res) -> None:
        """Every camera frame, after Tracker.step. Keeps a reference to `img` (never written to) until the next."""
        if idx is None:
            idx = self._auto_idx
        self._auto_idx = idx + 1
        res = res or {}
        q = np.asarray(q_rad, float)
        self._last = (idx, t_cam, img, q, res)
        self.n["frames"] += 1
        if res.get("px") is not None:
            self.n["found"] += 1
        if res.get("ms") is not None:
            self.find_ms.append(res["ms"])
        self._line("frames", (idx, t_cam, time.perf_counter() - self.t0, res.get("px"), res.get("face"),
                              res.get("mode"), res.get("ms"), q.tolist()))
        if self.marks and img is not None and not self._tag_busy:
            now = time.perf_counter()
            if now >= self._tag_next:
                self._tag_next = now + self.tag_period
                self._hand_to_tags(idx, t_cam, img, q, res.get("px"))

    def beat(self, t, k, idx, q_rad, goal_rad, answer, think_s) -> None:
        """Every beat, after the policy answers (answer/think_s None on a beat it did not think)."""
        last = self._last
        if idx is None and last is not None:
            idx = last[0]
        res = last[4] if (last is not None and last[0] == idx) else {}
        self.n["beats"] += 1
        if think_s is not None:
            self.think_ms.append(1e3 * think_s)
        pic = None
        if last is not None and last[0] == idx and last[2] is not None:
            name = f"beat-{int(k):05d}.jpg"
            if self._pics.full():
                self.n["pictures_dropped"] += 1
            else:
                try:
                    self._pics.put_nowait((name, last[2].copy()))
                    pic = name
                except queue.Full:
                    self.n["pictures_dropped"] += 1
        self._line("beats", (t, k, idx, res.get("px"), res.get("face"), res.get("base"),
                             None if answer is None else np.asarray(answer, float).tolist(),
                             np.asarray(goal_rad, float).tolist(), np.asarray(q_rad, float).tolist(),
                             think_s, pic))

    def close(self) -> dict:
        if self._closing:
            return self.summary
        self._closing = True
        self._tag_wake.set()
        for th in self._threads:
            if th.name == "debuglog-tags":
                th.join(5)
        self._pics.put(_STOP)
        self._lines.put(_STOP)
        for th in self._threads:
            th.join(30)
        for f in self._files.values():
            f.close()
        med = lambda a: None if not a else round(float(np.median(a)), 3)
        p95 = lambda a: None if not a else round(float(np.percentile(a, 95)), 3)
        n = self.n
        self.summary = {**n, "found_pct": round(100 * n["found"] / max(n["frames"], 1), 1),
                        "seconds": round(time.perf_counter() - self.t0, 2),
                        "find_ms_median": med(self.find_ms), "find_ms_p95": p95(self.find_ms),
                        "think_ms_median": med(self.think_ms), "think_ms_worst": None if not self.think_ms else round(max(self.think_ms), 3),
                        "jpeg_ms_median": med(self.jpeg_ms), "tag_ms_median": med(self.tag_ms),
                        "tag_vs_fk_mm_median": med(self.diff_mm), "tag_vs_fk_mm_p95": p95(self.diff_mm),
                        "tag_vs_fk_across_ray_mm_median": med(self.across_mm), "tag_vs_fk_along_ray_mm_median": med(self.along_mm),
                        "calibration": None if self.p is None else self.p.file.name}
        (self.dir / "summary.json").write_text(json.dumps(self.summary, indent=1))
        return self.summary

    # -- background ----------------------------------------------------------------------------------------------
    def _line(self, kind, rec):
        try:
            self._lines.put_nowait((kind, rec))
        except queue.Full:
            self.n["lines_dropped"] += 1

    def _format(self, kind, rec) -> dict:
        if isinstance(rec, dict):
            return rec
        if kind == "frames":
            idx, t_cam, t, px, face, mode, ms, q = rec
            return {"i": idx, "t_cam": t_cam if not isinstance(t_cam, float) else round(t_cam, 6), "t": round(t, 4),
                    "px": _r(px), "ball_face_fk_mm": _mm(face), "mode": mode,
                    "find_ms": None if ms is None else round(ms, 3), "q_deg": _r(np.degrees(q), 3)}
        t, k, idx, px, face, base, ans, goal, q, think, pic = rec
        out = {"t": round(float(t), 4), "k": k, "i": idx, "px": _r(px), "ball_face_fk_mm": _mm(face), "ball_base_mm": _mm(base),
               "answer_deg": None if ans is None else _r(np.degrees(ans), 3), "goal_deg": _r(np.degrees(goal), 3),
               "q_deg": _r(np.degrees(q), 3), "think_ms": None if think is None else round(1e3 * think, 3), "picture": pic}
        if self.home is not None:
            j = [3, 5]
            out["goal_tilt_deg"] = _r(np.degrees(np.asarray(goal)[j] - self.home[j]), 3)
            out["q_tilt_deg"] = _r(np.degrees(np.asarray(q)[j] - self.home[j]), 3)
        return out

    def _write_lines(self):
        while True:
            item = self._lines.get()
            if item is _STOP:
                break
            kind, rec = item
            try:
                self._files[kind].write(json.dumps(self._format(kind, rec)) + "\n")
            except Exception as e:  # noqa: BLE001
                self._files[kind].write(json.dumps({"error": repr(e)}) + "\n")
        for f in self._files.values():
            f.flush()

    def _write_pictures(self):
        while True:
            item = self._pics.get()
            if item is _STOP:
                break
            name, img = item
            t0 = time.perf_counter()
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.q_jpeg])
            if ok:
                (self.dir / "pictures" / name).write_bytes(buf.tobytes())
                self.n["pictures"] += 1
            self.jpeg_ms.append(1e3 * (time.perf_counter() - t0))

    def _hand_to_tags(self, idx, t_cam, img, q, ball_px):
        x0, y0, x1, y1 = tag_box(self.p, q, shape=img.shape[:2])
        if x1 - x0 < 8 or y1 - y0 < 8:
            return
        crop = img[y0:y1, x0:x1].copy()
        with self._tag_lock:
            self._tag_slot = (idx, t_cam, crop, (x0, y0), q.copy(), None if ball_px is None else list(ball_px))
            self._tag_busy = True
        self._tag_wake.set()

    def _tag_loop(self):
        while True:
            self._tag_wake.wait()
            self._tag_wake.clear()
            with self._tag_lock:
                slot, self._tag_slot = self._tag_slot, None
            if slot is None:
                if self._closing:
                    return
                continue
            idx, t_cam, crop, off, q, ball_px = slot
            t0 = time.perf_counter()
            try:
                seen = look_for_tags(self.p, self.marks, crop, off, q, ball_px)
            except Exception as e:  # noqa: BLE001
                seen = [{"error": repr(e)}]
            ms = 1e3 * (time.perf_counter() - t0)
            self.tag_ms.append(ms)
            self.n["tag_looks"] += 1
            for s in seen:
                if "error" in s:
                    self.n["tag_errors"] += 1
                    continue
                self.n[f"seen_{s['id']}"] = self.n.get(f"seen_{s['id']}", 0) + 1
                self.diff_mm.append(s["diff_mm"])
                self.across_mm.append(s["diff_across_ray_mm"])
                self.along_mm.append(s["diff_along_ray_mm"])
            self._line("tags", {"i": idx, "t_cam": t_cam, "box": [int(off[0]), int(off[1]), int(off[0] + crop.shape[1]), int(off[1] + crop.shape[0])],
                                "ms": round(ms, 2), "faces": [s["side"] for s in seen if "side" in s], "tags": seen})
            with self._tag_lock:
                self._tag_busy = False
            if self._closing:
                return


# -- reading a run back ---------------------------------------------------------------------------------------------

def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def _stats(a) -> str:
    a = np.asarray([v for v in a if v is not None], float)
    if not len(a):
        return "none"
    return f"median {np.median(a):+.1f}, p5 {np.percentile(a, 5):+.1f}, p95 {np.percentile(a, 95):+.1f}, sd {a.std():.1f}"


def report(run_dir: Path) -> str:
    run_dir = Path(run_dir)
    frames = [f for f in _read(run_dir / "frames.jsonl") if "i" in f]
    beats, tags = _read(run_dir / "beats.jsonl"), _read(run_dir / "tags.jsonl")
    out = [f"run {run_dir.name}: {len(frames)} frames, {len(beats)} beats, {len(tags)} tag looks"]
    if frames:
        found = [f for f in frames if f.get("px")]
        out.append(f"ball found in {100 * len(found) / len(frames):.1f}% of frames "
                   f"(find ms {_stats([f.get('find_ms') for f in frames])})")
        modes = {}
        for f in frames:
            modes[f.get("mode")] = modes.get(f.get("mode"), 0) + 1
        out.append("tracker modes: " + ", ".join(f"{k} {v}" for k, v in sorted(modes.items(), key=lambda kv: -kv[1])))
        face = [f["ball_face_fk_mm"] for f in found if f.get("ball_face_fk_mm")]
        for j, name in enumerate(("x", "y", "height")):
            out.append(f"ball {name} on face (FK) mm: {_stats([v[j] for v in face])}")
        ts = [f["t"] for f in frames]
        if len(ts) > 2:
            out.append(f"frame gap ms: {_stats(1e3 * np.diff(ts))}")
    if beats:
        pics = sum(1 for b in beats if b.get("picture"))
        out.append(f"beats with a ball: {sum(1 for b in beats if b.get('px'))}/{len(beats)}, pictures {pics}, "
                   f"think ms {_stats([b.get('think_ms') for b in beats])}")
        if beats[0].get("goal_tilt_deg") is not None:
            for j, name in enumerate(("j4", "j6")):
                out.append(f"commanded tilt {name} deg: {_stats([b['goal_tilt_deg'][j] for b in beats])}")
    seen = [s for t in tags for s in t.get("tags", []) if "diff_mm" in s]
    if tags:
        by = {}
        for s in seen:
            by.setdefault(s["id"], []).append(s)
        out.append(f"tags seen in {sum(1 for t in tags if t.get('tags'))}/{len(tags)} looks: " +
                   (", ".join(f"tag {k} ({SIDES.get(k, '?')} side) {len(v)}" for k, v in sorted(by.items())) or "none"))
        for k, v in sorted(by.items()):
            out.append(f"  tag {k}: paddle centre tag-vs-FK mm {_stats([s['diff_mm'] for s in v])}; "
                       f"across the line of sight {_stats([s.get('diff_across_ray_mm') for s in v])}, "
                       f"along it {_stats([s.get('diff_along_ray_mm') for s in v])}; "
                       f"along face x {_stats([s['diff_face_mm'][0] for s in v])}, y {_stats([s['diff_face_mm'][1] for s in v])}, "
                       f"normal {_stats([s['diff_face_mm'][2] for s in v])}; tilt deg {_stats([s['normal_diff_deg'] for s in v])}")
            both = [(s["ball_tag_face_mm"], s["ball_fk_face_mm"]) for s in v if s.get("ball_tag_face_mm") and s.get("ball_fk_face_mm")]
            if both:
                d = np.array([np.subtract(a, b) for a, b in both])
                out.append(f"  tag {k}: ball on face, tag minus FK mm: x {_stats(d[:, 0])}, y {_stats(d[:, 1])}")
    return "\n".join(out)


def _out_ok(path: Path):
    """Drawn pictures show a private home: never anywhere in the repo but out/."""
    p = path.resolve()
    try:
        p.relative_to(ROOT)
    except ValueError:
        return
    try:
        p.relative_to(ROOT / "out")
    except ValueError:
        raise SystemExit(f"refusing to write {p}: inside the repo, pictures go only under out/")


def drawn(run_dir: Path, b: dict, paddle: B.Paddle | None = None):
    """A beat's picture with the ball circle and the command drawn on, turned upright like the dashboard's."""
    img = cv2.imread(str(Path(run_dir) / "pictures" / b["picture"]))
    if img is None:
        return None
    if paddle is not None and b.get("q_deg"):
        cv2.polylines(img, [np.round(paddle.outline(np.radians(b["q_deg"]), 0.0)).astype(np.int32)], True, (60, 200, 60), 1, cv2.LINE_AA)
    if b.get("px"):
        u, v, r = b["px"]
        cv2.circle(img, (round(u), round(v)), max(3, round(r) + 3), (0, 255, 255), 2, cv2.LINE_AA)
    up = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    f = b.get("ball_face_fk_mm")
    tilt = b.get("goal_tilt_deg")
    lines = [f"beat {b['k']}  t {b['t']:.2f} s  frame {b['i']}",
             (f"ball {f[0]:+.0f}, {f[1]:+.0f} mm" if f else "no ball") +
             (f"   tilt j4 {tilt[0]:+.1f} j6 {tilt[1]:+.1f}" if tilt else "")]
    cv2.rectangle(up, (0, 0), (up.shape[1], 54), (27, 67, 50), -1)
    for i, s in enumerate(lines):
        cv2.putText(up, s, (8, 22 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (233, 242, 246), 1, cv2.LINE_AA)
    return up


def contact_sheet(run_dir: Path, out: Path, n=48, cols=8, width=240, paddle=None) -> int:
    beats = [b for b in _read(Path(run_dir) / "beats.jsonl") if b.get("picture")]
    if not beats:
        return 0
    pick = [beats[i] for i in np.unique(np.linspace(0, len(beats) - 1, min(n, len(beats))).round().astype(int))]
    tiles = []
    for b in pick:
        im = drawn(run_dir, b, paddle)
        if im is not None:
            tiles.append(cv2.resize(im, (width, round(im.shape[0] * width / im.shape[1])), interpolation=cv2.INTER_AREA))
    if not tiles:
        return 0
    h = tiles[0].shape[0]
    rows = -(-len(tiles) // cols)
    sheet = np.zeros((rows * h, cols * width, 3), np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet[r * h:r * h + t.shape[0], c * width:(c + 1) * width] = t[:h]
    _out_ok(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return len(tiles)


def movie(run_dir: Path, out: Path, fps=20.0, paddle=None) -> int:
    beats = [b for b in _read(Path(run_dir) / "beats.jsonl") if b.get("picture")]
    _out_ok(out)
    w, n = None, 0
    for b in beats:
        im = drawn(run_dir, b, paddle)
        if im is None:
            continue
        if w is None:
            out.parent.mkdir(parents=True, exist_ok=True)
            w = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (im.shape[1], im.shape[0]))
        w.write(im)
        n += 1
    if w is not None:
        w.release()
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--sheet", nargs="?", const="", help="contact sheet of beat pictures (default <run>/sheet.jpg)")
    ap.add_argument("--mp4", nargs="?", const="", help="movie of beat pictures (default <run>/beats.mp4)")
    ap.add_argument("--outline", action="store_true", help="draw the paddle outline too (loads the calibration)")
    a = ap.parse_args(argv)
    run = Path(a.run_dir)
    if not run.is_absolute() and not run.exists() and (OUT / run).exists():
        run = OUT / run
    print(report(run))
    paddle = None
    if a.outline:
        s = json.loads((run / "summary.json").read_text()) if (run / "summary.json").exists() else {}
        paddle = B.Paddle(B.CALIB / s["calibration"] if s.get("calibration") else None)
    if a.sheet is not None:
        p = Path(a.sheet) if a.sheet else run / "sheet.jpg"
        print(f"contact sheet: {contact_sheet(run, p, paddle=paddle)} pictures -> {p}")
    if a.mp4 is not None:
        p = Path(a.mp4) if a.mp4 else run / "beats.mp4"
        print(f"movie: {movie(run, p, paddle=paddle)} frames -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
