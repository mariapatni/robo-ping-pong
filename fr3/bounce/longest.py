"""For a bounce run with no time limit (fr3.bounce.real --endless): an unbroken count, and a live picture.

What a run of hours needs that a 5 minute one does not:
  Tally  counts hits by their own times. The frozen policy's counter reads a list that is trimmed from the front, and
         each trim makes it miss one hit (650 counted of 717, 2026-12-19).
  Peek   one small live picture a second; no camera recording at all.
"""

from __future__ import annotations

import queue
import threading
import time
from pathlib import Path

import cv2

APART_S, AFTER_S = 0.15, 0.12  # s: two contacts closer than this are one; and this soon after the toss is not a hit (the policy's own rules)


class Tally:
    """Hits in a row and for how long. A streak runs from its first hit to its last; a ball that comes to rest on the
    paddle and is tossed again starts a new one."""

    def __init__(self):
        self.seen, self.toss, self.start, self.last, self.hits = -1e9, None, None, None, 0
        self.streaks = []  # [hits, seconds] of the finished ones

    def update(self, bot, t) -> list:
        """Once a tick. Returns the new hits as the policy's filter has them: (time, place, velocity in, velocity it expects)."""
        if bot.phase != "bob":
            self._end()
            return []
        if getattr(bot, "tosses", 1) != self.toss:
            self._end()
            self.toss = getattr(bot, "tosses", 1)
        new, got = [], []
        for b in reversed(bot.est.bounces):
            if b[0] <= self.seen + 1e-6:
                break
            new.append(b)
        rel = getattr(bot, "_rel_t", -1e9)
        for b in reversed(new):
            tb = self.seen = b[0]
            if tb > rel + AFTER_S and (self.last is None or tb - self.last > APART_S):
                self.start = tb if self.start is None else self.start
                self.last, self.hits = tb, self.hits + 1
                got.append(b)
        return got

    def _end(self):
        if self.hits:
            self.streaks.append([self.hits, round(self.last - self.start, 1)])
        self.start, self.last, self.hits = None, None, 0

    def view(self, t) -> dict:
        now = [self.hits, round(t - self.start, 2)] if self.hits else [0, 0.0]
        best = max([*self.streaks, now], key=lambda s: s[1])
        return {"streak_hits": now[0], "streak_s": now[1], "best_hits": best[0], "best_s": best[1], "streaks": len(self.streaks) + bool(self.hits)}


class Peek:
    """Stands in for real.Pictures in the cameras' process: nothing is recorded (the user's choice, 2026-12-20; the replay is
    drawn from the log, arcs.py). One small picture of Camera A a second for the page while the arm swings."""

    def __init__(self, live: Path, swinging=lambda: True, every=1.0, now=time.monotonic):
        self.live, self.swinging, self.every, self.now = Path(live), swinging, every, now
        self.dropped, self.saved, self.shown = 0, 0, -9.0
        self.q = queue.Queue(1)
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def put(self, name, img):
        if not name.startswith("c0-") or self.now() - self.shown < self.every or not self.swinging():
            return
        self.shown = self.now()
        try:
            self.q.put_nowait(img)
        except queue.Full:
            pass

    def _run(self):
        while (img := self.q.get()) is not None:
            try:
                img = cv2.rotate(cv2.resize(img, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA), cv2.ROTATE_90_CLOCKWISE)
                part = self.live.with_suffix(".part.jpg")
                part.write_bytes(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes())
                part.replace(self.live)
            except OSError:
                pass  # a picture only

    def close(self):
        self.q.put(None)
        self.th.join(timeout=5)
