"""Keep a policy on its beat, and time how long it thinks.

A policy with `deploy.beat_ms` is asked once per beat and what it answers is used from the next beat on.
An answer that is not there in time is a missed beat: the last one is kept, and three in a row stop the run.
Thinking time is the wall clock spent inside act(), the network and the code around it. Taking the picture
and finding the ball in it are not in it yet: no camera is connected.
"""

from __future__ import annotations

import time
from collections import deque

import numpy as np

MISS_STOP = 3


class Beats:
    def __init__(self, beat: float):
        self.beat, self.goal = float(beat), None  # goal: what the arm is told now
        self.next, self.updates, self.missed, self.row, self.silent = 0.0, 0, 0, 0, False
        self.think, self.gaps, self._last = deque(maxlen=400), deque(maxlen=400), None

    def due(self, t: float) -> bool:
        return t >= self.next - 1e-9

    def tick(self, t: float, answer, ready: bool) -> bool:
        """At a beat: take the waiting answer, if it is there. True: ask for the next one now."""
        self.next += self.beat
        if self.next <= t:  # never two beats at once, whatever held us up
            self.next = t + self.beat
        if not ready and self.goal is None:
            return False  # it has not answered once yet: the watchdog minds that, not the beat
        if not ready:
            self.missed += 1
            self.row += 1
            return False
        self.row = 0
        if answer is not None:
            self.goal = answer
            now = time.monotonic()
            if self._last is not None:
                self.gaps.append(now - self._last)
            self._last, self.updates = now, self.updates + 1
        return True

    def stop_why(self) -> str:
        return f"{MISS_STOP} beats missed in a row" if self.row >= MISS_STOP else ""

    def state(self) -> dict:
        ms = lambda x: round(1e3 * float(x), 3)
        th, gp = np.array(self.think), np.array(self.gaps)
        return {"beat_ms": ms(self.beat), "updates": self.updates, "missed": self.missed,
                "think_ms": ms(np.median(th)) if len(th) else None, "think_worst_ms": ms(th.max()) if len(th) else None,
                "every_ms": ms(np.median(gp)) if len(gp) else None, "every_worst_ms": ms(gp.max()) if len(gp) else None}
