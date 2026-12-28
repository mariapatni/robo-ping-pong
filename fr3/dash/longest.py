"""The Longest bounce page: one bounce policy, the one the user picked (POLICY), on the real arm with no time limit, its timer, and past attempts.

The same runner, gates and Stop as Deploy (realrun, world.deploy), plus: nothing heavy else running on this Mac, memory to spare, both
cameras plugged in, room on the disk. The replay is
drawn from the run's log (fr3/bounce/arcs.py).
"""

from __future__ import annotations

import re
import shutil
import subprocess
import time

from . import paths, training

POLICY = "fr3-bounce12"  # a fair try now the ball finder is fixed (user, 2026-12-21 19:40); Bounce 11 earlier that evening
PAST = ("fr3-bounce11",)  # its attempts stay in the table
GOAL_S = 6 * 3600 + 26 * 60 + 31  # Guinness, controlling a table tennis ball with a bat: Daniele Shiroma, 2025-02-23
BEFORE = {"best_s": 252, "best_hits": 717, "date": "2026-12-19 13:18:05", "why": "the 5 minute timer", "policy": "Bounce 11"}  # the run before this page
DISK_GB, BUSY_PCT = 5.0, 150.0  # % of one core (of 8): an app's short spike must not refuse a start
SWAP_GB = 6.0  # memory pushed out to the disk: at 22.8 of 24 GB both cameras froze 0.2 s and ended 697 hits (2026-12-21 18:59)
RUNS = paths.ROOT / "out" / "fr3" / "bounce" / "real"
RUN_RE = re.compile(r"\d{8}-\d{6}-live")
JOB_RE = re.compile(r"^\S*python[0-9.]* (?:.* )?-m ((?:fr3|so101|lab|hw)\.[\w.]+)")
OURS = ("fr3.dash", "fr3.cams.stream")  # this page; and the picture stream, which makes way by itself
SYSTEM = ("WindowServer", "kernel_task")


def swapped(text: str) -> float | None:
    """`sysctl -n vm.swapusage` -> GB of memory now on the disk; None if it does not say."""
    g = re.search(r"used = ([\d.]+)([KMGT])", text)
    return None if g is None else float(g.group(1)) * {"K": 1 / 2 ** 20, "M": 1 / 1024, "G": 1.0, "T": 1024.0}[g.group(2)]


def busy(ps: str) -> list[str]:
    """`ps -Ao pcpu=,command=` -> what would take the Mac's time from the arm: our own jobs at work, and anything big."""
    out = []
    for line in ps.splitlines():
        pct, _, cmd = line.strip().partition(" ")
        try:
            pct = float(pct)
        except ValueError:
            continue
        g = JOB_RE.match(cmd.strip())
        if g:
            if g.group(1) not in OURS and pct > 10:
                out.append(f"{g.group(1)} ({pct:.0f}%)")
        elif pct > BUSY_PCT and not any(s in cmd for s in SYSTEM) and "/avcap" not in cmd:
            name = re.split(r" -|\.app/", cmd.strip())[0].rsplit("/", 1)[-1]
            out.append(f"{name[:40]} ({pct:.0f}%)")
    return out


class Longest:
    def __init__(self, world, card, ps=None, swap=None):
        self.w, self.card = world, card
        self._ps = ps or (lambda: subprocess.run(["ps", "-Ao", "pcpu=,command="], capture_output=True, text=True, timeout=5).stdout)
        self._swap = swap or (lambda: subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=5).stdout)
        self._rows, self._t = [], 0.0

    def rows(self, fresh=False) -> list[dict]:
        if fresh or time.time() - self._t > 4.0:
            jobs, t = busy(self._ps()), training.status()
            if t and t["state"] == "running":
                jobs.insert(0, f"training {t['name']}")
            cams, free = self.w.hw._uids(), shutil.disk_usage(paths.ROOT).free / 1e9
            gb = swapped(self._swap())
            full = gb is None or gb > SWAP_GB
            self._rows = [
                {"key": "memory", "text": "Memory to spare", "ok": not full,
                 "why": "could not read it" if gb is None else f"{gb:.1f} GB pushed out to the disk, limit {SWAP_GB:.0f}" + (": restart the Mac" if full else "")},
                {"key": "quiet", "text": "Nothing heavy running on this Mac", "ok": not jobs, "why": ", ".join(jobs)},
                {"key": "cameras", "text": "Both cameras plugged in", "ok": len(cams) == 2, "why": f"{len(cams)} of 2"},
                {"key": "disk", "text": "Room for the log", "ok": free > DISK_GB, "why": f"{free:.0f} GB free, about 0.2 GB an hour"}]
            self._t = time.time()
        return self._rows

    def checklist(self, person: bool, fresh=False) -> list[dict]:
        c = self.card(POLICY)
        return [*(r for r in self.w.checklist(c, "real", person) if r["needed"]), *({**r, "needed": True} for r in self.rows(fresh))]

    def start(self, person: bool):
        bad = [r for r in self.rows(fresh=True) if not r["ok"]]
        if bad:
            raise PermissionError("; ".join(f"{r['text']}: {r['why'] or 'no'}" for r in bad))
        self.w.deploy(self.card(POLICY), "real", person, endless=True)

    def attempts(self) -> list[dict]:
        from .realrun import runs
        out = []
        for pid in (POLICY, *PAST):
            for r in runs(pid, self.w.policies_dir, n=5000):
                if not r.get("endless") or r.get("target") != "real":
                    continue
                run = str(r.get("record", "")).rsplit("/", 1)[-1]
                out.append({"run": run, "policy": self.name(pid), **{k: r.get(k) for k in ("date", "best_s", "best_hits", "why", "seconds")},
                            "replay": bool(RUN_RE.fullmatch(run)) and (RUNS / run / "frames.jsonl").is_file()})
        return sorted(out, key=lambda a: str(a["date"]), reverse=True)

    def name(self, pid: str) -> str:
        return str((self.card(pid) or {}).get("name") or pid).split(":")[0]

    def view(self, person: bool) -> dict:
        real, tries = self.w.real, self.attempts()
        st = real.state() if real.running else None
        best = max([BEFORE, *tries], key=lambda a: a.get("best_s") or 0)
        return {"policy": self.name(POLICY), "goal_s": GOAL_S, "best": best, "running": st, "live": real.status() if st else None,
                "rows": [] if st else self.checklist(person), "attempts": tries[:20],
                "last": real.last if real.last and real.last.get("endless") else None}


_drawn: dict = {}


def replay(run: str) -> dict | None:
    """The last two minutes of a run, expected against real; None for anything that is not a run."""
    if not RUN_RE.fullmatch(run) or not (RUNS / run / "frames.jsonl").is_file():
        return None
    if run not in _drawn:
        from fr3.bounce.arcs import arcs
        _drawn[run] = arcs(RUNS / run)
    return _drawn[run]
