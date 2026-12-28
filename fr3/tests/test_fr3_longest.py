"""The run with no time limit (fr3/bounce/longest.py, real.py --endless) and its page (fr3/dash/longest.py). No arm."""

import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from fr3.bounce import arcs
from fr3.bounce import longest as L
from fr3.bounce import real
from fr3.dash import longest as page


def test_tally_counts_every_hit_though_the_policy_trims_its_list():
    bot = NS(phase="bob", tosses=1, _rel_t=0.0, est=NS(bounces=[]))
    t = L.Tally()
    for i in range(700):
        bot.est.bounces.append((0.5 + i * 0.35,))
        if len(bot.est.bounces) > 50:
            del bot.est.bounces[:10]  # as Estimator does
        t.update(bot, 0.5 + i * 0.35)
    assert t.hits == 700 and t.view(t.last)["streak_s"] == pytest.approx(699 * 0.35, abs=0.1)
    bot.est.bounces.append((t.last + 0.05,))  # the same contact felt twice
    t.update(bot, 999)
    assert t.hits == 700
    bot.tosses = 2  # it lay still and was tossed again: a new streak, the old one kept
    bot._rel_t = 1000.0
    bot.est.bounces.append((1000.5,))
    t.update(bot, 1000.5)
    v = t.view(1001.0)
    assert v["streak_hits"] == 1 and v["best_hits"] == 700 and v["streaks"] == 2
    bot.phase = "soft"
    t.update(bot, 1002)
    assert t.streaks == [[700, 244.6], [1, 0.0]] or t.streaks[0][0] == 700


def test_peek_writes_one_live_picture_a_second_and_keeps_none(tmp_path):
    now, wrote = [100.0], []
    p = L.Peek(tmp_path / "live.jpg", now=lambda: now[0])
    img = np.full((720, 1280, 3), 90, np.uint8)
    p.q.put_nowait = lambda x: wrote.append(now[0])
    for i in range(61):  # 3 s at 20 a second
        now[0] = 100 + i / 20
        p.put("c0-1", img)
        p.put("c1-1", img)
    del p.q.put_nowait
    p.shown = -9.0
    p.put("c0-1", img)
    p.close()
    assert 3 <= len(wrote) <= 4 and [f.name for f in tmp_path.iterdir()] == ["live.jpg"]


@pytest.mark.parametrize("logged", [True, False])
def test_arcs_show_the_kick_where_it_happened(tmp_path, logged):
    """A drawn rally on a still, level paddle; the fourth bounce leaves 0.2 m/s sideways that nobody expected."""
    geo = real.load_policy("fr3-bounce11")[3]
    c = geo.face_T(geo.home)[:3, 3]
    run, t, p, rows, F, up = tmp_path / "r", 1.0, c + [0, 0, 0.02], [], [], 1.7
    run.mkdir()
    for k in range(7):
        v = np.array([0.0, {3: 0.2, 4: -0.2}.get(k, 0.0), up])
        rows.append({"t": t, "p": p.tolist(), "v": [0.0, 0.0, up], "n": [0.0, 0.0]})
        path = arcs.fly(p, v, 0.8)
        n = next(i for i in range(5, len(path)) if path[i, 3] <= c[2] + 0.02)
        F += [{"t": t + q[0], "mode": "fly", "seen": [0, 0, 9], "ball_mm": (q[1:] * 1e3).tolist()} for q in path[1:n]]
        t, p = t + path[n, 0], path[n, 1:].copy()
    ticks = [{"t": 0.9 + i / 100, "phase": "bob" if 0.9 + i / 100 < t else "soft", "q_deg": np.degrees(geo.home).tolist(), "paddle_mm": (c * 1e3).tolist()} for i in range(400)]
    for name, what in (("frames", F), ("ticks", ticks), ("contacts", rows if logged else [])):
        (run / f"{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in what))
    d = arcs.arcs(run)
    assert d["rebuilt"] is not logged
    at = lambda k: min(d["hits"], key=lambda h: abs(h["t"] - rows[k]["t"]))
    assert at(3)["miss"] == pytest.approx(0.2 * (rows[4]["t"] - rows[3]["t"]) * 1e3, abs=15)
    calm = [h["miss"] for h in d["hits"] if h["miss"] is not None and h["t"] not in [at(k)["t"] for k in (3, 4, 5)]]  # 4 and 5: the sideways speed ends as abruptly
    assert calm and max(calm) < 15


def test_dater_follows_a_slow_drift_but_not_a_late_burst():
    cam = NS(last_pts=0.0)
    d, worst = real.Dater(cam), 0.0
    for i in range(80 * 1800):  # half an hour, the clocks 10 ms an hour apart
        cam.last_pts = i / 80
        wait = 0.0207 + 0.010 * i / 80 / 3600
        late = 0.08 if i % 4000 < 8 and i > 100 else 0.0
        worst = max(worst, abs(d(cam.last_pts + wait + late) - (cam.last_pts + wait - real.ARRIVAL)))
    assert worst < 0.0006


def test_busy_names_jobs_and_big_programs_only():
    ps = """ 27.3 /x/.venv/bin/python -m fr3.cams.stream --only elp-a
  6.2 .venv/bin/python -m fr3.dash
  1.8 .venv/bin/python -m hw.ball_watch
 98.0 /x/python -m fr3.bounce.train --id b12
 70.0 /System/Library/WindowServer -daemon
180.0 /Applications/Blender.app/Contents/MacOS/Blender
 73.0 /Applications/Claude.app/Contents/MacOS/Claude
  3.0 /bin/zsh"""
    got = page.busy(ps)
    assert len(got) == 2 and got[0].startswith("fr3.bounce.train") and got[1].startswith("Blender")


def test_start_needs_every_row_and_then_asks_for_no_limit(monkeypatch):
    asked = []
    w = NS(hw=NS(_uids=lambda: {"elp-a": 1, "elp-b": 2}), deploy=lambda *a, **k: asked.append((a, k)))
    x = page.Longest(w, lambda pid: {"id": pid}, ps=lambda: "98.0 python -m fr3.bounce.train", swap=lambda: "total = 24576.00M  used = 812.50M  free = 1.00M  (encrypted)")
    with pytest.raises(PermissionError, match="fr3.bounce.train"):
        x.start(True)
    x._ps, calm = lambda: "", x._swap
    x._swap = lambda: "total = 24576.00M  used = 22839.88M  free = 1736.12M  (encrypted)"  # as when it froze, 2026-12-21
    with pytest.raises(PermissionError, match="22.3 GB pushed out to the disk, limit 6: restart the Mac"):
        x.start(True)
    x._swap = lambda: "?"
    with pytest.raises(PermissionError, match="could not read"):
        x.start(True)
    x._swap = calm
    monkeypatch.setattr(page.training, "status", lambda: None)  # a training on this Mac is not this test's business
    page.shutil, keep = NS(disk_usage=lambda p: NS(free=9e9)), page.shutil
    try:
        x.start(True)
    finally:
        page.shutil = keep
    assert asked == [(({"id": page.POLICY}, "real", True), {"endless": True})]


def test_attempts_of_the_earlier_policy_stay_listed_newest_first(monkeypatch):
    from fr3.dash import realrun
    row = lambda date, **k: {"date": date, "target": "real", "endless": True, "best_s": 5.0, "best_hits": 9, "why": "ball lost", **k}
    logs = {page.POLICY: [row("2026-12-21 17:00:00"), row("2026-12-21 16:00:00", endless=False)], page.PAST[0]: [row("2026-12-20 11:52:19")]}
    monkeypatch.setattr(realrun, "runs", lambda pid, *a, **k: logs[pid])
    x = page.Longest(NS(policies_dir=None), lambda pid: {"id": pid, "name": {page.POLICY: "Bounce 11: beat"}.get(pid, "Bounce 12: slow")})
    assert [(a["policy"], a["date"][:10]) for a in x.attempts()] == [("Bounce 11", "2026-12-21"), ("Bounce 12", "2026-12-20")]


def test_replays_only_of_runs():
    assert page.replay("../../etc") is None and page.replay("20990101-101010-live") is None


def test_endless_reaches_the_runner(monkeypatch, tmp_path):
    from fr3.dash import realrun
    got = []

    class P:
        pid, returncode = 1, 0
        def poll(self): return 0
        def wait(self): return 0
    monkeypatch.setattr(realrun, "LOGS", tmp_path)
    monkeypatch.setattr(realrun, "STATUS", tmp_path / "s.json")
    monkeypatch.setattr(realrun.paths, "ROOT", tmp_path)
    monkeypatch.setattr(realrun.RealRun, "_stop_stream", staticmethod(lambda: []))
    monkeypatch.setattr(realrun.subprocess, "Popen", lambda cmd, **k: got.append(cmd) or P())
    r = realrun.RealRun(find=lambda: [])
    r.start({"id": "a", "deploy": {"real_entry": "fr3.bounce.real"}}, endless=True)
    r.start({"id": "a", "deploy": {"real_entry": "fr3.bounce.real"}})
    assert "--endless" in got[0] and "--endless" not in got[1]
