from pathlib import Path
"""The FR3 dashboard: cards, checker, calibration, the deploy gate, and the server's doors.

Uses a small stand-in arm, so it needs neither the real FR3 model nor a screen."""

import http.client
import json
import threading
import time

import numpy as np
import pytest

from fr3.dash import bench, calib, cards, check, paths, results, runtime, training, world
from fr3.dash.robot import Arm, Limiter
from fr3.dash.server import make_server
from fr3.dash.world import World

JOINTS = [("0 0 1", "0 0 0.14"), ("0 1 0", "0 0 0.05"), ("0 1 0", "0 0 0.28"), ("0 1 0", "0 0 0.24"), ("0 0 1", "0 0 0.1"), ("0 1 0", "0 0 0.1")]


def arm_xml():
    body = ""
    for i, (axis, pos) in enumerate(JOINTS, 1):
        body += (f'<body pos="{pos}"><joint name="j{i}" type="hinge" axis="{axis}" range="-170 170" damping="2" armature="0.1"/>'
                 '<geom type="sphere" size="0.02" mass="0.5" contype="0" conaffinity="0"/>')
    body += '<site name="tool0" pos="0 0 0.05"/><camera name="wrist" pos="0 0 0.1"/>' + "</body>" * 6
    acts = "".join(f'<position name="j{i}" joint="j{i}" kp="800" kv="40" forcerange="-300 300"/>' for i in range(1, 7))
    return f"""<mujoco><compiler angle="degree"/><option timestep="0.002" integrator="implicitfast" gravity="0 0 0"/><worldbody>
      <camera name="front" pos="1.5 0 0.6" xyaxes="0 1 0 -0.1 0 1" fovy="45"/><camera name="side" pos="0 -1.5 0.6" xyaxes="1 0 0 0 0 1"/>
      <body name="base">{body}</body></worldbody><actuator>{acts}</actuator>
      <keyframe><key name="home" qpos="0 0.4 0.9 0.1 0 0.3" ctrl="0 0.4 0.9 0.1 0 0.3"/></keyframe></mujoco>"""


DEPLOY = """
import numpy as np
class P:
    def act(self, obs):
        q = obs["home"].copy()
        q[0] += 0.2 * np.sin(obs["t"])
        return q
def make():
    return P()
"""


def good_card(pid="demo-1", **kw):
    c = {"id": pid, "name": "Demo", "task": "demo", "robot": "fr3", "date": "2026-11-24", "status": "deployable", "parent": None,
         "sample": True, "one_line": "Moves a little.", "eli5": "It moves a little. Then it stops.", "different": ["It is the first"],
         "glossary": {}, "inputs": [{"name": "Angles", "size": 6, "unit": "rad", "from": "encoders"}],
         "outputs": [{"name": "Targets", "size": 6, "unit": "rad", "to": "arm"}],
         "flow": {"nodes": [{"id": "a", "label": "Encoders", "kind": "sense"}, {"id": "b", "label": "Script", "kind": "think"}, {"id": "c", "label": "Arm", "kind": "act"}],
                  "edges": [{"from": "a", "to": "b", "label": "angles"}, {"from": "b", "to": "c", "label": "targets"}]},
         "network": [], "training": None, "results": [{"label": "Cap", "value": 60, "unit": "deg/s", "kind": "spec"}],
         "deploy": {"entry": "deploy:make", "weights": None, "rate_hz": 50, "needs_calibration": True, "max_joint_speed_deg_s": 60,
                    "targets": ["sim", "real"]}}
    c.update(kw)
    return c


def save(base, card, deploy=DEPLOY, curve=None):
    d = base / card["id"]
    d.mkdir(parents=True, exist_ok=True)
    (d / "card.json").write_text(json.dumps(card))
    if deploy:
        (d / "deploy.py").write_text(deploy)
    if curve:
        (d / "curves.csv").write_text(curve)
    return d


@pytest.fixture
def place(tmp_path, monkeypatch):
    """Every folder the dashboard touches, moved to a temporary one."""
    for k in ("POLICIES", "RESULTS", "CALIBRATION", "BENCH", "TRAINING"):
        (tmp_path / k.lower()).mkdir()
        monkeypatch.setattr(paths, k, tmp_path / k.lower())
    monkeypatch.setattr(paths, "COLOURS", tmp_path / "colours.json")
    scene = tmp_path / "sim" / "scene.xml"
    scene.parent.mkdir()
    scene.write_text(arm_xml())
    monkeypatch.setattr(paths, "SCENE", scene)
    cams = tmp_path / "cameras.json"
    cams.write_text(json.dumps([{"id": "front", "name": "Front", "kind": "sim", "camera": "front"},
                                {"id": "side", "name": "Side", "kind": "sim", "camera": "side"},
                                {"id": "leak", "name": "Leak", "kind": "file", "path": "../README.md"},
                                {"id": "leak2", "name": "Leak", "kind": "file", "path": "out/../fr3/dash/static/icon.svg"}]))
    monkeypatch.setattr(paths, "CAMERAS", cams)
    return tmp_path


@pytest.fixture
def w(place, monkeypatch):
    """A world stepped by hand: no thread, no pictures, no waiting."""
    x = World(seed=3)
    x._try_load()
    assert x.arm is not None, x.error
    monkeypatch.setattr(x, "call", lambda fn, timeout=0: fn())
    return x


def finish(x, limit=40000):
    for _ in range(limit):
        if x.cal["status"] != "running":
            return
        x._control()
    raise AssertionError("calibration never finished")


# -- loader and checker ---------------------------------------------------------


def test_loader_and_colours_stay_put(place):
    save(place / "policies", good_card("b-2", date="2026-11-02", sample=False), curve="step,loss,score\n0,1.5,\n10,1.0,3\n20,0.5")
    first = {c["id"]: c["colour"] for c in cards.policies()}
    save(place / "policies", good_card("a-1", date="2026-01-01", sample=False), curve="step,loss\n0,1\n1,2\n")
    now = {c["id"]: c for c in cards.policies()}
    assert now["b-2"]["colour"] == first["b-2"]  # an older newcomer does not repaint it
    assert now["a-1"]["colour"] != first["b-2"]
    assert now["b-2"]["curves"]["score"][1] == 3.0
    save(place / "policies", good_card("c-3"))
    assert next(c for c in cards.policies() if c["id"] == "c-3")["colour"] is None  # nothing to plot


def test_curves_reject_rubbish_but_allow_a_half_written_last_line(tmp_path):
    (tmp_path / "curves.csv").write_text("step,loss\n1,2\n2,")
    assert cards.curves(tmp_path)["step"] == [1.0]
    for text in ("a,b\n1,2\n", "step,loss\nx,1\n2,2\n", "step,loss\n2,1\n1,1\n", "step,loss\n1,nan\n2,1\n"):
        (tmp_path / "curves.csv").write_text(text)
        with pytest.raises(ValueError):
            cards.curves(tmp_path)


def test_checker_passes_a_good_card(place):
    d = save(place / "policies", good_card())
    assert check.check_card(d, {"demo-1"}) == []
    assert all(r["ok"] for r in check.run())


@pytest.mark.parametrize("change, word", [
    ({"one_line": "x" * 91}, "one_line"), ({"eli5": "One. Two. Three. Four."}, "sentences"), ({"eli5": "word " * 61}, "words"),
    ({"different": []}, "different"), ({"different": ["w " * 13]}, "12"), ({"results": []}, "results"),
    ({"results": [{"label": "a", "value": 1, "unit": "s", "kind": "hope"}]}, "kind"), ({"status": "great"}, "status"),
    ({"parent": "nobody"}, "parent"), ({"id": "other"}, "id"), ({"deploy": None}, "deploy"), ({"sample": False}, "training"),
    ({"network": [{"label": "In", "size": 5}, {"label": "Out", "size": 6}]}, "add up"),
])
def test_checker_catches(place, change, word):
    d = save(place / "policies", good_card())
    (d / "card.json").write_text(json.dumps({**good_card(), **change}))
    assert any(word in b for b in check.check_card(d, {"demo-1"})), check.check_card(d, {"demo-1"})


def test_checker_flow_rules(place):
    c = good_card()
    c["flow"]["edges"][0]["label"] = ""
    c["flow"]["nodes"][1]["label"] = "far too many words here"
    c["flow"]["nodes"][2]["kind"] = "purple"
    bad = " ".join(check.check_card(save(place / "policies", c), {"demo-1"}))
    assert "no label" in bad and "1 to 3 words" in bad and "kind" in bad


def test_checker_runs_the_policy(place):
    save(place / "policies", good_card(), deploy="def make():\n    raise RuntimeError('boom')\n")
    r = check.run()[0]
    assert not r["ok"] and "boom" in r["problems"][0]
    save(place / "policies", good_card(), deploy=DEPLOY.replace("return q", "return q * float('nan')"))
    assert not check.run()[0]["ok"]


def test_the_shipped_cards_follow_the_rules():
    rows = check.run(sim=False)
    assert rows and all(r["ok"] for r in rows), [r for r in rows if not r["ok"]]


# -- results ---------------------------------------------------------------------


def result(rid="r-1", **kw):
    e = {"id": rid, "area": "hardware", "robot": "fr3", "date": "2026-11-24", "title": "This is better than that", "status": "current",
         "why": "Because we tried both.", "kind": "real", "carries_over": "yes",
         "options": [{"label": "This", "verdict": "best"}, {"label": "That", "verdict": "no", "note": "fell off"}],
         "picture": None, "evidence": [], "replaces": None}
    e.update(kw)
    return e


def put(base, *entries):
    for e in entries:
        d = base / "results" / e["area"]
        d.mkdir(exist_ok=True)
        (d / f"{e['id']}.json").write_text(json.dumps(e))


def test_a_good_result_passes_and_is_shown(place):
    put(place, result(), result("r-0", date="2026-01-01", area="network"), result("q-1", status="open", options=[{"label": "A", "verdict": "ok"}]))
    assert all(r["ok"] for r in results.check_all()), results.check_all()
    v = results.view()
    assert [r["id"] for r in v["results"]][-1] == "r-0"
    assert v["counts"]["hardware"] == {"current": 1, "open": 1, "replaced": 0, "dead-end": 0}


@pytest.mark.parametrize("change, word", [
    ({"title": "w " * 13}, "title"), ({"why": "w " * 41}, "why"), ({"options": []}, "picture or options"), ({"status": "maybe"}, "status"),
    ({"kind": "hope"}, "kind"), ({"robot": "r2d2"}, "robot"), ({"carries_over": "perhaps"}, "carries_over"), ({"date": "soon"}, "date"),
    ({"options": [{"label": "A", "verdict": "ok"}]}, "exactly one"), ({"options": [{"label": "A", "verdict": "best"}] * 2}, "exactly one"),
    ({"options": [{"label": "A", "verdict": "best"}] * 6}, "0 to 5"), ({"status": "open"}, "open question"), ({"picture": "out/nothing.png"}, "picture"),
    ({"picture": "README.md"}, "picture"), ({"picture": "out/../README.md"}, "picture"), ({"replaces": "ghost"}, "replaces"), ({"status": "replaced"}, "nothing replaces"),
    ({"id": "other"}, "id")])
def test_result_rules(place, change, word, monkeypatch):
    monkeypatch.setattr(results, "has_pictures", lambda entries: True)
    put(place, result())
    (place / "results" / "hardware" / "r-1.json").write_text(json.dumps({**result(), **change}))
    bad = " ".join(results.check_all()[0]["problems"])
    assert word in bad, bad


def test_a_fresh_copy_has_none_of_our_pictures(place):
    """Our out/ and photos are not on GitHub: there they may be missing, any other picture may not."""
    put(place, result(picture="out/nothing.png"), result("r-2", picture="fr3/results/nothing.png"),
        result("r-3", picture="fr3/docs/photos/nothing.jpg"))
    assert {r["id"]: r["ok"] for r in results.check_all()} == {"r-1": True, "r-2": False, "r-3": True}


def test_replacing_keeps_both(place):
    put(place, result("old", status="replaced"), result("new", replaces="old"))
    assert all(r["ok"] for r in results.check_all())
    old = next(r for r in results.view()["results"] if r["id"] == "old")
    assert old["replaced_by"] == result()["title"]
    put(place, result("old"), result("new", replaces="old"))
    assert not all(r["ok"] for r in results.check_all())


def test_bench_becomes_evidence(place):
    d = place / "bench" / "goto"
    d.mkdir()
    (d / "summary.json").write_text(json.dumps({"answer": "Their long sentence.", "assumptions": {"servo loop": "20 Hz, x", "command latency": "8 ms (guess)", "peak torque N m": "[1]"}}))
    (d / "goto.png").write_bytes(b"x")
    b = bench.load("goto")
    assert b["figure"] == "/files/bench/goto/goto.png" and b["answer"] == "Their long sentence." and "20 Hz" in b["assumes"]
    assert [x["id"] for x in results.view()["more_evidence"]] == ["goto"]
    put(place, result(area="sim", evidence=["out/fr3/bench/goto", "so101/lab/content/research.json#x", "so101/hw/vision.py"]))
    v = results.view()
    assert v["more_evidence"] == [] and v["results"][0]["evidence"][0]["bench"]["id"] == "goto"
    assert v["results"][0]["evidence"][1]["href"] == "http://localhost:8801/#research" and "href" not in v["results"][0]["evidence"][2]


def test_every_lab_research_entry_was_kept():
    known = json.loads((paths.ROOT / "so101" / "lab" / "content" / "research.json").read_text())
    cited = {x for e in results.load() for x in e.get("evidence", [])}
    assert [k["id"] for k in known if f"so101/lab/content/research.json#{k['id']}" not in cited] == []


def test_the_seed_never_overwrites():
    from fr3.dash import seed_results
    src = __import__("inspect").getsource(seed_results.main)
    assert "if not p.exists()" in src


# -- training --------------------------------------------------------------------


def training_card(place, pid="job-1"):
    return save(place / "policies", good_card(pid, status="training", sample=True, deploy=None), deploy=None)


def test_one_training_at_a_time(place):
    d = training_card(place)
    training_card(place, "job-2")
    assert training.status() is None
    with training.Training("job-1", total=100) as t:
        t.point(50, 0.5)
        t.point(60, 0.4, 3)
        t.frame(np.zeros((8, 8, 3), np.uint8), force=True)
        t._save()
        s = training.status()
        assert s["id"] == "job-1" and s["state"] == "running" and s["done"] == 0.6 and s["eta_s"] >= 0 and s["frame"] and s["sample"]
        assert "token" not in s
        with pytest.raises(training.Busy):
            training.Training("job-2", total=10).__enter__()
    assert training.status() is None and training.frame_path() is None
    assert cards.curves(d)["step"] == [50, 60] and cards.curves(d)["score"] == [None, 3]
    assert json.loads((d / "card.json").read_text())["status"] == "trained"


def test_a_dead_job_can_be_replaced_and_notices(place):
    training_card(place)
    training_card(place, "job-2")
    a = training.Training("job-1", total=10).__enter__()
    a._stop.set()
    cur = json.loads((paths.TRAINING / "current.json").read_text())
    (paths.TRAINING / "current.json").write_text(json.dumps({**cur, "heartbeat": time.time() - 61}))
    assert training.status()["state"] == "stalled"
    with training.Training("job-2", total=10):
        a._save()
        with pytest.raises(training.Lost):
            a.point(1, 1)
        a.__exit__(None, None, None)
        assert training.status()["id"] == "job-2"  # the old one leaving does not free the new one's place


def test_training_needs_a_published_card(place):
    with pytest.raises(ValueError, match="publish"):
        training.Training("nobody", total=1)
    with pytest.raises(ValueError):
        training.Training("../x", total=1)
    save(place / "policies", good_card("done-1"))
    with pytest.raises(ValueError, match="publish"):
        training.Training("done-1", total=1)


def test_a_crash_lets_go(place):
    training_card(place)
    with pytest.raises(RuntimeError):
        with training.Training("job-1", total=1):
            raise RuntimeError("boom")
    assert training.status() is None and json.loads((place / "policies" / "job-1" / "card.json").read_text())["status"] == "retired"


@pytest.mark.parametrize("text", ["", "[]", "{", '{"id": "../x"}', '{"id": "a", "step": "x"}', '{"id": "a", "step": 1, "total": 0, "started": 0, "heartbeat": 9e11, "frame": "../../x.jpg"}'])
def test_a_broken_training_file_is_harmless(place, text):
    (paths.TRAINING / "current.json").write_text(text)
    training.status()
    assert training.frame_path() is None


# -- calibration -------------------------------------------------------------------


def test_solver_recovers_the_truth():
    rng = np.random.default_rng(0)
    K, size = calib.lens(1280, 800, 42.0), 0.08
    R = calib.R
    T_fm = calib.se3([0.01, -0.02, 0.09], [0.3, -0.2, 1.1])
    cam = calib.se3([1.2, -0.5, 0.6], [0, 0, 0])
    z = np.array([0.35, 0, 0.35]) - cam[:3, 3]
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    cam[:3, :3] = np.stack([x, np.cross(z, x), z], 1)
    views = []
    while len(views) < 18:  # marker facing the camera, tilted up to 45 degrees
        m = np.eye(4)
        m[:3, :3] = cam[:3, :3] @ np.diag([1, -1, -1]) @ R.from_rotvec(rng.uniform(-0.6, 0.6, 3)).as_matrix()
        m[:3, 3] = [0.35, 0, 0.35] + rng.uniform(-0.15, 0.15, 3)
        T = m @ calib.inv(T_fm)
        if calib.visible(K, size, cam, T_fm, T, 1280, 800):
            views.append(T)
    px = calib.simulate_views(K, size, cam, T_fm, views, 0.35, rng)
    sol = calib.solve(K, size, views[:13], px[:13])
    sc = calib.score(K, size, sol, views[13:], px[13:], {"T_bc": cam, "T_fm": T_fm})
    assert sc["pass"] and sc["px"] < 1.0 and sc["mm"] < 3.0 and sc["camera_mm"] < 5.0 and sc["marker_mm"] < 3.0
    # A marker whose size was typed in wrong must not pass.
    bad = calib.solve(K, size * 1.2, views[:13], px[:13])
    assert not calib.score(K, size * 1.2, bad, views[13:], px[13:], {"T_bc": cam, "T_fm": T_fm})["pass"]


def test_calibrating_in_the_sim_and_losing_it(w, place):
    assert w.cal["status"] == "uncalibrated"
    truth = w.truth["T_bc"].copy()
    w.calibrate()
    finish(w)
    assert w.cal["status"] == "passed", w.cal
    r = w.cal["result"]
    while w.job is not None:
        w._control()
    assert np.abs(w.arm.q() - w.arm.home).max() < 0.02  # and it comes home by itself
    assert r["px"] < calib.PASS_PX and r["mm"] < calib.PASS_MM and r["views_held_out"] >= 3
    assert np.linalg.norm(np.array(r["camera_in_base"]["position_m"]) - truth[:3, 3]) < 0.005
    f = place / "calibration" / f"{w.session}.json"
    rec = json.loads(f.read_text())
    assert rec["settings"]["family"] == "STag" and rec["lens"]["f_px"] > 0 and rec["result"]["pass"] and rec["void"] is None
    w.move_camera()
    assert w.cal["status"] == "void" and json.loads(f.read_text())["void"]
    w.calibrate()
    finish(w)
    assert w.cal["status"] == "passed"
    w.set_settings({**w.settings, "size_mm": 90})
    assert w.cal["status"] == "void"
    w.new_session()
    assert w.cal["status"] == "uncalibrated"
    with pytest.raises(PermissionError):
        w.calibrate("real")


@pytest.mark.parametrize("bad", [{"family": "QR"}, {"id": -1}, {"id": "x"}, {"size_mm": 0}, {"size_mm": float("nan")}, {"mount": "hat"}, {"camera": "elsewhere"},
                                 {"settle_s": -0.1}, {"settle_s": 11}, {"settle_s": "x"}, {"settle_s": float("nan")}])
def test_settings_are_checked(bad):
    with pytest.raises(ValueError):
        world.clean_settings({**world.DEFAULT_SETTINGS, **bad}, ["front"])


def test_settle_time(w):
    assert world.SETTLE_S == world.DEFAULT_SETTINGS["settle_s"] == 0.5
    old = {k: v for k, v in world.DEFAULT_SETTINGS.items() if k != "settle_s"}
    assert world.clean_settings(old, ["front"])["settle_s"] == 0.5  # a session saved before it existed

    def rests():
        """How long the target stood still before each picture, seconds."""
        w.calibrate()
        out, still, last, views = [], 0, None, 0
        while w.job is not None:
            w._control()
            if w.cal["views"] > views:
                views = w.cal["views"]
                out.append(still * world.CTL_DT)
            still = still + 1 if last is not None and np.allclose(w.lim.q, last, rtol=0, atol=1e-9) else 0
            last = w.lim.q.copy()
        assert w.cal["status"] == "passed", w.cal
        return np.array(out)

    assert (rests() >= 0.5 - 1.5 * world.CTL_DT).all()
    truth = w.truth["T_bc"].copy()
    w.set_settings({**w.settings, "settle_s": 0})
    assert w.cal["status"] == "passed" and np.array_equal(w.truth["T_bc"], truth)  # nothing was voided or moved
    assert (rests() < 0.2).all()
    w.set_settings({**w.settings, "settle_s": 1.2})
    assert (rests() >= 1.2 - 1.5 * world.CTL_DT).all()


def test_calibration_moves_are_slow_and_smooth(w):
    w.calibrate()
    cmd = []
    while w.job is not None:
        w._control()
        cmd.append(w.lim.q.copy())
    v = np.degrees(np.diff(cmd, axis=0)) / world.CTL_DT
    assert w.cal["status"] == "passed"
    assert np.abs(v).max() < world.CAL_DEG_S * 1.02
    assert np.abs(np.diff(v, axis=0)).max() / world.CTL_DT < world.CAL_DEG_S2 * 1.05


def test_hidden_poses_are_skipped(w, monkeypatch):
    real, n = w._hidden, [0]

    def hidden(a, d, T, size):
        if a is w.arm:  # at a stop, not while planning: every fourth has something in the way
            n[0] += 1
            return n[0] % 4 == 0
        return real(a, d, T, size)
    monkeypatch.setattr(w, "_hidden", hidden)
    w.calibrate()
    finish(w)
    c = w.cal
    assert c["status"] == "passed" and c["skipped"] >= 2 and c["views"] + c["skipped"] == c["total"]
    assert c["result"]["views_skipped"] == c["skipped"] and c["progress"] == 1.0
    while w.job is not None:
        w._control()
    monkeypatch.setattr(w, "_hidden", lambda a, d, T, size: a is w.arm)
    w.calibrate()
    finish(w)
    assert w.cal["status"] == "failed" and "hidden" in w.cal["why"]


# -- deploying ---------------------------------------------------------------------


class _Away:
    """A robot that is not there: tests never read the real arm over the network."""
    ok, why = False, "Not connected"

    def text(self):
        return self.why


def test_gate_refuses_uncalibrated_and_real(w, place):
    w._robot = _Away()
    card = good_card()
    save(place / "policies", card)
    with pytest.raises(PermissionError, match="Calibrated"):
        w.deploy(card, "sim")
    with pytest.raises(PermissionError):
        w.deploy(card, "real", person=True)
    with pytest.raises(PermissionError):
        w.deploy({**card, "status": "retired"}, "sim")
    with pytest.raises(PermissionError):
        w.deploy(None, "sim")
    w.calibrate()
    finish(w)
    with pytest.raises(PermissionError, match="Robot connected"):
        w.deploy(card, "real", person=True)  # even calibrated, even with someone there
    w.deploy(card, "sim")
    start = w.arm.q()
    for _ in range(150):
        w._control()
        time.sleep(0.002)
    assert w.policy and np.abs(w.arm.q() - start).max() > 0.05  # it really moves the streamed arm
    w.move_camera()
    assert w.policy is None and "camera moved" in w.last_run["why"]
    with pytest.raises(PermissionError, match="moved"):
        w.deploy(card, "sim")


def test_stop_holds_and_a_broken_policy_is_stopped(w, place):
    card = good_card()
    card["deploy"]["needs_calibration"] = False
    save(place / "policies", card)
    w.deploy(card, "sim")
    for _ in range(100):
        w._control()
        time.sleep(0.002)
    w.stop_policy()
    held = w.lim.q.copy()
    for _ in range(50):
        w._control()
    assert w.policy is None and np.allclose(w.lim.q, held)
    with pytest.raises(PermissionError, match="sim check"):
        save(place / "policies", {**card, "id": "bad-1"}, deploy=DEPLOY.replace("return q", "return q[:3]"))
        w.deploy({**card, "id": "bad-1"}, "sim")


def test_a_policy_that_hangs_is_stopped(w, place):
    card = good_card("hang-1")
    card["deploy"]["needs_calibration"] = False
    hang = DEPLOY.replace("q = obs", "if obs['t'] > 4.5:\n            import time; time.sleep(3)\n        q = obs")
    save(place / "policies", card, deploy=hang)
    w.deploy(card, "sim")
    w.policy["t"] = w.policy["next"] = 4.6
    end = time.time() + 3
    while w.policy and time.time() < end:
        w._control()
        time.sleep(0.01)
    assert w.policy is None and "too long" in w.last_run["why"]


def test_an_edited_policy_must_be_checked_again(place):
    card = good_card()
    d = save(place / "policies", card)
    a = runtime.fingerprint(card, paths.SCENE)
    (d / "deploy.py").write_text(DEPLOY + "\n# changed\n")
    assert runtime.fingerprint(card, paths.SCENE) != a


def test_limiter_caps_speed_and_range():
    arm = Arm(arm_xml(), from_string=True)
    lim = Limiter(arm, 60, np.zeros(6))
    q = lim.step(np.full(6, 10.0), 0.01)
    assert np.allclose(q, np.radians(0.6))
    for _ in range(2000):
        q = lim.step(np.full(6, 10.0), 0.01)
    assert (q < arm.hi).all()
    assert lim.step([1, 2], 0.01) is lim.q and lim.fault


@pytest.mark.parametrize("entry", ["os:system", "../x:make", "deploy", "deploy:make:x", "a.b:make", None])
def test_entry_cannot_leave_the_folder(place, entry):
    card = good_card()
    card["deploy"]["entry"] = entry
    save(place / "policies", card)
    with pytest.raises(ValueError):
        runtime.load(card)


# -- the server ----------------------------------------------------------------------


@pytest.fixture
def server(place):
    x = World(seed=1)
    x._try_load()
    srv = make_server(0, x)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1], x
    srv.shutdown()
    srv.server_close()


def ask(port, method, path, body=None, host=None, **headers):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    headers.setdefault("Host", host or f"localhost:{port}")
    c.request(method, path, body=body, headers=headers)
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def test_pages_and_apis_answer(server, place):
    port, _ = server
    save(place / "policies", good_card())
    for p in ("/", "/theme.css", "/static/app.js", "/static/app.css", "/api/state", "/api/cameras", "/api/policies", "/api/results",
              "/api/rules", "/api/check", "/api/checklist?id=demo-1&target=real"):
        assert ask(port, "GET", p)[0] == 200, p
    assert json.loads(ask(port, "GET", "/api/checklist?id=demo-1&target=real&person=1")[1])["allowed"] is False


@pytest.mark.parametrize("path", [
    "/static/../server.py", "/static/..%2fserver.py", "/static/%2e%2e/world.py", "/files/policies/../../fr3/RULES.md", "/files/policies/..%2f..%2fcolours.json",
    "/files/policies/demo-1/deploy.py", "/files/policies/demo-1/card.json", "/files//etc/passwd", "/files/etc/passwd", "/files/policies//etc/passwd",
    "/files/bench/..", "/static/", "/static/%00", "/stream/../main.jpg", "/stream/leak/main.jpg", "/stream/leak2/main.jpg", "/api/checklist?id=../x",
    "/picture/..", "/picture/../../README.md", "/picture/nobody", "/stream/training/main.jpg", "/api/curve?id=../x", "/files/experiments/x.png"])
def test_nothing_outside_is_served(server, place, path):
    save(place / "policies", good_card())
    assert ask(server[0], "GET", path)[0] in (400, 404), path


def test_a_symlink_out_is_not_followed(server, place):
    d = save(place / "policies", good_card())
    secret = place / "secret.png"
    secret.write_bytes(b"secret")
    (d / "clip.png").symlink_to(secret)
    assert ask(server[0], "GET", "/files/policies/demo-1/clip.png")[0] == 404


def test_pictures_only_by_result(server, place, monkeypatch):
    port, _ = server
    monkeypatch.setattr(paths, "ROOT", place)
    (place / "out").mkdir()
    (place / "out" / "a.png").write_bytes(b"png")
    (place / "secret.png").write_bytes(b"no")
    (place / "out" / "link.png").symlink_to(place / "secret.png")
    put(place, result("ok-1", picture="out/a.png"), result("bad-1", picture="secret.png"), result("bad-2", picture="out/../secret.png"), result("bad-3", picture="out/link.png"),
        result("bad-4", picture="/etc/passwd"))
    assert ask(port, "GET", "/picture/ok-1") == (200, b"png")
    for i in range(1, 5):
        assert ask(port, "GET", f"/picture/bad-{i}")[0] == 404


def test_posts_only_from_our_own_page(server):
    port, _ = server
    js = {"Content-Type": "application/json"}
    post = lambda body="{}", host=None, **h: ask(port, "POST", "/api/session", body, host, **h)[0]
    assert post(**js, Origin="http://evil.example") == 403
    assert post(**js, Origin="null") == 403
    assert post(**js, Origin=f"http://localhost:{port + 1}") == 403
    assert post(**js, **{"Sec-Fetch-Site": "cross-site"}) == 403
    assert post(**js, host="evil.example") == 403
    assert post(**js, host=f"evil.example:{port}") == 403
    assert ask(port, "GET", "/api/state", host="evil.example")[0] == 403  # DNS rebinding
    assert post(**{"Content-Type": "text/plain"}) == 415
    assert post(body="[1]", **js) == 400
    assert post(body="x" * 70000, **js) == 413


def test_the_server_enforces_the_gate(server, place):
    port, x = server
    x.start()
    save(place / "policies", good_card())
    js = {"Content-Type": "application/json", "Origin": f"http://localhost:{port}"}
    for body in ({"id": "demo-1", "target": "sim"}, {"id": "demo-1", "target": "real", "person": True}, {"id": "../x"}, {"id": "nope"}, {}):
        code, data = ask(port, "POST", "/api/deploy", json.dumps(body), **js)
        assert code == 409, (body, code, data)
    assert ask(port, "POST", "/api/calibrate", json.dumps({"target": "real"}), **js)[0] == 409
    assert x.policy is None
    x.close()


def test_planned_poses_can_all_be_reached(w):
    size = w.settings["size_mm"] / 1000
    K = calib.lens(*world.SENSOR, float(w.arm.m.cam_fovy[w._cal_camera()]))
    for _ in range(3):
        plan = w._plan(K, size)
        while True:
            try:
                next(plan)
            except StopIteration as e:
                poses = e.value
                break
        assert sum(view for _, view in poses) >= 8
        for q, _ in poses:
            assert (q >= w.lim.lo).all() and (q <= w.lim.hi).all()


def test_real_deploy_starts_the_runner_only_when_every_gate_is_open(w, place, monkeypatch):
    from fr3.dash import realrun
    card = {**good_card(), "deploy": {**good_card()["deploy"], "targets": ["sim", "real"], "real_entry": "fr3.balance.real"}}
    save(place / "policies", card)
    started = []
    monkeypatch.setattr(w.real, "start", lambda c: started.append(c["id"]))
    monkeypatch.setattr(realrun, "real_calibration", lambda: Path("fr3/calibration/20261205-041630.json"))
    monkeypatch.setattr(w, "check_policy", lambda c: {"state": "pass", "why": ""})
    w._robot = _Away()
    with pytest.raises(PermissionError, match="Robot connected"):
        w.deploy(card, "real", person=True)
    w._robot.ok, w._robot.why = True, ""
    with pytest.raises(PermissionError, match="e-stop"):
        w.deploy(card, "real", person=False)
    w.deploy(card, "real", person=True)
    assert started == [card["id"]]


def test_two_real_deploys_at_once_start_one_runner(monkeypatch, tmp_path):
    """2026-12-06: two clicks a second apart both started a runner and the page lost the live one."""
    import threading
    from fr3.dash import realrun
    launched, gate = [], threading.Event()

    class Proc:
        pid = 4242

        def poll(self):
            return None

    def slow_start(self, card, entry, seconds):
        gate.wait(1.0)  # the camera hand-over takes 2 s: the second click lands meanwhile
        launched.append(card["id"])
        self.proc, self.card, self.t0 = Proc(), card, 0.0
    monkeypatch.setattr(realrun.RealRun, "_start", slow_start)
    r = realrun.RealRun(find=lambda: [])
    card = {"id": "x", "deploy": {"real_entry": "fr3.balance.real"}}
    errs = []

    def click():
        try:
            r.start(card)
        except PermissionError as e:
            errs.append(str(e))
    a = threading.Thread(target=click)
    a.start()
    time.sleep(0.1)
    click()
    gate.set()
    a.join()
    assert launched == ["x"] and errs == ["a real run is starting already"]
    with pytest.raises(PermissionError, match="going already"):
        r.start(card)


def test_a_runner_the_page_did_not_start_blocks_shows_and_stops(monkeypatch):
    from fr3.dash import realrun
    killed = []
    monkeypatch.setattr(realrun.os, "kill", lambda pid, sig: killed.append((pid, sig)))
    monkeypatch.setattr(realrun.RealRun, "_start", lambda *a: pytest.fail("must not start a second runner"))
    r = realrun.RealRun(find=lambda: [86055])
    assert r.running and not r.mine
    with pytest.raises(PermissionError, match="pid 86055"):
        r.start({"id": "x", "deploy": {"real_entry": "fr3.balance.real"}})
    st = r.state()
    assert st["target"] == "real" and "86055" in st["name"] and st["id"] is None
    r.stop()
    assert killed == [(86055, realrun.signal.SIGINT)]
    assert not realrun.RealRun(find=lambda: []).running


def test_find_runners_sees_a_runner_shaped_process(monkeypatch):
    """The real pgrep, not a stand-in: the pattern starts with -m, which pgrep took for an option."""
    import subprocess
    import sys
    from fr3.dash import realrun
    monkeypatch.undo()  # conftest blanks realrun.find_runners: this test wants the real one
    find = realrun.find_runners
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)", "-m", "fr3.standin", "--go"])
    try:
        time.sleep(0.3)
        assert p.pid in find()
        q = subprocess.Popen(["/bin/sh", "-c", "sleep 10 # python -m fr3.balance.real --go"])  # only mentions one
        time.sleep(0.3)
        assert q.pid not in find()
        q.kill()
        q.wait()
    finally:
        p.kill()
        p.wait()


def test_bounce_check_uses_the_limiter_the_real_client_gives_the_policy():
    from fr3.dash import cards
    c = {**cards.load_policy("fr3-bounce11"), "id": "fr3-bounce11"}
    ok, why, extra = runtime.bounce_check(c)
    assert ok and extra["fastest_deg_s"] <= 120, why
    fast = {**c, "deploy": {**c["deploy"], "vel_deg_s": 150}}  # a card asking for more than its cap is refused
    ok, why, _ = runtime.bounce_check(fast)
    assert not ok and "over its 120" in why


def test_a_bounce_policy_runs_in_its_own_sim_from_the_menu():
    from fr3.dash import realrun

    class P:
        returncode = None
        def poll(self): return self.returncode
        def terminate(self): self.returncode = -15
        def wait(self, timeout=None): return self.returncode
        kill = terminate
    got = []
    s = realrun.SimBounce(spawn=lambda pid: got.append(pid) or P())
    assert s.state() is None
    s.start({"id": "fr3-bounce11", "name": "B11"})
    assert got == ["fr3-bounce11"] and s.state()["target"] == "sim"
    s.stop("Stopped by you")
    assert s.state() is None and s.last["why"] == "Stopped by you"
    s.start({"id": "fr3-bounce11", "name": "B11"})
    s.proc.returncode = 1  # it died: the page says so instead of showing it running
    assert not s.running and "code 1" in s.last["why"]
