"""Drive the dashboard's own calibration in sim, many sessions, and check every stop and every move.

    python -m fr3.bench.calib_visit [--sessions 40] [--pictures 12]

Runs fr3.dash.world's real calibration code (planner, limiter, servo, physics). Nothing in it is
replaced; this only watches. What it adds is what the calibration itself does not look at:

  stops     did the arm arrive, did it stand still, is the marker really readable in a rendered picture
            (so a link in the way counts), not just inside the frame
  moves     speed, acceleration, torque, tracking, contacts, and distances between the visual meshes,
            which are fatter than the collision shapes in places
  start     can it begin from the folded pose in the photo, as well as from home
  roam      straight moves between random reachable poses, nothing to do with the camera
"""

from __future__ import annotations

import argparse
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context

import mujoco
import numpy as np
from scipy.spatial import cKDTree

from fr3.dash import calib, world
from fr3.dash.robot import Arm, Limiter
from fr3.dash.world import CTL_DT, SENSOR, World
from fr3.sim import spec as S

from .common import OUT, write

DEG = np.rad2deg
REST_DEG_S = 0.5  # standing still
ARRIVED_DEG = 0.1


# -- how close do the real shapes get ------------------------------------------------------------

class Shells:
    """Dense surface points of every visual mesh and of the tool, to measure true gaps."""

    def __init__(self, m: mujoco.MjModel, step=0.006):
        self.m, rng = m, np.random.default_rng(0)
        self.pts: dict[str, np.ndarray] = {}
        for g in range(m.ngeom):
            b = m.body(m.geom_bodyid[g]).name
            if b not in (*S.LINKS, "base_link", "paddle"):
                continue
            if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            k = m.geom_dataid[g]
            V = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
            F = m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]]
            tri = V[F]
            area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
            n = int(area.sum() / step ** 2) * 2
            t = tri[rng.choice(len(tri), n, p=area / area.sum())]
            u, v = rng.random((2, n, 1))
            flip = u + v > 1
            u, v = np.where(flip, 1 - u, u), np.where(flip, 1 - v, v)
            p = t[:, 0] + u * (t[:, 1] - t[:, 0]) + v * (t[:, 2] - t[:, 0])
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, m.geom_quat[g])
            self.pts.setdefault(b, []).append(np.vstack([p, V]) @ R.reshape(3, 3).T + m.geom_pos[g])
        self.pts = {b: np.vstack(p) for b, p in self.pts.items()}
        names = ["base_link", *S.LINKS, "paddle"]
        # Neighbours share a bearing; wrist2/wrist3/paddle turn about one axis or share a flange.
        self.pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 2:] if (a, b) != ("wrist2_link", "paddle")]
        self.pairs.append(("wrist2_link", "paddle"))  # excluded from the sim's own contacts: measured, see report
        self.trees = {b: cKDTree(p) for b, p in self.pts.items()}

    def gaps(self, d) -> dict:
        T = {b: (d.body(b).xpos.copy(), d.body(b).xmat.reshape(3, 3).copy()) for b in self.pts}
        out = {}
        for a, b in self.pairs:
            p = (self.pts[b] @ T[b][1].T + T[b][0] - T[a][0]) @ T[a][1]
            out[f"{a}-{b}"] = float(self.trees[a].query(p, distance_upper_bound=0.4)[0].min())
        lo = np.inf
        for b in (*S.LINKS[1:], "paddle"):
            p = self.pts[b] @ T[b][1].T + T[b][0]
            over = np.hypot(p[:, 0], p[:, 1]) < S.TABLE_RADIUS + 0.01
            gap = np.where(over, p[:, 2], np.where(p[:, 2] < 0, np.hypot(p[:, 0], p[:, 1]) - S.TABLE_RADIUS, p[:, 2]))
            gap = np.where(~over & (p[:, 2] > 0), np.hypot(np.hypot(p[:, 0], p[:, 1]) - S.TABLE_RADIUS, p[:, 2]), gap)
            lo = min(lo, float(gap.min()))
        out["table"] = lo
        return out


# -- what the camera would really see --------------------------------------------------------------

class Eye:
    """The scene with a real printed STag on the arm, rendered at the sensor's size and read by STag."""

    def __init__(self, scene, marker_id: int, size_m: float, T_fm):
        import cv2
        from sim.fiducials import BORDER, marker
        n = 600
        tag = marker(marker_id, 21, n)
        img = cv2.cvtColor(tag, cv2.COLOR_GRAY2RGB)  # it brings its own white card: the black is 1/1.25 of it
        f = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        cv2.imwrite(f.name, img)
        half = size_m / 2 * (1 + 2 * BORDER)
        spec = mujoco.MjSpec.from_file(str(scene))
        spec.add_texture(name="tag", type=mujoco.mjtTexture.mjTEXTURE_2D, file=f.name)
        mat = spec.add_material(name="tag", specular=0, shininess=0)
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "tag"
        me = spec.add_mesh(name="tagcard")
        V = [[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]]
        uv = [[0, 0], [1, 0], [1, 1], [0, 1]]  # resolved by the self-test in check()
        me.uservert = np.array(V + [[x, y, -0.0006] for x, y, _ in V]).ravel()
        me.usertexcoord = np.array(uv + uv, float).ravel()
        me.userface = np.array([0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5,
                                2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7])
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, T_fm[:3, :3].ravel())
        body = spec.body("wrist3_link")
        g = body.add_geom(name="tagcard", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="tagcard", material="tag",
                          pos=np.array([0, 0, 0.1]) + T_fm[:3, 3], quat=q, contype=0, conaffinity=0, mass=0, group=2)
        assert g is not None
        spec.visual.global_.offwidth, spec.visual.global_.offheight = 1920, 1080
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        self.r = mujoco.Renderer(self.m, SENSOR[1], SENSOR[0])
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[3] = 0
        self.opt.sitegroup[4] = 0

    def shoot(self, src: Arm, d0, cam: int):
        m, d = self.m, self.d
        m.cam_pos[cam], m.cam_quat[cam], m.cam_fovy[cam], m.cam_mode[cam] = (
            src.m.cam_pos[cam], src.m.cam_quat[cam], src.m.cam_fovy[cam], src.m.cam_mode[cam])
        d.qpos[:] = d0.qpos
        mujoco.mj_forward(m, d)
        self.r.update_scene(d, cam, self.opt)
        return self.r.render().copy()

    def close(self):
        self.r.close()


def read(img, marker_id: int, K, p_cam):
    """(corner error in px, or None when not read). Corner order must match calib.corners."""
    import cv2
    import stag
    c, ids, _ = stag.detectMarkers(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), 21)
    if ids is None:
        return None, None
    hit = [np.asarray(k, float).reshape(4, 2) for k, i in zip(c, np.ravel(ids)) if int(i) == marker_id]
    if not hit:
        return None, None
    want = calib.project(K, p_cam)
    e = min((float(np.sqrt(((h + 0.5 - want) ** 2).sum(1).mean())), k) for k, h in enumerate(hit))
    return e[0], hit[e[1]] + 0.5


# -- one calibration session ------------------------------------------------------------------------

def session(seed: int, start=None, pictures=False, gap_every=16, keep=None, mount="racket-holder"):
    w = World(seed=seed, calibration_dir=tempfile.mkdtemp())
    w._try_load()
    if w.arm is None:
        raise SystemExit(w.error)
    w.settings = {**world.DEFAULT_SETTINGS, "mount": mount}
    w._hide_truth(first=True)
    w.call = lambda fn, timeout=0: fn()
    a = w.arm
    if start is not None:
        a.data.qpos[a.qadr] = start
        a.data.qvel[:] = 0
        a.data.ctrl[a.act] = start
        mujoco.mj_forward(a.m, a.data)
        w.lim = Limiter(a, world.MOVE_DEG_S, a.q())
    sid = a.m.site("paddle_face").id
    shells, shot = Shells(a.m), mujoco.MjData(a.m)
    eye = Eye(w.scene, w.settings["id"], w.settings["size_mm"] / 1000, w.truth["T_fm"]) if pictures else None
    cam = w._cal_camera()
    K = calib.lens(*SENSOR, float(a.m.cam_fovy[cam]))
    size = w.settings["size_mm"] / 1000

    stops, gaps, worst = [], {}, dict(joint_speed=0.0, cmd_acc=0.0, track=0.0, torque=0.0, tip_speed=0.0, limit=np.inf)
    worst["acc_each"], worst["torque_each"], worst["full_torque_ms"] = np.zeros(6), np.zeros(6), 0
    contacts: Counter = Counter()
    low = np.inf
    seen, t, tip0, cmd, n_home = 0, 0, None, [], None
    w.calibrate()
    planned = None
    while w.job is not None and t < 60000:
        views = w.cal["views"]
        # The view is taken at the start of a control step, so that instant is what a stop is judged on.
        before = (a.data.qpos.copy(), a.data.qvel.copy(), w.lim.q.copy())
        w._control()
        t += 1
        if w.cal["step"] == "plan":
            continue
        if planned is None:
            planned = w.cal.get("total")
        q, qd = a.q(), a.qd()
        cmd.append(w.lim.q.copy())
        if len(cmd) > 3:
            c = np.array(cmd[-3:])
            acc = np.abs(c[2] - 2 * c[1] + c[0]) / CTL_DT ** 2
            worst["acc_each"] = np.maximum(worst["acc_each"], DEG(acc))
        tip = a.data.site_xpos[sid].copy()
        if tip0 is not None:
            worst["tip_speed"] = max(worst["tip_speed"], float(np.linalg.norm(tip - tip0) / CTL_DT))
        tip0 = tip
        worst["joint_speed"] = max(worst["joint_speed"], float(DEG(np.abs(qd).max())))
        worst["track"] = max(worst["track"], float(DEG(np.abs(w.lim.q - q).max())))
        frac = np.abs(a.data.qfrc_actuator[a.dadr]) / S.TORQUE
        worst["torque"] = max(worst["torque"], float(frac.max()))
        worst["torque_each"] = np.maximum(worst["torque_each"], frac)
        worst["full_torque_ms"] += 10 * bool((frac > 0.999).any())
        worst["limit"] = min(worst["limit"], float(DEG(np.minimum(q - S.SOFT_LOWER, S.SOFT_UPPER - q).min())))
        for c in a.data.contact[:a.data.ncon]:
            pair = tuple(sorted(a.m.body(a.m.geom_bodyid[g]).name for g in (c.geom1, c.geom2)))
            if c.dist < 0 and pair != ("ball", "table"):
                contacts[pair] += 1
        low = min(low, a.floor.lowest_in(a.data))
        if t % gap_every == 0:
            for k, v in shells.gaps(a.data).items():
                gaps[k] = min(gaps.get(k, np.inf), v)
        if w.cal["views"] > views:  # it just took a view: what is true here?
            seen += 1
            at = shot
            at.qpos[:], at.qvel[:] = before[0], before[1]
            mujoco.mj_forward(a.m, at)
            q, qd, want = a.q(at), a.qd(at), before[2]
            T = a.flange_T(at)
            p = calib.to_camera(w.truth["T_bc"], T, w.truth["T_fm"], calib.corners(size))
            s = dict(q_deg=DEG(q).round(2).tolist(), off_deg=float(DEG(np.abs(q - want).max())),
                     speed_deg_s=float(DEG(np.abs(qd).max())), flange_m=T[:3, 3].round(4).tolist(),
                     fk_mm=float(1e3 * np.linalg.norm(S.dh_fk(q)[:3, 3] - T[:3, 3])),
                     side_px=float(min(np.linalg.norm(np.diff(calib.project(K, p), axis=0), axis=1))))
            if eye is not None:
                img = eye.shoot(a, at, cam)
                err, hit = read(img, w.settings["id"], K, p)
                s["read"], s["corner_px"] = err is not None, err
                s["_T"], s["_px"] = T, hit
                if keep is not None:
                    keep.append((seed, seen, img, calib.project(K, p), err))
            stops.append(s)
    res = dict(seed=seed, status=w.cal["status"], why=w.cal["why"], planned=planned, visited=len(stops), skipped=w.cal.get("skipped", 0), lowest_mm=low * 1e3, seconds=t * CTL_DT,
               home_off_deg=float(DEG(np.abs(a.q() - a.home).max())), contacts={"-".join(k): v for k, v in contacts.items()},
               gaps_mm={k: 1e3 * v for k, v in gaps.items()}, worst=worst, stops=stops, result=w.cal["result"])
    if eye is not None:
        ok = [s for s in stops if s["read"]]
        res["read"] = len(ok)
        if len(ok) >= 8:  # solve again from pictures alone, hold out every fourth
            fit = [s for i, s in enumerate(ok) if i % 4 != 1]
            held = [s for i, s in enumerate(ok) if i % 4 == 1]
            sol = calib.solve(K, size, [s["_T"] for s in fit], [s["_px"] for s in fit])
            sc = calib.score(K, size, sol, [s["_T"] for s in held], [s["_px"] for s in held], w.truth)
            res["from_pictures"] = {k: sc[k] for k in ("px", "mm", "mm_worst", "camera_mm", "camera_deg", "pass")}
        eye.close()
    for s in stops:
        s.pop("_T", None)
        s.pop("_px", None)
    return res


def photo_start():
    """Is there a checked way from the folded pose in the photo to home?"""
    w = World(seed=0, calibration_dir=tempfile.mkdtemp())
    w._try_load()
    q = S.PHOTO_POSE
    a, d = w._plan_arm, w._scratch
    return dict(clear=a.clear(d, q), touching=[[a.m.body(i).name for i in p] for p in (a.clear(d, q), a.touching(d))[1]],
                straight_to_home=w._way_clear(q, a.home), straight_from_home=w._way_clear(a.home, q))


def roam(n=200, seed=0, cap=world.MOVE_DEG_S):
    """Random reachable poses, straight moves between them where the planner says clear."""
    w = World(seed=seed, calibration_dir=tempfile.mkdtemp())
    w._try_load()
    a, r = w.arm, np.random.default_rng(seed)
    done = skipped = touched = 0
    off = track = 0.0
    while done < n:
        q = r.uniform(a.lo + 0.05, a.hi - 0.05)
        T = w._plan_arm.fk(w._scratch, q)
        if T[2, 3] < 0.12 or not w._plan_arm.clear(w._scratch, q):
            continue
        if not w._way_clear(w.lim.q, q):
            skipped += 1
            continue
        hit = False
        for _ in w._move(q):
            cmd = w.lim.step(w.cmd_goal, CTL_DT)
            a.advance(a.data, CTL_DT, cmd)
            hit |= bool(a.touching(a.data))
            track = max(track, float(DEG(np.abs(cmd - a.q()).max())))
        for _ in range(40):
            a.advance(a.data, CTL_DT, w.lim.step(q, CTL_DT))
        off = max(off, float(DEG(np.abs(a.q() - q).max())))
        touched += hit
        done += 1
    return dict(moves=done, blocked_and_refused=skipped, touched=touched, worst_stop_off_deg=off, worst_track_deg=track)


def summarise(rs):
    stops = [s for r in rs for s in r["stops"]]
    g: dict = {}
    for r in rs:
        for k, v in r["gaps_mm"].items():
            g[k] = min(g.get(k, np.inf), v)
    acc = np.max([r["worst"]["acc_each"] for r in rs], axis=0)
    pics = [s for s in stops if "read" in s]
    out = dict(sessions=len(rs), status=dict(Counter(r["status"] for r in rs)), why=dict(Counter(r["why"] for r in rs if r["why"])),
               planned=dict(Counter(r["planned"] for r in rs)), stops=len(stops), skipped=sum(r["skipped"] for r in rs), lowest_mm=min(r["lowest_mm"] for r in rs),
               stops_arrived=sum(s["off_deg"] < ARRIVED_DEG for s in stops), stops_still=sum(s["speed_deg_s"] < REST_DEG_S for s in stops),
               worst_off_deg=max((s["off_deg"] for s in stops), default=None),
               worst_speed_at_stop=max((s["speed_deg_s"] for s in stops), default=None),
               worst_fk_mm=max((s["fk_mm"] for s in stops), default=None),
               smallest_marker_px=min((s["side_px"] for s in stops), default=None),
               home_off_deg=max(r["home_off_deg"] for r in rs), contacts=dict(sum((Counter(r["contacts"]) for r in rs), Counter())),
               closest_mm=dict(sorted(g.items(), key=lambda kv: kv[1])[:8]), table_mm=g.get("table"),
               joint_speed=max(r["worst"]["joint_speed"] for r in rs), tip_speed=max(r["worst"]["tip_speed"] for r in rs),
               acc_each_deg_s2=acc, torque_each=np.max([r["worst"]["torque_each"] for r in rs], axis=0),
               full_torque_ms=max(r["worst"]["full_torque_ms"] for r in rs), track_deg=max(r["worst"]["track"] for r in rs), torque_frac=max(r["worst"]["torque"] for r in rs),
               limit_margin_deg=min(r["worst"]["limit"] for r in rs), seconds_mean=float(np.mean([r["seconds"] for r in rs])),
               seconds_max=float(np.max([r["seconds"] for r in rs])))
    if pics:
        e = np.array([s["corner_px"] for s in pics if s["read"]])
        out.update(pictures=len(pics), pictures_read=len(e), corner_px_median=float(np.median(e)) if len(e) else None,
                   corner_px_worst=float(e.max()) if len(e) else None,
                   read_per_session=[r["read"] for r in rs if "read" in r],
                   from_pictures=[r.get("from_pictures") for r in rs if "read" in r])
    return out


def _one(seed, pictures, mount):
    keep: list = []
    return session(seed, pictures=seed < pictures, keep=keep if seed < pictures else None, mount=mount), keep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, default=40)
    ap.add_argument("--pictures", type=int, default=12)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--mount", default="racket-holder", choices=sorted(world.MOUNTS))
    ap.add_argument("--name", default="calib_visit")
    ap.add_argument("--dump", default="")
    a = ap.parse_args(argv)
    t0, keep = time.time(), []
    rs = []
    crashed = Counter()
    for tries in range(4):  # the STag reader can crash the whole process (see the report): try those again
        left = [i for i in range(a.sessions) if i not in {r["seed"] for r in rs}]
        futs = {}
        with ProcessPoolExecutor(1 if tries > 1 else a.jobs, max_tasks_per_child=1, mp_context=get_context("spawn")) as pool:
            for i in left:
                futs[pool.submit(_one, i, a.pictures, a.mount)] = i
            for f in as_completed(futs):
                try:
                    r, shots = f.result()
                except BrokenProcessPool:
                    crashed[futs[f]] += 1
                    continue
                rs.append(r)
                keep += shots
                print(f"{r['seed']:3d} {r['status']:7s} {r['visited']}/{r['planned']} read {r.get('read', '-')} {r['seconds']:.0f} s "
                      f"contacts {r['contacts']} {r['why']} {r.get('from_pictures', '')}", flush=True)
    rs.sort(key=lambda r: r["seed"])
    print("pool broke while these were queued or running", dict(crashed), "missing", a.sessions - len(rs), flush=True)
    out = dict(title="Visiting every calibration position", question="Can the arm visit every calibration position?",
               label="sim", mount=a.mount, nominal=summarise(rs), photo=photo_start(), roam=roam())
    if a.dump:
        import cv2
        for seed, i, img, u, err in keep:
            b = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            cv2.polylines(b, [u.round().astype(np.int32).reshape(-1, 1, 2)], True, (0, 200, 0) if err is not None else (0, 0, 255), 2)
            cv2.imwrite(f"{a.dump}/s{seed:02d}_v{i:02d}_{'ok' if err is not None else 'MISS'}.jpg", b)
    out["sessions_raw"] = rs
    png = write(a.name, out)
    first = [k for k in keep if k[0] == 0]
    if first:  # what the camera saw at every stop of one session
        import cv2
        tiles = []
        for _, _, img, u, err in first:
            b = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            cv2.polylines(b, [u.round().astype(np.int32).reshape(-1, 1, 2)], True, (50, 160, 40) if err is not None else (0, 0, 255), 4)
            tiles.append(cv2.resize(b, (320, 240), interpolation=cv2.INTER_AREA))
        tiles += [np.full_like(tiles[0], 235)] * (-len(tiles) % 6)
        cv2.imwrite(str(png), np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]))
    import json
    from .common import _plain
    print(json.dumps(_plain({k: v for k, v in out.items() if k != "sessions_raw"}), indent=1))
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
