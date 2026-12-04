"""Where is the camera, and where is the marker on the arm? Solved together.

Frames: base (b), flange (f), marker (m), camera (c, OpenCV: x right, y down,
z forward). T_ab takes a point in b to a. Known: T_bf from the joint angles,
the lens K, and the marker's size. Seen: the marker's four corners, in pixels.
Unknown: T_bc (the camera) and T_fm (the marker on the flange). A corner is seen at

    pixel = project( K,  inv(T_bc) . T_bf . T_fm . corner )

Closed-form start (the robot-world / hand-eye equation), then least squares on
every corner of every view. Nothing here knows about the sim.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

PASS_PX, PASS_MM = 2.0, 5.0


def se3(pos, rotvec) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R.from_rotvec(rotvec).as_matrix()
    T[:3, 3] = pos
    return T


def inv(T: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = T[:3, :3].T
    out[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return out


def corners(size_m: float) -> np.ndarray:
    s = size_m / 2
    return np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], float)


def lens(width: int, height: int, fovy_deg: float) -> np.ndarray:
    f = height / 2 / np.tan(np.radians(fovy_deg) / 2)
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])


def to_camera(T_bc, T_bf, T_fm, pts) -> np.ndarray:
    T = inv(T_bc) @ T_bf @ T_fm
    return pts @ T[:3, :3].T + T[:3, 3]


def project(K, p) -> np.ndarray:
    z = np.maximum(p[:, 2], 1e-6)
    return np.stack([K[0, 0] * p[:, 0] / z + K[0, 2], K[1, 1] * p[:, 1] / z + K[1, 2]], 1)


def _pnp(K, pts, px) -> list[np.ndarray]:
    """Both poses a flat square can have, best first."""
    import cv2
    obj = pts.astype(np.float64)
    n, rv, tv, err = cv2.solvePnPGeneric(obj, px.astype(np.float64).reshape(-1, 1, 2), K, None,
                                         flags=cv2.SOLVEPNP_IPPE_SQUARE)
    out = []
    for r, t in zip(rv, tv):
        T = np.eye(4)
        T[:3, :3] = R.from_rotvec(np.asarray(r).ravel()).as_matrix()
        T[:3, 3] = np.asarray(t).ravel()
        out.append(T)
    return out


def _closed_form(T_bf, T_cm):
    """Solve T_bf X = Z T_cm for X = T_fm, Z = T_bc."""
    A = []
    for a, b in zip(T_bf, T_cm):  # vec(Ra Rx) - vec(Rz Rb) = 0, column stacked
        A.append(np.hstack([np.kron(np.eye(3), a[:3, :3]), -np.kron(b[:3, :3].T, np.eye(3))]))
    v = np.linalg.svd(np.vstack(A))[2][-1]
    X, Z = v[:9].reshape(3, 3, order="F"), v[9:].reshape(3, 3, order="F")
    if np.linalg.det(X) < 0:
        X, Z = -X, -Z

    def rot(M):
        U, _, Vt = np.linalg.svd(M)
        return U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    Rx, Rz = rot(X), rot(Z)
    M = np.vstack([np.hstack([a[:3, :3], -np.eye(3)]) for a in T_bf])
    y = np.concatenate([Rz @ b[:3, 3] - a[:3, 3] for a, b in zip(T_bf, T_cm)])
    t = np.linalg.lstsq(M, y, rcond=None)[0]
    Tx, Tz = np.eye(4), np.eye(4)
    Tx[:3, :3], Tx[:3, 3] = Rx, t[:3]
    Tz[:3, :3], Tz[:3, 3] = Rz, t[3:]
    return Tz, Tx


def _pack(T_bc, T_fm):
    return np.r_[T_bc[:3, 3], R.from_matrix(T_bc[:3, :3]).as_rotvec(),
                 T_fm[:3, 3], R.from_matrix(T_fm[:3, :3]).as_rotvec()]


def solve(K, size_m: float, T_bf: list, px: list, guess=None) -> dict:
    """Camera in base and marker on flange from views (flange pose, 4 corner pixels)."""
    if len(T_bf) < 5:
        raise ValueError("need at least 5 views to calibrate")
    pts = corners(size_m)
    T_bf = [np.asarray(T) for T in T_bf]
    px = [np.asarray(p, float) for p in px]

    def resid(x):
        Tc, Tm = se3(x[:3], x[3:6]), se3(x[6:9], x[9:12])
        return np.concatenate([(project(K, to_camera(Tc, T, Tm, pts)) - p).ravel() for T, p in zip(T_bf, px)])

    cand = [_pnp(K, pts, p) for p in px]
    pick = [c[0] for c in cand]
    starts = []
    for _ in range(4):  # a flat square has two readings; keep whichever the others agree with
        Tc, Tm = _closed_form(T_bf, pick)
        starts.append(_pack(Tc, Tm))
        new = [min(c, key=lambda T: np.linalg.norm(inv(Tc) @ b @ Tm - T)) for c, b in zip(cand, T_bf)]
        if all(a is b for a, b in zip(new, pick)):
            break
        pick = new
    if guess is not None:
        starts.append(_pack(*guess))
    best = None
    for x0 in starts:
        try:
            s = least_squares(resid, x0, loss="soft_l1", f_scale=1.0, max_nfev=300)
        except ValueError:
            continue
        if best is None or s.cost < best.cost:
            best = s
    if best is None:
        raise ValueError("the solver found no starting point")
    x = best.x
    return {"T_bc": se3(x[:3], x[3:6]), "T_fm": se3(x[6:9], x[9:12]), "fit_px": rms_px(resid(x))}


def rms_px(r) -> float:
    r = np.asarray(r).reshape(-1, 2)
    return float(np.sqrt((r ** 2).sum(1).mean()))


def score(K, size_m, sol: dict, T_bf: list, px: list, truth: dict | None = None) -> dict:
    """Error on views the solver never saw. With the sim's truth, also in mm."""
    pts = corners(size_m)
    res = [(project(K, to_camera(sol["T_bc"], T, sol["T_fm"], pts)) - p) for T, p in zip(T_bf, px)]
    out = {"px": rms_px(np.concatenate(res)), "views": len(T_bf), "px_each": [rms_px(r) for r in res]}
    if truth is not None:
        # Take a marker corner the camera really sees, and place it in the base
        # frame through the solved camera: how far off is it?
        d = []
        for T in T_bf:
            seen = to_camera(truth["T_bc"], T, truth["T_fm"], pts)
            real = seen @ truth["T_bc"][:3, :3].T + truth["T_bc"][:3, 3]
            ours = seen @ sol["T_bc"][:3, :3].T + sol["T_bc"][:3, 3]
            d.append(np.linalg.norm(real - ours, axis=1))
        d = np.concatenate(d) * 1000
        out["mm"], out["mm_worst"] = float(np.sqrt((d ** 2).mean())), float(d.max())
        out["camera_mm"], out["camera_deg"] = _gap(sol["T_bc"], truth["T_bc"])
        out["marker_mm"], out["marker_deg"] = _gap(sol["T_fm"], truth["T_fm"])
    out["pass"] = bool(out["px"] < PASS_PX and out.get("mm", np.inf) < PASS_MM)
    return out


def _gap(A, B) -> tuple[float, float]:
    D = inv(A) @ B
    return (float(np.linalg.norm(A[:3, 3] - B[:3, 3]) * 1000),
            float(np.degrees(R.from_matrix(D[:3, :3]).magnitude())))


def simulate_views(K, size_m, T_bc, T_fm, T_bf, noise_px: float, rng) -> list:
    """What an ideal detector would report: projected corners plus pixel noise."""
    pts = corners(size_m)
    return [project(K, to_camera(T_bc, T, T_fm, pts)) + rng.normal(0, noise_px, (4, 2)) for T in T_bf]


def visible(K, size_m, T_bc, T_fm, T_bf, width, height, max_tilt_deg=60.0, min_side_px=24.0) -> bool:
    p = to_camera(T_bc, T_bf, T_fm, corners(size_m))
    if (p[:, 2] < 0.1).any():
        return False
    u = project(K, p)
    m = 0.04 * width
    if (u < m).any() or (u[:, 0] > width - m).any() or (u[:, 1] > height - m).any():
        return False
    n = np.cross(p[1] - p[0], p[3] - p[0])  # the printed face points along -(this) in OpenCV order
    n = -n / np.linalg.norm(n)
    view = -p.mean(0) / np.linalg.norm(p.mean(0))
    if n @ view < np.cos(np.radians(max_tilt_deg)):
        return False
    return min(np.linalg.norm(u[i] - u[i - 1]) for i in range(4)) >= min_side_px
