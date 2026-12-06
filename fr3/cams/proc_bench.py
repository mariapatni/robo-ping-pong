"""How long each step between the camera and the policy takes on this Mac, per frame (no camera, no arm).

    out/fr3/eye/venv/bin/python -m fr3.cams.proc_bench      -> out/fr3/cams/exposure/bench.json

Steps: colour conversion of the camera's NV12, shrinking, software fixes for light (grey-world white balance, CLAHE,
gamma), fusing two exposures (Mertens), the colour finder, and the small ball network on CPU and on the GPU (mps).
Each is timed over many repeats on a real frame; median and 99th percentile.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out" / "fr3" / "cams" / "exposure"


def t(fn, n=150):
    for _ in range(5):
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    ts = np.array(ts) * 1e3
    return {"ms_median": round(float(np.median(ts)), 3), "ms_p99": round(float(np.percentile(ts, 99)), 3)}


def nv12(bgr):
    yuv = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
    h, w = bgr.shape[:2]
    y, u, v = yuv[:h], yuv[h:h + h // 4].reshape(-1), yuv[h + h // 4:].reshape(-1)
    uv = np.empty(u.size * 2, np.uint8)
    uv[0::2], uv[1::2] = u, v
    return np.vstack([y, uv.reshape(h // 2, w)])


def grey_world(img):
    m = img.reshape(-1, 3).mean(0)
    return cv2.convertScaleAbs(img * (m.mean() / np.maximum(m, 1))[None, None, :])


def main():
    import torch
    from fr3.cams.ball import Finder, load_colours
    from fr3.cams.flight import BrightFinder
    from fr3.eye.nets import Finder as Net
    OUT.mkdir(parents=True, exist_ok=True)
    src = sorted((ROOT / "out/fr3/eye/rig/20261206-093850-daylight").glob("*.jpg"))[900]
    f720 = cv2.imread(str(src))
    f1080 = cv2.resize(f720, (1920, 1080))
    dark = cv2.convertScaleAbs(f720, alpha=0.4)
    small = cv2.resize(f720, (320, 184))
    clahe = cv2.createCLAHE(2.0, (8, 8))
    lut = np.array([((i / 255) ** 0.6) * 255 for i in range(256)], np.uint8)
    merge = cv2.createMergeMertens()
    res = {"made": time.strftime("%Y-%m-%d %H:%M"), "kind": "real", "machine": "this Mac (shared with other jobs)", "steps": {}}
    S = res["steps"]
    n7, n10 = nv12(f720), nv12(f1080)
    S["NV12 to colour, 1280x720"] = t(lambda: cv2.cvtColor(n7, cv2.COLOR_YUV2BGR_NV12))
    S["NV12 to colour, 1920x1080"] = t(lambda: cv2.cvtColor(n10, cv2.COLOR_YUV2BGR_NV12))
    S["shrink 1280x720 to 320x184"] = t(lambda: cv2.resize(f720, (320, 184), interpolation=cv2.INTER_AREA))
    S["shrink 1920x1080 to 320x184"] = t(lambda: cv2.resize(f1080, (320, 184), interpolation=cv2.INTER_AREA))
    S["grey-world white balance, 1280x720"] = t(lambda: grey_world(f720))
    S["grey-world white balance, 320x184"] = t(lambda: grey_world(small))
    S["gamma (lookup table), 1280x720"] = t(lambda: cv2.LUT(f720, lut))
    def cl(img):
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        lab[..., 0] = clahe.apply(lab[..., 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    S["CLAHE local contrast, 1280x720"] = t(lambda: cl(f720))
    S["CLAHE local contrast, 320x184"] = t(lambda: cl(small))
    S["fuse 2 exposures (Mertens), 1280x720"] = t(lambda: merge.process([dark, f720]), n=30)
    S["fuse 2 exposures (Mertens), 320x184"] = t(lambda: merge.process([cv2.resize(dark, (320, 184)), small]), n=100)
    cf, bf = Finder(load_colours()), BrightFinder(load_colours())
    S["colour finder, whole frame"] = t(lambda: cf.search(f720))
    S["colour finder + highlight, whole frame"] = t(lambda: bf.search(f720))
    S["colour finder, window around last ball"] = t(lambda: cf.window(f720, (640, 360), 12.0))
    net = Net().eval()
    x = torch.from_numpy(small[..., ::-1].transpose(2, 0, 1).copy()).float()[None] / 255
    for th in (1, 4):
        torch.set_num_threads(th)
        with torch.no_grad():
            S[f"ball network, CPU {th} thread{'s' if th > 1 else ''}"] = t(lambda: net(x))
    if torch.backends.mps.is_available():
        netm, xm = Net().eval().to("mps"), x.to("mps")
        def run():
            with torch.no_grad():
                y = netm(xm)
            y.cpu()
        S["ball network, GPU (mps), with copy back"] = t(run)
    try:
        import onnxruntime as ort
        p = ROOT / "out/fr3/eye/rig/model/finder.onnx"
        sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
        xi = x.numpy()
        S["ball network, ONNX runtime CPU"] = t(lambda: sess.run(None, {"image": xi}))
    except Exception as e:  # noqa: BLE001
        res["onnx"] = f"not timed: {type(e).__name__}"
    (OUT / "bench.json").write_text(json.dumps(res, indent=1))
    for k, v in S.items():
        print(f"{k:45s} {v['ms_median']:8.3f} ms   p99 {v['ms_p99']:8.3f}")


if __name__ == "__main__":
    main()
