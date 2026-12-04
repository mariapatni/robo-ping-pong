"""How long each candidate takes, untrained: speed does not depend on the weights.

    out/fr3/eye/venv/bin/python -m fr3.eye.speed

Times each part on this Mac, one picture at a time: p50 / p99 ms over 2000 runs.
"""

from __future__ import annotations

import json
import time

import cv2
import numpy as np
import onnxruntime as ort
import torch

from .collect import EYE
from .nets import Finder, Window


def clock(fn, n=2000, warm=200):
    for _ in range(warm):
        fn()
    t = np.empty(n)
    for i in range(n):
        a = time.perf_counter()
        fn()
        t[i] = time.perf_counter() - a
    return [round(float(np.percentile(t, q)) * 1e3, 3) for q in (50, 99)]


def ort_session(net, shape, name, threads):
    f = EYE / "bench" / f"{name}.onnx"
    f.parent.mkdir(exist_ok=True)
    torch.onnx.export(net.eval(), (torch.zeros(shape),), str(f), dynamo=False, input_names=["x"], output_names=["y"])
    o = ort.SessionOptions()
    o.intra_op_num_threads, o.inter_op_num_threads = threads, 1
    return ort.InferenceSession(str(f), o, providers=["CPUExecutionProvider"])


def main():
    out, frame = [], np.random.default_rng(0).integers(0, 255, (720, 1280, 3), np.uint8)
    cv2.setNumThreads(1)
    for size in ((320, 180), (256, 144), (640, 360)):
        def prep():
            s = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            return s.transpose(2, 0, 1)[None].astype(np.float32) * (1 / 255)
        out.append(("shrink frame + to float", f"{size[0]}x{size[1]}", None, None, clock(prep, 500)))
    for nm, net, shape in [("finder S 6-12-16", Finder((6, 12, 16), 1), (1, 3, 184, 320)),
                           ("finder M 8-16-32", Finder((8, 16, 32), 2), (1, 3, 184, 320)),
                           ("finder L 12-24-48", Finder((12, 24, 48), 3), (1, 3, 184, 320)),
                           ("finder M 8-16-32", Finder((8, 16, 32), 2), (1, 3, 360, 640)),
                           ("window 8-16-24", Window(), (1, 3, 48, 48))]:
        net.eval()
        net(torch.zeros(shape))
        params = sum(p.numel() for p in net.parameters())
        x = np.random.default_rng(1).random(shape, np.float32)
        for th in (1, 2, 4):
            s = ort_session(net, shape, f"{nm.replace(' ', '_')}_{shape[3]}", th)
            out.append((nm, f"{shape[3]}x{shape[2]}", params, f"onnx cpu {th} thread", clock(lambda: s.run(None, {"x": x}), 1000)))
        try:
            import coremltools as ct
            m = ct.convert(torch.jit.trace(net, torch.zeros(shape)), inputs=[ct.TensorType("x", shape)],
                           compute_precision=ct.precision.FLOAT16, minimum_deployment_target=ct.target.macOS13)
            f = EYE / "bench" / f"{nm.replace(' ', '_')}_{shape[3]}.mlpackage"
            m.save(str(f))
            m2 = ct.models.MLModel(str(f), compute_units=ct.ComputeUnit.CPU_AND_NE)
            out.append((nm, f"{shape[3]}x{shape[2]}", params, "coreml neural engine", clock(lambda: m2.predict({"x": x}), 500)))
        except Exception as e:
            print("coreml:", str(e)[:120])
    for r in out:
        print(f"{r[0]:26s} {r[1]:9s} {str(r[2]):>7s}  {str(r[3]):22s} p50 {r[4][0]:6.3f}  p99 {r[4][1]:6.3f} ms", flush=True)
    (EYE / "speed.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
