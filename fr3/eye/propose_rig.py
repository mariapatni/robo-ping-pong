"""Draft ball labels for a rig recording (fr3/cams/record_ball.py): OWLv2 offline, beside the colour finder.

    out/fr3/eye/venv/bin/python -m fr3.eye.propose_rig out/fr3/eye/rig/<session>

Writes <session>/owl.json: per frame, OWLv2's boxes [score, x0, y0, x1, y1] for "an orange ping pong ball".
OWLv2 is a big pretrained detector, far too slow for the robot (~0.3 s a picture); it only drafts labels.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from PIL import Image
from transformers import Owlv2ForObjectDetection, Owlv2Processor

NAME = "google/owlv2-base-patch16-ensemble"
ASK = ["an orange ping pong ball", "a ping pong ball", "a small orange ball"]


def main(argv=None):
    args = argv or sys.argv[1:]
    d = Path(args[0])
    stride = int(args[1]) if len(args) > 1 else 1  # neighbouring frames are 0.1 s apart and nearly the same
    out_f = d / "owl.json"
    out = json.loads(out_f.read_text()) if out_f.exists() else {}
    proc, dev = Owlv2Processor.from_pretrained(NAME), "mps"
    net = Owlv2ForObjectDetection.from_pretrained(NAME).to(dev).eval()
    files = sorted(p.name for p in d.glob("*.jpg"))[::stride]
    for n, name in enumerate(files):
        if name in out:
            continue
        im = Image.open(d / name).convert("RGB")
        x = proc(text=[ASK], images=im, return_tensors="pt").to(dev)
        with torch.no_grad():
            y = net(**x)
        r = proc.post_process_grounded_object_detection(y, threshold=0.05, target_sizes=[(im.height, im.width)])[0]
        out[name] = sorted([[round(float(s), 3)] + [round(float(v), 1) for v in b] for s, b in zip(r["scores"].cpu(), r["boxes"].cpu())],
                           reverse=True)[:5]
        if n % 50 == 0:
            out_f.write_text(json.dumps(out))
            print(n, len(files), name, out[name][:1], flush=True)
    out_f.write_text(json.dumps(out))
    print("done", len(out))


if __name__ == "__main__":
    main()
