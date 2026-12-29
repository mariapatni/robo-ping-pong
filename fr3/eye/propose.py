"""Draft boxes for every picture in the pool with OWLv2 (a big pretrained open-vocabulary
detector, used offline only, never on the robot). Writes out/fr3/eye/proposals.json.

    out/fr3/eye/venv/bin/python -m fr3.eye.propose
"""

from __future__ import annotations

import json

import torch
from PIL import Image
from transformers import Owlv2ForObjectDetection, Owlv2Processor

from .collect import EYE, POOL

NAME = "google/owlv2-base-patch16-ensemble"
ASK = {"orange": ["an orange ping pong ball", "a ping pong ball", "a small orange ball"],
       "white": ["a white ping pong ball", "a ping pong ball"], "black": ["a black ball", "a small black ball"]}


def main():
    proc, dev = Owlv2Processor.from_pretrained(NAME), "mps"
    net = Owlv2ForObjectDetection.from_pretrained(NAME).to(dev).eval()
    pool, out = json.loads((EYE / "pool.json").read_text()), {}
    f = EYE / "proposals.json"
    if f.exists():
        out = json.loads(f.read_text())
    keep = set(json.loads((EYE / "web_candidates.json").read_text()))  # web photos with a round orange blob at all
    for n, p in enumerate(pool):
        if p["id"] in out or (p["source"] == "web" and p["id"] not in keep):
            continue
        im = Image.open(POOL / f"{p['id']}.jpg").convert("RGB")
        x = proc(text=[ASK[p["ball"]]], images=im, return_tensors="pt").to(dev)
        with torch.no_grad():
            y = net(**x)
        r = proc.post_process_grounded_object_detection(y, threshold=0.08, target_sizes=[(im.height, im.width)])[0]
        out[p["id"]] = [[round(float(s), 3), int(l)] + [round(float(v), 1) for v in b]
                        for s, l, b in zip(r["scores"].cpu(), r["labels"].cpu(), r["boxes"].cpu())]
        if n % 50 == 0:
            print(n, len(pool), flush=True)
            f.write_text(json.dumps(out))
    f.write_text(json.dumps(out))
    print("done", flush=True)


if __name__ == "__main__":
    main()
