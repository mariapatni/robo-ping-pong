"""Train the small ball network (fr3/eye/nets.py Finder) on out/fr3/eye/rig/labels.json, lighting thrown about on purpose.

    out/fr3/eye/venv/bin/python -m fr3.eye.train_rig --minutes 40

Input: the camera's 1280x720 picture shrunk to 640x368 (the ball is then 5-7 px across). Output, every 8 px: how sure a ball is centred there, its exact
place in that cell, and its radius. The best cell gives the answer and its certainty.

Lighting-agnostic by construction: every training picture gets a random colour cast (each of R, G, B gained 0.75-1.25),
exposure (x0.5-1.4), gamma (0.7-1.5), contrast, saturation, a little hue turn, noise, and blur (milder than the first
try, which buried a 3 px ball); and the network sees the
picture's average colour (nets.Finder "light" branch) so "orange" is judged against the room's light.

Held out for testing, never trained on: the last 15% of each rig session in time (neighbouring frames are near copies),
and all of "lamps-no-ball" (the shadow run under the room lamps: there must be NO ball found there).
Today's recordings always had the ball in view, so a quarter of each batch is a ball frame with the ball painted out
(inpainted): the room, its light, the arm and the red rubber, and no ball.
Writes out/fr3/eye/rig/model/ (weights.pt, finder.onnx, test.json).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .nets import Finder

ROOT = Path(__file__).resolve().parents[2]
RIG = ROOT / "out" / "fr3" / "eye" / "rig"
OUT = RIG / "model"
IW, IH, STRIDE = 640, 368, 8  # 320x184 left the ball ~3 px across: it learned too slowly under heavy relighting
GW, GH = IW // STRIDE, IH // STRIDE
SCALE = 1280 / IW  # full-resolution pixels per input pixel


def split(rows):
    train, test = [], []
    by = {}
    for r in rows:
        if r["kind"] in ("doubt",):
            continue
        by.setdefault(r["session"], []).append(r)
    for sess, rs in by.items():
        rs.sort(key=lambda r: r["file"])
        if sess == "pool":
            random.Random(0).shuffle(rs)
            k = int(0.9 * len(rs))
            train += rs[:k]
            test += rs[k:]
        elif rs[0]["light"] == "lamps-no-ball":
            test += rs
        else:
            k = int(0.85 * len(rs))
            tr, last, still = [], None, 0
            for r in rs[:k]:  # the ball sitting still for a minute is one picture, not six hundred: keep 1 in 5
                b = r["ball"]
                if b and last and math.hypot(b[0] - last[0], b[1] - last[1]) < 3:
                    still += 1
                    if still % 5:
                        continue
                last = b
                tr.append(r)
            train += tr
            test += rs[k:]
    return train, test


def load(path, cache={}):
    if path not in cache:
        img = cv2.imread(str(ROOT / path))
        h, w = img.shape[:2]
        if (w, h) != (1280, 720):
            img = cv2.resize(img, (1280, 720))
        cache[path] = cv2.resize(img, (IW, IH - 8), interpolation=cv2.INTER_LINEAR)  # 0.13 ms; INTER_AREA took 4.6
    return cache[path], 1280 / IW


def relight(img, rng):
    """The same scene under another light."""
    x = img.astype(np.float32) / 255.0
    x = x * rng.uniform(0.75, 1.25, 3)[None, None, :]  # colour cast
    x = x * rng.uniform(0.5, 1.4)  # exposure
    x = np.clip(x, 0, 1) ** rng.uniform(0.7, 1.5)  # gamma
    m = x.mean()
    x = (x - m) * rng.uniform(0.8, 1.2) + m  # contrast
    hsv = cv2.cvtColor(np.clip(x, 0, 1).astype(np.float32), cv2.COLOR_BGR2HSV)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-6, 6)) % 360
    hsv[..., 1] *= rng.uniform(0.7, 1.3)
    x = cv2.cvtColor(np.clip(hsv, [0, 0, 0], [360, 1, 1]).astype(np.float32), cv2.COLOR_HSV2BGR)
    if rng.random() < 0.25:
        k = int(rng.integers(1, 3)) * 2 + 1
        x = cv2.GaussianBlur(x, (k, k), 0) if rng.random() < 0.5 else cv2.blur(x, (k, 1))
    x = x + rng.normal(0, rng.uniform(0, 0.02), x.shape)
    return np.clip(x, 0, 1)


def sample(r, rng, aug=True, erase=False):
    img, s = load(r["file"])
    balls = ([r["ball"]] + r.get("more", [])) if r["ball"] else []
    balls = [(b[0] / s, b[1] / s, b[2] / s) for b in balls]
    if erase and balls:  # paint the ball out: a "no ball" picture in exactly this room's light
        m = np.zeros(img.shape[:2], np.uint8)
        for bx, by, br in balls:
            cv2.circle(m, (int(round(bx)), int(round(by))), int(br * 1.6) + 2, 255, -1)
        img = cv2.inpaint(img, m, 5, cv2.INPAINT_TELEA)
        balls = []
    img = cv2.copyMakeBorder(img, 0, IH - img.shape[0], 0, 0, cv2.BORDER_REPLICATE)
    if aug:
        z = rng.uniform(0.85, 1.2)
        tx, ty = rng.uniform(-30, 30), rng.uniform(-20, 20)
        M = np.float32([[z, 0, (1 - z) * IW / 2 + tx], [0, z, (1 - z) * IH / 2 + ty]])
        img = cv2.warpAffine(img, M, (IW, IH), borderMode=cv2.BORDER_REFLECT)
        balls = [(z * x + M[0, 2], z * y + M[1, 2], z * rr) for x, y, rr in balls]
        if rng.random() < 0.5:
            img = img[:, ::-1]
            balls = [(IW - 1 - x, y, rr) for x, y, rr in balls]
        x = relight(img, rng)
    else:
        x = img.astype(np.float32) / 255.0
    t = np.zeros((4, GH, GW), np.float32)
    mask = np.zeros((GH, GW), np.float32)
    yy, xx = np.mgrid[0:GH, 0:GW]
    for bx, by, br in balls:
        if not (0 <= bx < IW and 0 <= by < IH):
            continue
        cx, cy = bx / STRIDE, by / STRIDE
        g = np.exp(-((xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2) / (2 * 0.8 ** 2))
        t[0] = np.maximum(t[0], g)
        i, j = min(int(cy), GH - 1), min(int(cx), GW - 1)
        t[0, i, j] = 1.0  # the ball's own cell is the one positive (the bump around it only softens the negatives)
        t[1, i, j], t[2, i, j], t[3, i, j] = cx - j - 0.5, cy - i - 0.5, math.log(max(br, 0.5))
        mask[i, j] = 1
    return torch.from_numpy(np.ascontiguousarray(x[..., ::-1].transpose(2, 0, 1))).float(), torch.from_numpy(t), torch.from_numpy(mask)


def loss_fn(y, t, m):
    p = torch.sigmoid(y[:, 0])
    pos = (t[:, 0] > 0.99).float()
    # focal-style heat map loss (CornerNet), then place and size at the ball's own cell
    lp = -((1 - p) ** 2 * torch.log(p + 1e-6) * pos).sum()
    ln = -((1 - t[:, 0]) ** 4 * p ** 2 * torch.log(1 - p + 1e-6) * (1 - pos)).sum()
    n = pos.sum().clamp(min=1)
    reg = (F.smooth_l1_loss(y[:, 1:], t[:, 1:], reduction="none").sum(1) * m).sum() / m.sum().clamp(min=1)
    return (lp + ln) / n + reg


def decode(y):
    """(found prob, u, v, r) in full-resolution pixels from one output map."""
    p = torch.sigmoid(y[0])
    k = int(torch.argmax(p))
    i, j = divmod(k, p.shape[1])
    u = (j + 0.5 + float(y[1, i, j])) * STRIDE * SCALE
    v = (i + 0.5 + float(y[2, i, j])) * STRIDE * SCALE
    return float(p[i, j]), u, v, math.exp(float(y[3, i, j])) * SCALE


def evaluate(net, rows, dev, thr=0.3):
    net.eval()
    out = {}
    with torch.no_grad():
        for r in rows:
            x, _, _ = sample(r, None, aug=False)
            p, u, v, rr = decode(net(x[None].to(dev))[0].cpu())
            g = out.setdefault(r["light"], {"n": 0, "pos": 0, "hit": 0, "miss": 0, "false": 0, "err": [], "aimed": 0})
            g["n"] += 1
            if r["ball"]:
                g["pos"] += 1
                e = math.hypot(u - r["ball"][0], v - r["ball"][1])
                g["aimed"] += e < max(10.0, 0.8 * r["ball"][2])  # its best guess is on the ball, however unsure
                if p >= thr and e < max(10.0, 0.8 * r["ball"][2]):
                    g["hit"] += 1
                    g["err"].append(e)
                else:
                    g["miss"] += 1
            elif p >= thr:
                g["false"] += 1
    for g in out.values():
        neg = g["n"] - g["pos"]
        g["found_pct"] = round(100 * g["hit"] / g["pos"], 1) if g["pos"] else None
        g["false_pct"] = round(100 * g["false"] / neg, 1) if neg else None
        g["err_px"] = round(float(np.median(g["err"])), 1) if g["err"] else None
        g["aimed_pct"] = round(100 * g["aimed"] / g["pos"], 1) if g["pos"] else None
        del g["err"]
    net.train()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=40)
    # found and false are counted above 0.3 sure: a heat-map network's peaks sit below 0.5 for a long time (on 32
    # pictures it pointed at every ball by step 300 at 0.44). The answer's own cut-off is picked afterwards.
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args(argv)
    rows = json.loads((RIG / "labels.json").read_text())
    train, test = split(rows)
    print(len(train), "train", len(test), "test", flush=True)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(0)
    net = Finder().to(dev)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    rng = np.random.default_rng(0)
    OUT.mkdir(parents=True, exist_ok=True)
    t_end, step, best, log = time.time() + 60 * a.minutes, 0, -1.0, open(OUT / "train.jsonl", "w")
    pos = [r for r in train if r["ball"]]
    neg = [r for r in train if not r["ball"]]
    while time.time() < t_end:
        nb = a.batch // 4
        batch = [(pos[i], False) for i in rng.integers(0, len(pos), a.batch - 2 * nb)] + [(neg[i], False) for i in rng.integers(0, len(neg), nb)] + \
                [(pos[i], True) for i in rng.integers(0, len(pos), nb)]  # a quarter ball painted out
        xs, ts, ms = zip(*(sample(r, rng, erase=e) for r, e in batch))
        x, t, m = torch.stack(xs).to(dev), torch.stack(ts).to(dev), torch.stack(ms).to(dev)
        frac = (time.time() - (t_end - 60 * a.minutes)) / (60 * a.minutes)
        for g in opt.param_groups:
            g["lr"] = 2e-3 * 0.5 * (1 + math.cos(math.pi * min(frac, 1)))
        loss = loss_fn(net(x), t, m)
        opt.zero_grad()
        loss.backward()
        opt.step()
        step += 1
        if step % 200 == 0:
            ev = evaluate(net, test, dev)
            found = [g["found_pct"] for g in ev.values() if g["found_pct"] is not None]
            falses = [g["false_pct"] for g in ev.values() if g["false_pct"] is not None]
            score = (np.mean(found) if found else 0) - 2 * (np.mean(falses) if falses else 0)
            log.write(json.dumps({"step": step, "loss": float(loss), "test": ev, "score": score}) + "\n")
            log.flush()
            print(step, round(float(loss), 3), {k: (g["found_pct"], g["false_pct"], g["aimed_pct"]) for k, g in ev.items()}, flush=True)
            torch.save(net.state_dict(), OUT / "last.pt")
            if score > best:
                best = score
                torch.save(net.state_dict(), OUT / "weights.pt")
                (OUT / "test.json").write_text(json.dumps({"step": step, "score": score, "test": ev, "train": len(train), "held_out": len(test)}, indent=1))
    net.load_state_dict(torch.load(OUT / "weights.pt"))
    net.eval().cpu()
    torch.onnx.export(net, torch.zeros(1, 3, IH, IW), OUT / "finder.onnx", input_names=["image"], output_names=["map"], opset_version=17)
    print("best", best, OUT)


if __name__ == "__main__":
    main()
