"""A tiny chart drawer on Pillow (the project's Python has no matplotlib). Cream paper, green ink."""

from __future__ import annotations

from math import ceil, floor, log10
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PAPER, INK, GRID, MUTED = "#f6f0e2", "#173f2e", "#e2dac6", "#5f7568"
COLORS = ["#00704c", "#c97a18", "#3a6fc0", "#a8406e"]  # fixed order; every line is labelled too
K = 2  # supersample
FONTS = ["/System/Library/Fonts/HelveticaNeue.ttc", "/System/Library/Fonts/Helvetica.ttc",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]


def font(size, bold=False):
    for f in FONTS:
        if Path(f).exists():
            return ImageFont.truetype(f, int(size * K), index=1 if bold and f.endswith("ttc") else 0)
    return ImageFont.load_default(int(size * K))


def nice(lo, hi, n=5):
    span = hi - lo or 1
    raw = span / n
    m = 10 ** floor(log10(raw))
    step = next(s * m for s in (1, 2, 2.5, 5, 10) if s * m >= raw)
    v, out = ceil(lo / step - 1e-9) * step, []
    while v <= hi + 1e-9 * span:
        out.append(round(v, 10))
        v += step
    return out


def fmt(v):
    return f"{v:g}"


class Chart:
    def __init__(self, title, sub="", xlabel="", ylabel="", w=1000, h=620, x=(0, 1), y=(0, 1), xlog=False,
                 left=84, right=170, xticks=None, yticks=None, note=""):
        self.im = Image.new("RGB", (w * K, h * K), PAPER)
        self.d = ImageDraw.Draw(self.im)
        self.w, self.h, self.xlog, self.xr, self.yr = w, h, xlog, x, y
        self.box = (left, 104, w - right, h - 84)
        self.text(28, 22, title, 21, bold=True)
        self.text(28, 52, sub, 13.5, color=MUTED)
        self.text(28, 82, ylabel, 13, color=INK)
        L, T, R, B = self.box
        self.text((L + R) / 2, B + 28, xlabel, 13, anchor="ma")
        if note:
            self.text(28, h - 26, note, 11.5, color=MUTED)
        for v in yticks if yticks is not None else nice(*y):
            yy = self.py(v)
            self.line([(L, yy), (R, yy)], GRID, 1)
            self.text(L - 10, yy, fmt(v), 12.5, anchor="rm", color=MUTED)
        for v in (xticks if xticks is not None else nice(*x)):
            xx = self.px(v)
            self.line([(xx, B), (xx, B + 5)], INK, 1)
            self.text(xx, B + 9, fmt(v), 12.5, anchor="ma", color=MUTED)
        self.line([(L, B), (R, B)], INK, 1)

    def px(self, v):
        lo, hi = self.xr
        u = (log10(v) - log10(lo)) / (log10(hi) - log10(lo)) if self.xlog else (v - lo) / (hi - lo)
        return self.box[0] + u * (self.box[2] - self.box[0])

    def py(self, v):
        lo, hi = self.yr
        return self.box[3] - (v - lo) / (hi - lo) * (self.box[3] - self.box[1])

    def text(self, x, y, s, size=13, bold=False, anchor="la", color=INK):
        self.d.text((x * K, y * K), s, font=font(size, bold), fill=color, anchor=anchor)

    def line(self, pts, color, width=2):
        self.d.line([(a * K, b * K) for a, b in pts], fill=color, width=max(1, int(width * K)), joint="curve")

    def plot(self, xs, ys, color, label=None, width=2, dots=False, dash=False, dy=0):
        lo, hi = sorted(self.yr)
        pts = [(self.px(a), self.py(min(max(b, lo), hi))) for a, b in zip(xs, ys) if b is not None and b == b]
        if dash:
            for p, q in zip(pts[:-1], pts[1:]):
                n = max(1, int(((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2) ** 0.5 / 5))
                for i in range(0, n, 2):
                    a, b = i / n, min(1, (i + 1) / n)
                    self.line([(p[0] + a * (q[0] - p[0]), p[1] + a * (q[1] - p[1])),
                               (p[0] + b * (q[0] - p[0]), p[1] + b * (q[1] - p[1]))], color, width)
        elif len(pts) > 1:
            self.line(pts, color, width)
        if dots:
            for p in pts:
                self.dot(*p, color)
        if label and pts:
            self.text(pts[-1][0] + 10, pts[-1][1] + dy, label, 13, anchor="lm")

    def dot(self, x, y, color, r=4.5):
        for rr, c in ((r + 1.5, PAPER), (r, color)):
            self.d.ellipse([(x - rr) * K, (y - rr) * K, (x + rr) * K, (y + rr) * K], fill=c)

    def hline(self, y, label, color=MUTED):
        yy = self.py(y)
        self.plot([self.xr[0], self.xr[1]], [y, y], color, width=1, dash=True)
        self.text(self.box[2] - 6, yy - 10, label, 12, anchor="rm", color=MUTED)

    def legend(self, items, x=None, y=None):
        x = x or self.box[0] + 14
        y = y or self.box[1] + 12
        for label, color in items:
            self.dot(x, y, color)
            self.text(x + 12, y, label, 13, anchor="lm")
            y += 20

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.im.resize((int(self.w * 1.5), int(self.h * 1.5)), Image.LANCZOS).save(path, optimize=True)
        print(f"wrote {path}")


def rows(path, title, sub, labels, series, xlabel, xmax=None, note="", unit="", w=1000, left=230, xticks=None):
    """Dot rows on one axis. series: [(name, color, values)], one value per label."""
    from math import isfinite
    vals = [v for _, _, vs in series for v in vs if v is not None and isfinite(v)]
    xmax = xmax or max(vals) * 1.08
    step = 46 if len(series) <= 3 else 54
    h = 200 + step * len(labels)
    c = Chart(title, sub, xlabel, "", w=w, h=h, x=(0, xmax), y=(0, 1), yticks=[], left=left, right=60, note=note,
              xticks=xticks)
    L, T, R, B = c.box
    x = L
    for name, color, _ in series:
        c.dot(x, T - 12, color)
        c.text(x + 11, T - 12, name, 13, anchor="lm")
        x += 34 + c.d.textlength(name, font=font(13)) / K
    for i, lab in enumerate(labels):
        y = T + (i + 0.55) * (B - T) / len(labels)
        c.line([(L, y), (R, y)], GRID, 1)
        c.text(L - 14, y, lab, 13, anchor="rm")
        for name, color, vs in series:
            if vs[i] is not None and isfinite(vs[i]):
                c.dot(c.px(min(vs[i], xmax)), y, color, 5.5)
    c.save(path)
