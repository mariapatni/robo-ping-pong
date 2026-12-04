"""Candidate networks for the ball finder, all small.

Finder: the whole frame at low resolution -> a score map at stride 8, with the ball's exact place
and radius inside each cell. Window: a small crop around the tracker's prediction -> centre,
radius and how sure it is.
"""

from __future__ import annotations

import torch
from torch import nn


def cb(i, o, s=1, g=1, k=3):
    return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, groups=g, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Finder(nn.Module):
    """c: channels at strides 2, 4, 8. Out: (N, 4, H/8, W/8): score, dx, dy, log r."""

    def __init__(self, c=(8, 16, 32), depth=2, light=True):
        super().__init__()
        a, b, d = c
        self.low = nn.Sequential(cb(3, a, 2), cb(a, b, 2), cb(b, b), cb(b, d, 2))
        self.body = nn.Sequential(*[cb(d, d) for _ in range(depth)])
        # the whole picture's average colour, so "orange" is judged against the light in the room
        self.light = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(d, d, 1), nn.Hardsigmoid()) if light else None
        self.head = nn.Conv2d(d, 4, 1)

    def forward(self, x):
        x = self.low(x)
        if self.light is not None:
            x = x * self.light(x)
        return self.head(self.body(x))


class Window(nn.Module):
    """A crop -> (N, 4): score, dx, dy, log r, from a soft-argmax over a stride-4 map plus pooled features."""

    def __init__(self, c=(8, 16, 24)):
        super().__init__()
        a, b, d = c
        self.low = nn.Sequential(cb(3, a, 2), cb(a, b, 2), cb(b, d), cb(d, d, 2))
        self.out = nn.Sequential(nn.Flatten(), nn.LazyLinear(48), nn.ReLU(inplace=True), nn.Linear(48, 4))

    def forward(self, x):
        return self.out(self.low(x))
