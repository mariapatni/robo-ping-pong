"""Turn to face the camera and wave. Scripted: nothing was trained.

It does use the calibration: the camera's place in the base frame decides
which way it turns.
"""

import numpy as np

TURN_S = 3.0
WAVE = np.radians(22)
TURN_MAX = np.radians(50)  # never swing round further than this from home


def ease(s):
    s = min(max(s, 0.0), 1.0)
    return 3 * s ** 2 - 2 * s ** 3


class Wave:
    def reset(self, obs):
        self.start, self.t0 = obs["q"].copy(), obs["t"]
        self.pose = obs["home"].copy()
        cam = obs["camera"]
        if cam is not None:
            # Where the hand points at home, against where the camera is.
            turn = np.arctan2(cam[1], cam[0]) - np.arctan2(obs["tool"][1], obs["tool"][0])
            turn = (turn + np.pi) % (2 * np.pi) - np.pi
            self.pose[0] = obs["home"][0] + np.clip(turn, -TURN_MAX, TURN_MAX)

    def act(self, obs):
        t = obs["t"] - self.t0
        q = self.start + (self.pose - self.start) * ease(t / TURN_S)
        if t > TURN_S:
            w = ease((t - TURN_S) / 1.0) * np.sin(2 * np.pi * 0.5 * (t - TURN_S))
            q = q.copy()
            q[4] += WAVE * w
        return q


def make():
    return Wave()
