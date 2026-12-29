"""Go to the home pose slowly, and stay there. Scripted: nothing was trained."""

import numpy as np

SPEED = np.radians(25)  # rad/s


class HomeHold:
    def reset(self, obs):
        self.start = obs["q"].copy()
        self.t0 = obs["t"]
        # Every joint starts and stops together, as slowly as the longest one needs.
        self.T = max(1.0, 2 * float(np.abs(obs["home"] - self.start).max()) / SPEED)

    def act(self, obs):
        s = min(1.0, (obs["t"] - self.t0) / self.T)
        return self.start + (obs["home"] - self.start) * (3 * s ** 2 - 2 * s ** 3)


def make():
    return HomeHold()
