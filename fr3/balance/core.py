"""The balance policy, as it runs on the arm. Needs numpy only.

Training publishes a frozen copy of this file as fr3/policies/<id>/deploy.py next to its weights, and
the sim task (fr3/balance/env.py) uses this very code, so there is one way to see and one way to act.

Beats. The policy runs once every `beat` seconds. What it decides from the look at beat k is used from
beat k+1, never earlier. However long the thinking takes, the arm hears from it exactly on the beat,
as long as it fits inside one. Whoever runs it (fr3/dash/world.py) keeps the beat; this file does not
look at a clock.

Frame. x and y lie in the paddle's face, centre at 0: x is to the side, y is away from the arm.
"Tilt +x" means tilted so that the ball rolls towards +x.
"""

from pathlib import Path

import numpy as np

HIST = 8  # looks and answers it remembers
TILT = np.radians(6.0)  # the most it may tilt the paddle, each way
SPAN = 0.08  # m, about the blade's radius: positions are divided by this
AVG_S = 2.0  # s, how slow the running average of the ball's place is
LOST_S = 0.35  # s without seeing the ball (and at least two beats): go level and wait
START_S = 2.0  # s, the shortest glide to the home pose
START_SPEED = np.radians(25.0)
N_IN, N_OUT = HIST * 4 + 4, 2
DELAY_SPAN = 0.3  # s, the arm delay is divided by this
DELAY_IF_UNKNOWN = 0.28  # s, told to a policy that is told the delay, until it is measured


def n_in(hist: int = HIST, tell: bool = False) -> int:
    return hist * 4 + 4 + bool(tell)


class Senses:
    """Turns looks at the ball into the network's inputs."""

    def __init__(self, beat: float, hist: int = HIST, tell: bool = False):
        self.beat, self.tell = float(beat), bool(tell)
        self.balls, self.told = np.zeros((hist, 2)), np.zeros((hist, 2))
        self.avg, self.first = np.zeros(2), True

    def look(self, xy, tilt, delay=None) -> np.ndarray:
        """xy: where the ball was seen (m, face frame). tilt: how the paddle is tilted now (rad).
        delay: the arm's delay (s), given to the network if it was trained to be told."""
        p = np.clip(np.asarray(xy, float) / SPAN, -1.5, 1.5)
        if self.first:
            self.balls[:], self.first = p, False
        self.balls = np.vstack([p, self.balls[:-1]])
        self.avg += min(1.0, self.beat / AVG_S) * (p - self.avg)
        return np.concatenate([self.balls.ravel(), self.told.ravel(), np.asarray(tilt) / TILT, self.avg,
                               [(DELAY_IF_UNKNOWN if delay is None else delay) / DELAY_SPAN] if self.tell else []])

    def say(self, a):
        self.told = np.vstack([a, self.told[:-1]])


class Net:
    """The network: two hidden layers of tanh."""

    def __init__(self, layers, hist: int = HIST, tell: bool = False):
        self.layers, self.hist, self.tell = layers, hist, tell  # [(W, b), ...]

    def __call__(self, x):
        for W, b in self.layers[:-1]:
            x = np.tanh(W @ x + b)
        W, b = self.layers[-1]
        return np.clip(W @ x + b, -1.0, 1.0)


class Geometry:
    """Where the paddle's face is, from the joint angles."""

    def __init__(self, a, d, alpha, face):
        self.a, self.d, self.ca, self.sa = np.asarray(a), np.asarray(d), np.cos(alpha), np.sin(alpha)
        self.face = np.asarray(face)  # face frame in the flange frame

    def face_T(self, q) -> np.ndarray:
        T = np.eye(4)
        for i in range(6):
            c, s = np.cos(q[i]), np.sin(q[i])
            T = T @ np.array([[c, -s * self.ca[i], s * self.sa[i], self.a[i] * c],
                              [s, c * self.ca[i], -c * self.sa[i], self.a[i] * s],
                              [0, self.sa[i], self.ca[i], self.d[i]], [0, 0, 0, 1.0]])
        return T @ self.face

    def on_face(self, ball, q) -> np.ndarray:
        """The ball (base frame, m) in the face frame: x, y, height of its centre."""
        T = self.face_T(q)
        return T[:3, :3].T @ (np.asarray(ball, float) - T[:3, 3])


def tilt_of(q, home) -> np.ndarray:
    return np.array([q[5] - home[5], -(q[3] - home[3])])


def joints_for(tilt, home) -> np.ndarray:
    """Only the two wrist joints ever move: j4 nods the paddle, j6 rolls it."""
    q = np.array(home, float)
    q[5] += tilt[0]
    q[3] -= tilt[1]
    return q


class Balance:
    """act(obs) -> six joint targets, once per beat."""

    def __init__(self, net, geometry, beat: float, radius: float, home=None):
        self.net, self.geo, self.beat, self.radius = net, geometry, float(beat), float(radius)
        self.senses, self.t0 = None, 0.0
        # its own home, if it was trained with one (Balance 3: the racket is bolted on turned, so j6 is +90 deg there)
        self.home = None if home is None else np.asarray(home, float)

    def _home(self, obs):
        return self.home if self.home is not None else np.asarray(obs["home"], float)

    def reset(self, obs):
        self.start, self.t0 = np.array(obs["q"], float), float(obs["t"])
        self.T = max(START_S, 2 * float(np.abs(self.start - self._home(obs)).max()) / START_SPEED)
        self.senses, self.seen, self.xy = self._senses(), -np.inf, None

    def _senses(self):
        return Senses(self.beat, self.net.hist, self.net.tell)

    def act(self, obs):
        t, home = float(obs["t"]), self._home(obs)
        s = min(1.0, (t - self.t0) / self.T)
        if s < 1.0:  # first glide home, then wait for a ball
            return self.start + (home - self.start) * (3 * s ** 2 - 2 * s ** 3)
        ball = obs.get("ball")
        if ball is not None and np.isfinite(ball).all():
            p = self.geo.on_face(ball, obs["q"])
            if np.hypot(p[0], p[1]) < self.radius + 0.02 and -0.02 < p[2] < 0.10:
                self.xy, self.seen = p[:2], t
        if t - self.seen > max(LOST_S, 2.5 * self.beat):  # no ball on the paddle: level, and forget the last one
            self.senses = self._senses()
            return joints_for(np.zeros(2), home)
        a = self.net(self.senses.look(self.xy, tilt_of(obs["q"], home), obs.get("arm_delay")))
        self.senses.say(a)
        return joints_for(a * TILT, home)


def make():
    w = np.load(Path(__file__).with_name("weights.npz"))
    n = sum(k.startswith("W") for k in w.files)
    net = Net([(w[f"W{i}"], w[f"b{i}"]) for i in range(n)],
              int(w["hist"]) if "hist" in w.files else HIST, bool(w["tell"]) if "tell" in w.files else False)
    return Balance(net, Geometry(w["dh_a"], w["dh_d"], w["dh_alpha"], w["face"]), float(w["beat"]), float(w["radius"]),
                   w["home"] if "home" in w.files else None)
