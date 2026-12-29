"""Pass marks for the camera tests, each tied to what the sim or policy assumes.

Every mark names the line it comes from, so if the sim changes the test can be re-pointed. Values the sim
holds in code are read from it (fr3.balance.env.World), not copied, when that import works.
"""

from __future__ import annotations

from dataclasses import dataclass

try:  # the sim's own numbers, so a change there moves the marks too
    from fr3.balance.env import LATE, World
    _W, _L = World(), LATE
    CAM_AGE_TRAIN = tuple(_W.cam_delay)      # s
    CAM_AGE_TEST = tuple(_L.cam_delay)       # s
    OFFSET_M, NOISE_M = _W.offset, _W.noise  # m
    MISS_TRAIN, MISS_TEST = _W.miss, _L.miss
except Exception:  # noqa: BLE001 - the tests still run without MuJoCo
    CAM_AGE_TRAIN, CAM_AGE_TEST = (0.010, 0.050), (0.020, 0.080)
    OFFSET_M, NOISE_M = 0.005, 0.001
    MISS_TRAIN, MISS_TEST = 0.02, 0.05

BEATS_S = (0.050, 0.100, 0.200)
BALL_D_M = 0.040            # ping pong ball
V_BALANCE = 0.30            # m/s: twice the speed the reward already punishes hard (env.py:224, v / 0.15)
V_KEEPUP = 3.0              # m/s: a bounce, for later keep-up work (information only)
TILT_ACC = 0.6 * 9.81 * 0.1045  # m/s^2: hollow ball rolling down the paddle at its 6 deg limit (core.py:20)
POLICY_THINK_WORST_S = 0.009    # fr3/results/network/fr3-balance-think.json, 50 ms beat, slowest answer
FINDER_S = 0.0017               # fr3/results/policy/fr3-ball-net-speed.json, whole frame, one CPU core
CARD_FPS = 80.0                 # RULES.md:63 example card, "Cameras 80 fps"
CAL_PX, CAL_MM = 2.0, 5.0       # RULES.md:191 calibration pass mark
MISS_STOP = 3                   # fr3/balance/beats.py:15: three missed beats in a row stop a run


@dataclass(frozen=True)
class Mark:
    what: str
    limit: float
    unit: str
    source: str

    def row(self, value, ok) -> dict:
        ok = None if ok is None else bool(ok)
        return {"what": self.what, "value": None if value is None else round(float(value), 4), "limit": round(float(self.limit), 4),
                "unit": self.unit, "pass": ok, "source": self.source}


SRC = {
    "age_train": "fr3/balance/env.py:29 cam_delay (0.010, 0.050) s; NEXT.md:31",
    "age_test": "fr3/balance/env.py:55 LATE cam_delay (0.020, 0.080) s; NEXT.md:31",
    "miss": "fr3/balance/env.py:35 miss 0.02 (LATE 0.05, env.py:55); NEXT.md:32",
    "offset": "fr3/balance/env.py:33 offset 0.005 m, drawn once per try, x and y only (env.py:134)",
    "noise": "fr3/balance/env.py:34 noise 0.001 m one sigma per look (env.py:174)",
    "beat": "fr3/balance/beats.py:1-6 answer used on the next beat; NEXT.md:65 50 ms main beat",
    "card_fps": "fr3/RULES.md:63 'Cameras 80 fps'",
    "think": "fr3/results/network/fr3-balance-think.json 9.0 ms slowest at 50 ms",
    "finder": "fr3/results/policy/fr3-ball-net-speed.json 0.4-1.7 ms whole frame",
    "stop": "fr3/balance/beats.py:15 MISS_STOP = 3 beats of 50 ms: no new picture that long is as bad as a stopped run",
    "cal": "fr3/RULES.md:191 under 2 px and under 5 mm on held-out views",
}
