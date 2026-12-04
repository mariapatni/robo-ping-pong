"""The streaming client against the fake controller (fr3/comms/fake_controller.py): no arm needed."""

import time

import pytest

from fr3.comms import client as C
from fr3.comms import fake_controller as fc
from fr3.comms.probe import GapClient, sweep

POSE = [45.01, -1.07, -78.98, -106.11, -25.0, 0.0]


@pytest.fixture
def box():
    f = fc.FakeController(ephemeral=True).start()
    f.arm.q, f.arm.cmd, f.arm.last, f.arm.mode = list(POSE), list(POSE), list(POSE), 0
    yield f
    f.close()


def run(box, gap, resync_after):
    lo = [q - 0.5 for q in POSE]
    hi = [q + 0.5 for q in POSE]
    lo[5], hi[5] = -3.5, 3.5
    cfg = C.Config(transport="udp", legacy_start=True, track_deg=4.0, resync_after=resync_after,
                   limits=C.Limits(lo=tuple(lo), hi=tuple(hi), vel=10.0, acc=100.0))
    c = GapClient("127.0.0.1", ports=box.ports, dry_run=False, confirm=C.CONFIRM, cfg=cfg)
    c.connect().start()
    t0 = time.perf_counter()
    try:
        while (t := time.perf_counter() - t0) < 4.0 and not c.fault:
            if gap and t > 2.0 and not c.quiet_until:   # mid-descent: a 2 deg jump
                c.quiet_until = time.perf_counter() + gap        # every point lost for `gap` s
            c.set_target(POSE[:5] + [sweep(t, 3.0, 2.0)])
            time.sleep(0.002)
    except C.CommsError:
        pass
    finally:
        fault = c.fault
        c.stop()
    return fault, c


def test_a_normal_sweep_never_resyncs(box):
    fault, c = run(box, gap=0.0, resync_after=0.05)
    assert fault in ("", "stopped") and c.resyncs == 0


def test_after_a_lost_second_the_arm_does_not_lunge(box):
    fault, c = run(box, gap=1.0, resync_after=0.05)
    assert fault in ("", "stopped"), fault
    assert c.resyncs >= 1 and c.dropped > 100


def test_without_resync_a_lost_second_jumps(box):
    """The fake faults on a point that would need more than 180 deg/s; so might a real box."""
    fault, c = run(box, gap=1.0, resync_after=0.0)
    assert "fault 1-28" in fault
