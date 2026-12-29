"""Our tagged paddle in Ethan's simulation (hw/ethan_bridge.py): where its face
sits on the wrist-roll link, its mass, and that his home pose still puts it
level at his home point. Skipped without his clone next to this repo."""

import numpy as np
import pytest

eb = pytest.importorskip("hw.ethan_bridge", exc_type=ImportError)


@pytest.fixture
def swapped():
    eb.use_paddle()
    yield
    eb.use_paddle(False)


def _home(model):
    import mujoco
    from robo_ping_pong.control import JointController

    c = JointController(model)
    d = mujoco.MjData(model)
    d.qpos[c.kin.qids] = c.home_q
    mujoco.mj_forward(model, d)
    link, site = model.body("paddle_mount").id, model.site("paddle_center").id
    local = d.xmat[link].reshape(3, 3).T @ (d.site_xpos[site] - d.xpos[link])
    return c, d, link, site, local


def test_tagged_paddle_sits_as_ours_does(swapped):
    from robo_ping_pong.physics import load_model
    from sim.paddle import tagged_paddle

    p = tagged_paddle()
    model = load_model()
    c, d, link, site, local = _home(model)
    # The face centre: axis_offset off the roll axis, blade_centre_x down it.
    assert np.allclose(local, [p.axis_offset, 0.0, -p.blade_centre_x], atol=1e-6)
    assert model.body_mass[link] == pytest.approx(p.plastic_mass, rel=1e-4)
    face = model.geom("paddle_face")
    assert face.size[0] == pytest.approx(p.blade_diameter / 2)
    # His IK still finds a level face at his home point.
    assert np.allclose(d.site_xpos[site], c.home, atol=1e-3)
    assert d.site_xmat[site].reshape(3, 3)[2, 2] > 0.999


def test_his_own_paddle_comes_back():
    from robo_ping_pong.physics import load_model

    eb.use_paddle()
    eb.use_paddle(False)
    _, _, link, _, local = _home(load_model())
    assert np.allclose(local, [0.015, 0.0, -0.068], atol=1e-6)
