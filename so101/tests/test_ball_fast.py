"""The fast orange finder (hw/ball_fast.py) on synthetic frames: an orange
ball on a darker wooden table, beside an orange bar like the arm's parts."""

import cv2
import numpy as np

from hw.ball_fast import OrangeFinder

BALL = (60, 140, 235)  # BGR: Lab b ~170, the ball's
TABLE = (40, 70, 110)  # Lab b ~150, the wood's
ARM = (50, 130, 230)  # the arm's printed orange


def scene(u=701.3, v=654.6, r=22.0, arm=True):
    """Full-resolution frame, then halved as cv2.IMREAD_REDUCED_COLOR_2 decodes it."""
    img = np.full((720, 1280, 3), 25, np.uint8)
    img[500:, :] = TABLE
    if arm:
        cv2.rectangle(img, (520, 380), (640, 440), ARM, -1)  # a big orange bar, not round
    # Drawn at 16x sub-pixel precision so the true centre is (u, v).
    cv2.circle(img, (round(u * 16), round(v * 16)), round(r * 16), BALL, -1, cv2.LINE_AA, shift=4)
    return cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)


def test_search_finds_the_ball_not_the_arm():
    z = OrangeFinder(0.5).search(scene())
    assert z is not None
    assert np.hypot(z[0] - 701.3, z[1] - 654.6) < 1.0
    assert abs(z[2] - 22) < 2


def test_search_ignores_the_arm_alone():
    img = scene()
    img[:] = scene(arm=True)[:]
    cv2.circle(img, (350, 327), 15, TABLE, -1)  # paint the ball out
    assert OrangeFinder(0.5).search(img) is None


def test_window_centres_sub_pixel():
    f = OrangeFinder(0.5)
    for u, v in ((701.3, 654.6), (420.8, 610.2), (900.5, 560.7)):
        z = f.window(scene(u, v), (u + 6, v - 5), 22.0)  # a prediction a few px off
        assert z is not None and np.hypot(z[0] - u, z[1] - v) < 0.5, (u, v, z)


def test_window_refuses_a_blob_merged_with_the_table():
    img = scene()
    # The table turned ball-coloured around the ball: one huge blob.
    img[250:, 250:450] = BALL
    assert OrangeFinder(0.5).window(img, (701.3, 654.6), 22.0) is None


def test_window_ignores_the_table_when_something_blue_is_beside_the_ball():
    """A blue screwdriver in the window used to pull Otsu's bar down until the table joined the ball."""
    img = scene()
    cv2.rectangle(img, (365, 330), (420, 345), (160, 60, 20), -1)  # blue, BGR, beside the ball (half res)
    z = OrangeFinder(0.5).window(img, (701.3, 654.6), 22.0)
    assert z is not None and np.hypot(z[0] - 701.3, z[1] - 654.6) < 0.5


def test_window_reports_nothing_rather_than_a_stray_blob():
    img = scene()
    cv2.circle(img, (350, 327), 15, TABLE, -1)  # the ball gone; only the arm's bar far away
    assert OrangeFinder(0.5).window(img, (701.3, 654.6), 22.0) is None
