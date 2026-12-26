import cv2
import numpy as np

from tad.classic.motion import camera_displacement, camera_motion
from tad.data import shake

SHAPE = (158, 238)


def groups():
    rng = np.random.default_rng(0)
    motions = {}
    for i in range(90):
        v = rng.normal(0.02 * i, 0.05, (30, 2))
        motions[f"c{i:02d}"] = np.c_[v, 1.5 * np.linalg.norm(v, axis=1)]
    motions["c00"][:25] = np.nan  # too few measured frames
    return shake.thirds(motions)


def texture():
    noise = np.random.default_rng(1).integers(0, 256, SHAPE, np.uint8)
    return cv2.normalize(cv2.GaussianBlur(noise, (0, 0), 2), None, 0, 255, cv2.NORM_MINMAX)


def test_longest_run():
    m = np.ones((20, 3))
    m[[4, 15]] = np.nan
    assert len(shake.runs(m)) == 10
    assert len(shake.runs(np.full((5, 3), np.nan))) == 0


def test_thirds_are_ordered_and_skip_short_runs():
    g = groups()
    assert g["low"][0] < g["medium"][0] < g["high"][0]
    assert sum(len(v[1]) for v in g.values()) == 89


def test_velocity_has_the_requested_speed_and_is_repeatable():
    g = groups()["high"]
    v = shake.velocity(g, 200, "ped1/test/Test001/high/0")
    assert v.shape == (199, 2)
    assert np.isclose(np.median(np.linalg.norm(v, axis=1)), g[0])
    assert np.linalg.norm(v, axis=1).max() <= g[2] + 1e-9
    assert np.array_equal(v, shake.velocity(g, 200, "ped1/test/Test001/high/0"))
    assert not np.array_equal(v, shake.velocity(g, 200, "ped1/test/Test001/high/1"))


def test_window_stays_inside_and_starts_in_the_centre():
    h, w = SHAPE
    for level, g in groups().items():
        p = shake.window_path(shake.velocity(g, 200, level), SHAPE)
        assert p.min() >= 0
        last = p + [round(shake.WINDOW * w) - 1, round(shake.WINDOW * h) - 1]  # last pixel that is read
        assert (last <= [w - 1, h - 1]).all()
        assert np.allclose(p[0], [(w - round(shake.WINDOW * w)) / 2, (h - round(shake.WINDOW * h)) / 2])


def test_reflection_keeps_the_length_of_the_steps_inside():
    x = np.cumsum(np.full(50, 0.7))
    y = shake.reflect(x, 5.0)
    assert np.abs(y).max() <= 5
    steps = np.abs(np.diff(y))
    assert (steps <= 0.7 + 1e-9).all() and np.isclose(steps, 0.7).mean() > 0.8


def test_crop_at_whole_pixels_copies_the_image():
    image = texture()
    out = shake.crop(image, (20, 10))
    assert np.array_equal(out, image[10:10 + out.shape[0], 20:20 + out.shape[1]])


def test_whole_pixels_copy_the_image_and_stay_inside():
    image = texture()
    path = shake.whole_pixels(shake.window_path(shake.velocity(groups()["high"], 200, "whole"), SHAPE))
    for x, y in path.astype(int):
        out = shake.crop(image, (x, y))
        assert out.shape == (126, 190) and np.array_equal(out, image[y:y + 126, x:x + 190])
    assert np.array_equal(shake.whole_pixels(shake.still_path(3, SHAPE)), [[24, 16]] * 3)


def test_measured_camera_motion_is_the_opposite_of_the_window():
    image = texture()
    a, b = shake.crop(image, (20.25, 12.25)), shake.crop(image, (22.0, 11.5))
    h, _ = camera_motion(a, b)
    d = camera_displacement(h, a.shape).reshape(-1, 2).mean(0)
    assert np.allclose(d, [-1.75, 0.75], atol=0.05)


def test_control_does_not_move():
    p = shake.still_path(10, SHAPE)
    assert (p == p[0]).all() and (p[0] % 1 == shake.CONTROL).all()
