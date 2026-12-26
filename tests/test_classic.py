import cv2
import numpy as np
import pytest

from tad.classic.color import color_signals
from tad.classic.motion import motion_signals
from tad.classic.regions import over_regions
from tad.data.frames import folder_clips, load_frames

H, W = 256, 448


def texture(h, w, seed=0):
    """Smooth random pattern, with enough corners for tracking."""
    noise = np.random.default_rng(seed).integers(0, 256, (h, w, 3)).astype(np.float32)
    img = cv2.GaussianBlur(noise, (0, 0), 3)
    return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def translation(n=6, dx=5, dy=2):
    big = texture(H + 100 + n * abs(dy), W + 100 + n * abs(dx))
    return np.stack([big[50 + dy * t:50 + dy * t + H, 50 + dx * t:50 + dx * t + W] for t in range(n)])


def with_object(n=6):
    """Moving background and an object in region (1, 2) that moves the other way."""
    frames, patch = translation(n).copy(), texture(50, 60, seed=1)
    for t in range(n):
        x = 240 + 6 * t
        frames[t, 70:120, x:x + 60] = patch
    return frames


def test_translation_leaves_no_residual_flow():
    s = motion_signals(translation())
    speed = np.hypot(5, 2)
    assert np.isnan(s["flow"][0]).all()
    assert s["flow"][1:].mean() == pytest.approx(speed, rel=0.1)
    assert s["global_motion"][1:] == pytest.approx(np.full((5, 1), speed), rel=0.02)
    assert np.nanmax(s["residual"][1:]) < 0.1


def test_object_stands_out_in_its_region():
    s = motion_signals(with_object())["residual"][1:].mean(axis=0)
    assert s.argmax() == 1 * 4 + 2
    assert s.max() > 5 * np.median(s)
    # the camera motion follows the background, not the object
    assert motion_signals(with_object())["global_motion"][1:].mean() == pytest.approx(np.hypot(5, 2), rel=0.05)


def test_flow_predicts_constant_motion_but_not_a_new_object():
    frames = translation(8).copy()
    s = motion_signals(frames)
    assert np.isnan(s["flow_prediction"][:2]).all()
    assert s["flow_prediction"][2:].mean() < 0.3 * s["frame_diff"][2:].mean()
    frames[5:, 140:180, 20:80] = texture(40, 60, seed=2)
    s = over_regions(motion_signals(frames)["flow_prediction"], "max")
    # the flow between a frame without the object and one with it is wrong, so the error lasts two frames
    assert s[5] > 5 * s[4] and s[6] > 5 * s[4] and s[7] < 0.5 * s[6]


def test_color_change_peaks_at_its_frame_and_region():
    frames = np.stack([texture(H, W)] * 12)
    frames[8:, :64, :112] = (0, 0, 255)
    for name, s in color_signals(frames).items():
        first = 6 if name.endswith("dev") else 1
        assert np.isnan(s[:first]).all() and np.isfinite(s[first:]).all()
        assert np.nanargmax(over_regions(s, "max")) == 8, name
        if "grid" in name:
            assert np.nanargmax(s[8]) == 0


@pytest.mark.parametrize("signals", [motion_signals, color_signals])
def test_scores_do_not_use_the_future(signals):
    a = with_object(10)
    b = a.copy()
    b[8:] = texture(H, W, seed=3)
    x, y = signals(a), signals(b)
    for name in x:
        assert np.array_equal(x[name][:8], y[name][:8], equal_nan=True), name
        assert not np.array_equal(x[name][8:], y[name][8:], equal_nan=True), name


def test_no_homography_means_no_score():
    s = motion_signals(np.full((3, H, W, 3), 90, np.uint8))
    for name in ("global_motion", "residual"):
        assert np.isnan(s[name]).all()
    assert (s["frame_diff"][1:] == 0).all()


def test_any_folder_of_images(tmp_path):
    for i, f in enumerate(translation(4)):
        cv2.imwrite(str(tmp_path / f"img_{i:03d}.png"), f)
    assert len(load_frames(tmp_path)) == 4 and len(load_frames(tmp_path, 3)) == 3
    with pytest.raises(ValueError):
        load_frames(tmp_path, 5)


def test_folder_layouts(tmp_path):
    f = translation(3)
    for sub in ("a", "b/images"):
        (tmp_path / "clips" / sub).mkdir(parents=True)
        for i, x in enumerate(f):
            cv2.imwrite(str(tmp_path / "clips" / sub / f"{i:03d}.tif"), x)
    (tmp_path / "clips" / "notes").mkdir()
    root, clips = folder_clips(tmp_path / "clips")
    assert [(c.name, c.num_frames) for c in clips] == [("a", 3), ("b", 3)] and not clips[0].labels.any()
    assert [c.name for c in folder_clips(tmp_path / "clips" / "a")[1]] == ["a"]  # a single folder of images
    with pytest.raises(ValueError):
        folder_clips(tmp_path / "clips" / "notes")
