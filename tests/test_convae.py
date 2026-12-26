import cv2
import numpy as np
import pytest
import torch

from normality_scores import pool_regions
from normality_scores import smooth as classic_smooth
from tad.config import load_config
from tad.data.dota import Clip, is_consistent, load_split, split_dev
from tad.data.windows import FrameBank, chunk_index, sliding_index, training_index
from tad.models.convae import ConvAE, squared_error
from tad.reconstruction import VARIANTS, clip_scores, frame_errors, region_means, window_errors
from train import batch_positions

CLIPS = [Clip("a_000001", 40, 25, 35, "turning", True, "a"), Clip("b_000001", 30, 4, 20, "turning", True, "b"),
         Clip("c_000001", 45, 0, 20, "turning", True, "c"), Clip("d_000001", 33, 12, 30, "turning", True, "d")]


@pytest.fixture(scope="module")
def frames(tmp_path_factory):
    """The gray value of a frame is 60 * clip + frame number, so that every frame can be recognised."""
    root = tmp_path_factory.mktemp("frames")
    for i, c in enumerate(CLIPS):
        (root / c.name / "images").mkdir(parents=True)
        for t in range(c.num_frames + 3):  # some clips have images after the last annotated frame
            cv2.imwrite(str(root / c.name / "images" / f"{t:06d}.png"), np.full((32, 56, 3), 60 * i + t, np.uint8))
    return root


@pytest.mark.parametrize("length,steps", [(5, [1]), (10, [1]), (20, [1]), (10, [1, 2, 3])])
def test_training_windows_hold_no_frame_from_the_anomaly_on(frames, length, steps):
    bank = FrameBank(CLIPS, frames, 16, normal_only=True, workers=2)
    x = (bank.batch(training_index(bank, length, steps)) * 255).round().long()
    assert (x == x[:, :, :1, :1]).all()
    clip, t = x[:, :, 0, 0] // 60, x[:, :, 0, 0] % 60
    assert (clip == clip[:, :1]).all()                                        # one clip per window
    assert (t < torch.tensor([c.start for c in CLIPS])[clip]).all()           # only frames before the anomaly
    assert {int(d) for d in (t[:, 1:] - t[:, :-1]).unique()} <= set(steps)
    assert bank.frames.shape[0] == sum(c.start for c in CLIPS)                # the others are not even in memory
    assert len(x) == sum(max(c.start - (length - 1) * s, 0) for c in CLIPS for s in steps)


def test_training_windows_of_dota(annotations):
    fit, dev = split_dev([c for c in load_split(annotations, "train") if is_consistent(c)])
    bank = object.__new__(FrameBank)  # positions only, without reading the images
    bank.clips = [c for c in fit if c.start > 0]
    bank.lengths = np.array([c.start for c in bank.clips])
    bank.offset = np.r_[0, np.cumsum(bank.lengths)[:-1]]
    index = training_index(bank, 10, [1])
    clip = np.searchsorted(bank.offset, index, side="right") - 1
    assert (clip == clip[:, :1]).all()
    assert ((index - bank.offset[clip]) < np.array([c.start for c in bank.clips])[clip]).all()
    assert len(index) == 87_464
    assert not {c.source for c in bank.clips} & {c.source for c in dev}


def test_model_keeps_the_shape():
    for length in (5, 10, 20):
        x = torch.rand(2, length, 227, 227)
        model = ConvAE(length)
        assert model(x).shape == x.shape
        assert model.encoder(x).shape == (2, 128, 13, 13)


def test_regions():
    e = torch.zeros(1, 2, 227, 227)
    e[0, 1, :50, -20:] = 1
    r = region_means(e)
    assert r.shape == (1, 2, 33)
    assert torch.allclose(r[..., 0], e.mean((2, 3))) and not r[0, 0].any()
    assert r[0, 1, 1:].argmax() == 7 and (r[0, 1, 1:] > 0).sum() == 1


def test_every_frame_gets_the_error_of_its_own_windows(frames):
    bank = FrameBank(CLIPS, frames, 227, normal_only=False, workers=2)
    index, normal = sliding_index(bank, 10)
    assert len(index) == sum(c.num_frames - 9 for c in CLIPS)
    assert normal.sum() == sum(max(c.start - 9, 0) for c in CLIPS)
    # error = value of the frame, so the mean over the windows must return the same value
    errors = np.repeat((bank.frames[index][..., 0, 0].numpy() / 255.)[..., None], 33, -1)
    for pos, use in ((index, None), chunk_index(bank, 10)):
        e = errors if use is None else np.repeat((bank.frames[pos][..., 0, 0].numpy() / 255.)[..., None], 33, -1)
        scores = clip_scores(bank, frame_errors(pos, e, use), "mean_s1")
        for i, c in enumerate(CLIPS):
            assert np.allclose(scores[c.name] * 255, 60 * i + np.arange(c.num_frames))


def test_scores_are_never_missing_or_constant(frames):
    torch.manual_seed(0)
    bank = FrameBank(CLIPS[:1], frames, 227, normal_only=False, workers=1)
    index, _ = sliding_index(bank, 5)
    e = frame_errors(index, window_errors(ConvAE(5), bank, index, squared_error))
    for v in VARIANTS:
        s = clip_scores(bank, e, v)[CLIPS[0].name]
        assert len(s) == CLIPS[0].num_frames and np.isfinite(s).all() and len(np.unique(s[:10])) > 5


def test_same_pooling_and_smoothing_as_the_classic_methods():
    e = np.random.default_rng(0).random((40, 33))
    bank = type("Bank", (), {"clips": CLIPS[:1], "lengths": np.array([40]), "offset": np.array([0])})
    e[:, 0] = e[:, 1:].mean(1)
    for v in VARIANTS:
        pool, sm = v.split("_")
        want = classic_smooth(pool_regions(e[:, 1:], pool), int(sm[1:]))
        assert np.allclose(clip_scores(bank, e, v)[CLIPS[0].name], want)


def test_batches_cover_an_epoch_and_depend_only_on_the_step():
    rows = np.concatenate([batch_positions(s, 100, 10, 0) for s in range(10)])
    assert sorted(rows) == list(range(100))
    assert not np.array_equal(rows[:10], batch_positions(10, 100, 10, 0))
    assert np.array_equal(batch_positions(13, 100, 10, 0), batch_positions(13, 100, 10, 0))


def test_configurations(tmp_path):
    base = load_config("configs/convae.yaml")
    pilot = load_config("configs/convae_pilot.yaml")
    assert {k for k in base if base[k] != pilot[k]} == {"steps", "eval_every"}
    (tmp_path / "convae.yaml").write_text("lr: 1\n")
    (tmp_path / "typo.yaml").write_text("base: convae.yaml\nlearning_rate: 2\n")
    with pytest.raises(ValueError):
        load_config(tmp_path / "typo.yaml")
