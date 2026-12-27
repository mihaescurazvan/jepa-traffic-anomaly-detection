"""The model is small and has random weights; frozen_checks.py repeats the checks with the real ones."""
from functools import partial

import numpy as np
import pytest
import torch
from torch import nn

from future_checks import changed_futures, paired
from tad.future import TUBELETS, frame_scores, window_errors, window_index, window_scores
from tad.models.vjepa2 import CODE, FuturePredictor, normalise, official_code, trained_mask_token

SIZE, LENGTH, CTX = 64, 16, 8


@pytest.fixture(scope="module")
def model():
    pytest.importorskip("timm")
    pytest.importorskip("einops")
    if not CODE.exists():
        pytest.skip("the official V-JEPA 2 code is not available")
    official_code()
    from src.models.predictor import VisionTransformerPredictor
    from src.models.vision_transformer import VisionTransformer
    torch.manual_seed(0)
    common = dict(img_size=(SIZE, SIZE), patch_size=16, num_frames=64, tubelet_size=2, use_rope=True, depth=2,
                  num_heads=2, norm_layer=partial(nn.LayerNorm, eps=1e-6), init_std=0.2)
    encoders = [VisionTransformer(embed_dim=48, **common) for _ in range(2)]
    predictor = VisionTransformerPredictor(embed_dim=48, predictor_embed_dim=48, use_mask_tokens=True,
                                           num_mask_tokens=10, **common)
    nn.init.normal_(predictor.mask_tokens[0])
    return FuturePredictor(*encoders, predictor).eval()


def frames(n, seed=0):
    return torch.randint(0, 256, (n, 3, SIZE, SIZE), dtype=torch.uint8, generator=torch.Generator().manual_seed(seed))


def clip(seed=0):
    return normalise(frames(LENGTH, seed)[None])


def with_other_future(x, seed=1):
    y = x.clone()
    y[:, :, CTX:] = clip(seed)[:, :, CTX:]
    return y


@torch.no_grad()
def test_context_and_prediction_do_not_see_the_future(model):
    x = clip()
    y = with_other_future(x)
    a, b = model.encode_context(x, CTX), model.encode_context(y, CTX)
    assert torch.equal(a, b)
    assert torch.equal(model.predict(a, x, CTX), model.predict(b, y, CTX))
    # the context is the same as if the later frames did not exist
    assert torch.allclose(a, model.context(x[:, :, :CTX]), atol=1e-5)


@torch.no_grad()
def test_the_leak_of_a_late_mask_would_be_found(model):
    """Encoding the whole window and masking afterwards, as in Hugging Face, must fail the previous test."""
    x = clip()
    k = model.encode_context(x, CTX).shape[1]
    assert not torch.allclose(model.context(x)[:, :k], model.context(with_other_future(x))[:, :k], atol=1e-3)


@torch.no_grad()
def test_prediction_depends_on_the_context_and_on_the_position(model):
    x, y = clip(), clip(1)
    a = model.predict(model.encode_context(x, CTX), x, CTX)
    assert not torch.allclose(a, model.predict(model.encode_context(y, CTX), y, CTX), atol=1e-3)
    assert not torch.allclose(a[:, 0], a[:, -1], atol=1e-3)


@torch.no_grad()
def test_errors_by_hand(model):
    x = clip()
    e = model.errors(x, CTX)
    assert {k: tuple(v.shape) for k, v in e.items()} == dict.fromkeys(("surprise", "copy", "copy_seen"), (1, 4, 4, 4))
    target = model.encode_target(x)
    predicted = model.predict(model.encode_context(x, CTX), x, CTX)
    # token of tubelet 6, row 1, column 2; the first predicted tubelet is the fourth
    n = 6 * 16 + 1 * 4 + 2
    assert torch.isclose(e["surprise"][0, 2, 1, 2], (predicted[0, n - 64] - target[0, n]).abs().mean())
    assert torch.isclose(e["copy_seen"][0, 2, 1, 2], (target[0, 3 * 16 + 6] - target[0, n]).abs().mean())


@torch.no_grad()
def test_copy_does_not_see_the_future(model):
    """With the targets of x, the copy of the context of x and of y must be the same guess."""
    x = clip()
    same = model.errors(torch.cat([x, x]), CTX)["copy"]
    assert torch.equal(same[0], same[1])
    a, b = (model.encode_context(v, CTX)[:, -16:] for v in (x, with_other_future(x)))
    assert torch.equal(a, b)


@pytest.mark.parametrize("step", [1, 2])
@pytest.mark.parametrize("tubelets", TUBELETS)
def test_score_is_causal(model, step, tubelets):
    n = 37
    x, other = frames(n), frames(n, 1)
    index = window_index([n], [0], step=step)

    def score(v):
        e = window_errors(model, v, index, normalise)["surprise"]
        return frame_scores(index, window_scores(e, tubelets), [n], [0])[0]
    before, first = score(x), (LENGTH - 1) * step
    assert np.isnan(before[:first]).all() and np.isfinite(before[first:]).all()
    for t in range(first, n - 1):
        y = x.clone()
        y[t + 1] = other[t + 1]
        after = score(y)
        assert np.array_equal(before[:t + 1], after[:t + 1], equal_nan=True)
        if t + 1 in index[:, -1]:
            assert after[t + 1] != before[t + 1]


def test_windows_stay_in_their_clip():
    lengths, offset = [20, 16, 35], [0, 20, 36]
    index = window_index(lengths, offset)
    assert index[0].tolist() == list(range(16))
    assert (np.diff(index, axis=1) == 1).all()
    ends = index[:, -1]
    assert ends.tolist() == [15, 17, 19, 35, *range(51, 71, 2)]
    assert all((np.searchsorted(offset, row, "right") == np.searchsorted(offset, row[0], "right")).all() for row in index)
    assert (np.diff(window_index(lengths[2:], [0], step=2), axis=1) == 2).all()
    with pytest.raises(ValueError):
        window_index(lengths, offset, step=2)


def test_frame_scores_by_hand():
    index = window_index([19, 16], [0, 19])
    a, b = frame_scores(index, np.array([1., 2., 3.]), [19, 16], [0, 19])
    assert np.isnan(a[:15]).all() and a[15:].tolist() == [1, 1, 2, 2]
    assert np.isnan(b[:15]).all() and b[15:].tolist() == [3]


def test_window_scores_by_hand():
    e = np.zeros((1, 4, 2, 2))
    e[0, -1] = 4
    assert window_scores(e, "last").tolist() == [4]
    assert window_scores(e, "mean").tolist() == [1]


def test_trained_mask_token():
    tokens = [torch.zeros(1, 1, 4) for _ in range(3)]
    with pytest.raises(ValueError):
        trained_mask_token(tokens)
    tokens[2][0, 0, 1] = 0.1
    assert trained_mask_token(tokens) == 2
    tokens[0][0, 0, 1] = 0.1
    with pytest.raises(ValueError):
        trained_mask_token(tokens)


def test_input_of_the_wrong_shape_is_refused(model):
    with pytest.raises(ValueError):
        model.split(torch.zeros(1, 3, 16, 64, 112), CTX)
    with pytest.raises(ValueError):
        model.split(torch.zeros(1, 3, 16, 64, 64), 7)


def test_normalise():
    x = normalise(torch.full((1, 2, 3, 4, 4), 255, dtype=torch.uint8))
    assert x.shape == (1, 3, 2, 4, 4)
    assert torch.allclose(x[0, :, 0, 0, 0], torch.tensor([(1 - 0.485) / 0.229, (1 - 0.456) / 0.224, (1 - 0.406) / 0.225]))


def test_changed_futures_keep_the_context_and_the_frames():
    index = window_index([40, 40], [0, 40])
    clip = index[:, 0] // 40
    futures = changed_futures(index, clip, CTX)
    for new in futures.values():
        assert (new[:, :CTX] == index[:, :CTX]).all()
        assert (new[:, -2:] != index[:, -2:]).any(1).all()          # the last tubelet, which gives the main score
    for name in ("shuffled frames", "shuffled tubelets"):
        assert (np.sort(futures[name], 1) == index).all()
    pairs = futures["shuffled tubelets"][:, CTX:].reshape(len(index), -1, 2)
    assert (pairs[..., 1] - pairs[..., 0] == 1).all()
    assert (futures["other clip"][:, CTX:] // 40 != clip[:, None]).all()


def test_paired_difference_by_hand():
    clip = np.array([0, 0, 0, 2])
    mean, low, high, share = paired(np.array([1., 2, 3, -4]), np.zeros(4), clip)
    assert (mean, share) == (-1, 50) and low == -4 and high == 2    # every clip counts once
    # both clips from one source: a single unit, no spread
    assert paired(np.array([1., 2, 3, -4]), np.zeros(4), clip, ["a", "b", "a"])[:3] == [-1, -1, -1]
