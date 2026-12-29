"""The models are small and have random weights; future_checks.py repeats the checks with the real ones."""
from functools import partial

import numpy as np
import pytest
import torch
from torch import nn

from future_checks import FAR, changed_futures, other_moments, paired
from tad.future import TUBELETS, frame_scores, normalise, window_errors, window_index, window_scores
from tad.models.videomae import VideoMAE
from tad.models.vjepa2 import CODE, VJEPA2, official_code, trained_mask_token
from tad.models.vjepa21 import VJEPA21

SIZE, LENGTH, CTX = 64, 16, 8


def small_videomae(size=SIZE):
    torch.manual_seed(0)
    model = VideoMAE(size, LENGTH, dim=48, depth=2, heads=2, decoder_dim=32, decoder_depth=2, decoder_heads=2)
    for p in model.parameters():
        nn.init.normal_(p, std=0.3)
    return model.eval()


def small_vjepa2(size=SIZE):
    pytest.importorskip("timm")
    pytest.importorskip("einops")
    if not CODE.exists():
        pytest.skip("the official V-JEPA 2 code is not available")
    official_code()
    from src.models.predictor import VisionTransformerPredictor
    from src.models.vision_transformer import VisionTransformer
    torch.manual_seed(0)
    common = dict(img_size=(size, size), patch_size=16, num_frames=64, tubelet_size=2, use_rope=True, depth=2,
                  num_heads=2, norm_layer=partial(nn.LayerNorm, eps=1e-6), init_std=0.2)
    encoders = [VisionTransformer(embed_dim=48, **common) for _ in range(2)]
    predictor = VisionTransformerPredictor(embed_dim=48, predictor_embed_dim=48, use_mask_tokens=True,
                                           num_mask_tokens=10, **common)
    nn.init.normal_(predictor.mask_tokens[0])
    return VJEPA2(*encoders, predictor).eval()


def small_vjepa21(size=SIZE):
    pytest.importorskip("timm")
    pytest.importorskip("einops")
    if not CODE.exists():
        pytest.skip("the official V-JEPA 2 code is not available")
    official_code()
    from app.vjepa_2_1.models.vision_transformer import VisionTransformer
    torch.manual_seed(0)
    return VJEPA21(VisionTransformer(
        img_size=(384, 384), patch_size=16, num_frames=64, tubelet_size=2, embed_dim=48, depth=12, num_heads=2, use_rope=True,
        interpolate_rope=True, img_temporal_dim_size=1, norm_layer=partial(nn.LayerNorm, eps=1e-6), init_std=0.2)).eval()


@pytest.fixture(scope="module", params=[small_vjepa2, small_videomae], ids=["vjepa2", "videomae"])
def model(request):
    return request.param()


def frames(n, seed=0, size=SIZE):
    return torch.randint(0, 256, (n, 3, size, size), dtype=torch.uint8, generator=torch.Generator().manual_seed(seed))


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


@torch.no_grad()
def test_the_leak_of_a_late_mask_would_be_found(model):
    """Encoding the whole window and masking afterwards, as in the V-JEPA 2 of Hugging Face, must fail the previous test."""
    x = clip()
    assert not torch.allclose(model.encode_late(x, CTX), model.encode_late(with_other_future(x), CTX), atol=1e-3)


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
    names = ("surprise", "copy", "average") + (("copy_seen", "average_seen") if model.targets_see_future else ())
    assert {k: tuple(v.shape) for k, v in e.items()} == dict.fromkeys(names, (1, 4, 4, 4))
    context, target = model.encode_context(x, CTX), model.encode_target(x)
    predicted, known = model.predict(context, x, CTX), model.context_targets(context, x, CTX)
    # token of tubelet 6, row 1, column 2; the first predicted tubelet is the fourth
    n = 6 * 16 + 1 * 4 + 2
    assert torch.isclose(e["surprise"][0, 2, 1, 2], (predicted[0, n - 64] - target[0, n]).abs().mean())
    assert torch.isclose(e["copy"][0, 2, 1, 2], (known[0, 3 * 16 + 6] - target[0, n]).abs().mean())
    average = (known[0, 6] + known[0, 16 + 6] + known[0, 32 + 6] + known[0, 48 + 6]) / 4
    assert torch.isclose(e["average"][0, 2, 1, 2], (average - target[0, n]).abs().mean())
    model.power = 2
    squared = model.errors(x, CTX)["average"]
    del model.power
    assert torch.isclose(squared[0, 2, 1, 2], (average - target[0, n]).square().mean())


@torch.no_grad()
def test_known_targets_do_not_see_the_future(model):
    x = clip()
    y = with_other_future(x)
    a, b = (model.context_targets(model.encode_context(v, CTX), v, CTX) for v in (x, y))
    assert torch.equal(a, b)
    if not model.targets_see_future:
        assert torch.allclose(a, model.encode_target(x)[:, :a.shape[1]], atol=1e-6)


@pytest.mark.parametrize("step", [1, 2])
@pytest.mark.parametrize("tubelets", TUBELETS)
def test_score_is_causal(model, step, tubelets):
    n = 37
    x, other = frames(n), frames(n, 1)
    index = window_index([n], [0], step=step)

    def score(v):
        e = window_errors(model, v, index)["surprise"]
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


def test_paired_leaves_out_missing_windows():
    clip = np.array([0, 0, 1])
    assert paired(np.array([1., np.nan, np.nan]), np.zeros(3), clip)[0] == 1


@pytest.mark.parametrize("step", [1, 2])
def test_other_moment_is_far_and_in_the_same_clip(step):
    lengths, offset = [100, 40], [0, 100]
    index = window_index(lengths, offset, step=step)
    clip = (index[:, 0] >= 100).astype(int)
    new, found = other_moments(index, clip, lengths, offset, CTX)
    assert found.any() and not found[clip == 1].any()               # the second clip is too short
    assert (new[~found] == index[~found]).all() and (new[:, :CTX] == index[:, :CTX]).all()
    late = new[found][:, CTX:]
    assert (np.diff(late, axis=1) == step).all() and late.min() >= 0 and late.max() < 100
    assert np.abs(late[:, :, None] - index[found][:, None]).min() >= FAR


@torch.no_grad()
def test_videomae_agrees_with_transformers():
    t = pytest.importorskip("transformers")
    from tad.models.videomae import rename
    cfg = t.VideoMAEConfig(image_size=SIZE, hidden_size=48, num_hidden_layers=2, num_attention_heads=2,
                           intermediate_size=192, decoder_hidden_size=32, decoder_num_hidden_layers=2,
                           decoder_num_attention_heads=2, decoder_intermediate_size=128, use_mean_pooling=False)
    other = t.VideoMAEForPreTraining(cfg).eval()
    torch.manual_seed(0)
    for p in other.parameters():
        nn.init.normal_(p, std=0.1)
    model = small_videomae()
    model.load_state_dict({rename(k): v for k, v in other.state_dict().items()})
    x = clip()
    hidden = torch.arange(128)[None] >= 64
    out = other(x.transpose(1, 2), bool_masked_pos=hidden)
    predicted = model.predict(model.encode_context(x, CTX), x, CTX)
    assert torch.allclose(predicted, out.logits, atol=1e-4)
    assert torch.isclose((predicted - model.encode_target(x)[:, 64:]).square().mean(), out.loss, rtol=1e-4)
