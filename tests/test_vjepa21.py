"""A small V-JEPA 2.1 with random weights; the twins on it are tested in test_twins.py."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from frozen_scores import measure, variants
from tad.future import normalise, window_index
from tad.models.vjepa21 import KEY, load_vjepa21
from tests.test_frozen import SIZE, bank_of, frames
from tests.test_vjepa2 import CTX, small_vjepa21, with_other_future
from tests.test_vjepa2 import clip as small_clip


@pytest.fixture(scope="module")
def model():
    return small_vjepa21()


@torch.no_grad()
def test_context_does_not_see_the_future(model):
    x = small_clip()
    y = with_other_future(x)
    a, b = model.encode_context(x, CTX), model.encode_context(y, CTX)
    assert torch.equal(a, b) and torch.equal(model.context_targets(a, x, CTX), model.context_targets(b, y, CTX))
    # a mask after the encoder would leak
    assert not torch.allclose(model.encode_late(x, CTX), model.encode_late(y, CTX), atol=1e-3)


@torch.no_grad()
def test_context_is_that_of_the_first_frames_alone(model):
    """Removing the later tokens is the same as never having had the later frames."""
    x = small_clip()
    assert torch.allclose(model.encode_context(x, CTX), model.encode_whole(x[:, :, :CTX]), atol=1e-4)


@torch.no_grad()
def test_errors_without_a_predictor(model):
    x = small_clip()
    e = model.errors(x, CTX)
    assert set(e) == {"copy", "average", "copy_seen", "average_seen"}
    target = F.layer_norm(model.encode_whole(x), (48,))
    known = F.layer_norm(model.encode_context(x, CTX), (48,))
    n = 6 * 16 + 1 * 4 + 2                                              # tubelet 6, row 1, column 2
    assert torch.isclose(e["copy"][0, 2, 1, 2], (known[0, 3 * 16 + 6] - target[0, n]).abs().mean())
    average = known[0, [6, 16 + 6, 32 + 6, 48 + 6]].mean(0)
    assert torch.isclose(e["average"][0, 2, 1, 2], (average - target[0, n]).abs().mean())
    model.add_untrained(range(2))
    assert set(model.errors(x, CTX)) == set(e)


@pytest.mark.parametrize("step", [1, 2])
def test_every_score_is_causal(step):
    model, n = small_vjepa21(SIZE), 37
    bank, x, other, index = bank_of(model), frames(n), frames(n, 1), window_index([n], [0], step=step)

    def scores(v):
        return {k[:4]: k[4][0] for k in variants(measure(model, v, index, bank, CTX, 4, "cpu"), index, [n], [0])}
    before, first = scores(x), 15 * step
    assert {k[0] for k in before} == {"copy", "average", "copy_seen", "average_seen", "knn"}
    assert all(np.isnan(s[:first]).all() and np.isfinite(s[first:]).all() for s in before.values())
    for t1 in index[1:, -1]:
        y = x.clone()
        y[t1] = other[t1]
        after = scores(y)
        assert all(np.array_equal(after[k][:t1], before[k][:t1], equal_nan=True) for k in before)
        assert all(after[k][t1] != before[k][t1] for k in before if k[2] == "mean")


@torch.no_grad()
def test_loading_takes_only_the_published_encoder(tmp_path, monkeypatch):
    """The weights come from KEY, whatever else the file holds, and a missing or unknown tensor is an error."""
    import src.hub.backbones as hub
    source, empty = small_vjepa21().target, small_vjepa21().target
    for p in empty.parameters():
        nn.init.zeros_(p)
    monkeypatch.setattr(hub, "vjepa2_1_vit_large_384", lambda pretrained: (small_vjepa21().target, None))

    def save(weights, name):
        torch.save({k: {f"module.backbone.{n}": t for n, t in w.items()} for k, w in weights.items()}, tmp_path / name)
        return tmp_path / name
    good = {k: v + 1 for k, v in source.state_dict().items()}
    model = load_vjepa21(save({"encoder": empty.state_dict(), KEY: good}, "a.pt"))
    assert all(torch.equal(model.target.state_dict()[k], v) for k, v in good.items())
    assert model.context is model.target and not any(p.requires_grad for p in model.parameters()) and not model.training
    with pytest.raises(RuntimeError, match="video_mod_embed"):
        load_vjepa21(save({KEY: {k: v for k, v in good.items() if k != "video_mod_embed"}}, "b.pt"))
    with pytest.raises(RuntimeError, match="extra"):
        load_vjepa21(save({KEY: good | {"extra": torch.zeros(1)}}, "c.pt"))
    with pytest.raises(KeyError):
        load_vjepa21(save({"encoder": good}, "d.pt"))
