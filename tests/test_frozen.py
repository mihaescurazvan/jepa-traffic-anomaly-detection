import numpy as np
import pytest
import torch

from choose import parse
from evaluate import Report as FullReport
from frozen_scores import in_parts, measure, variants
from frozen_table import Report, bounds, restrict
from tad.data.dota import Clip
from tad.eval.metrics import fill_missing
from tad.future import normalise, window_index
from tad.neighbours import R, bank_picks, nearest, region_vectors
from tests.test_vjepa2 import CTX, small_videomae, small_vjepa2
from tests.test_vjepa2 import frames as make_frames

SIZE = 128  # 8x8 tokens: every one of the 4x8 regions holds at least one


def frames(n, seed=0):
    return make_frames(n, seed, SIZE)


@pytest.fixture(scope="module", params=[small_vjepa2, small_videomae], ids=["vjepa2", "videomae"])
def model(request):
    model = request.param(SIZE)
    model.add_untrained(range(2))
    return model


def bank_of(model):
    with torch.no_grad():
        v = region_vectors(model.encode_whole(normalise(frames(16, 7)[None])), 8)
    return torch.nn.functional.normalize(v[0], dim=-1)


@pytest.mark.parametrize("step", [1, 2])
def test_every_score_is_causal(model, step):
    """Also for the nearest neighbours, the copy, the average and the untrained predictors."""
    n, bank = 37, bank_of(model)
    x, other, index = frames(n), frames(n, 1), window_index([n], [0], step=step)

    def scores(v):
        return {k[:4]: k[4][0] for k in variants(measure(model, v, index, bank, CTX, 4, "cpu"), index, [n], [0])}
    before, first = scores(x), 15 * step
    methods = {"surprise", "copy", "average", "untrained0", "untrained1", "knn"}
    assert methods <= {k[0] for k in before}
    assert all(np.isnan(s[:first]).all() and np.isfinite(s[first:]).all() for s in before.values())
    for t1 in index[1:, -1]:
        y = x.clone()
        y[t1] = other[t1]
        after = scores(y)
        assert all(np.array_equal(after[k][:t1], before[k][:t1], equal_nan=True) for k in before)
        assert all(after[k][t1] != before[k][t1] for k in before if k[2] == "mean")


@torch.no_grad()
def test_errors_do_not_change_with_known_tokens(model):
    x = normalise(frames(16)[None])
    a, b = model.errors(x, CTX), model.errors(x, CTX, model.encode_whole(x))
    assert all(torch.equal(a[k], b[k]) for k in a)


@torch.no_grad()
def test_untrained_predictors(model):
    """They differ from the trained one and from each other, are reproducible and leave the trained one unchanged."""
    x = normalise(frames(16)[None])
    e = model.errors(x, CTX)
    assert not torch.allclose(e["untrained0"], e["surprise"]) and not torch.allclose(e["untrained0"], e["untrained1"])
    other = (small_vjepa2 if model.targets_see_future else small_videomae)(SIZE)
    assert torch.equal(other.errors(x, CTX)["surprise"], e["surprise"])
    other.add_untrained([1])
    assert torch.equal(other.errors(x, CTX)["untrained0"], e["untrained1"])


def test_region_vectors_and_distances_by_hand():
    tokens = torch.zeros(1, 2 * 256, 3)                         # 2 tubelets of 16x16 tokens; a region has 4x2
    tokens[0, 0] = tokens[0, 256] = torch.tensor([8., 0, 0])
    v = region_vectors(tokens, 2)
    assert v.shape == (1, R, 3)
    assert torch.allclose(v[0, 0], torch.tensor([1., 0, 0])) and v[0, 1:].abs().max() == 0
    bank = torch.tensor([[1., 0, 0], [0, 1, 0], [-1, 0, 0]])
    d = nearest(torch.tensor([[[2., 0, 0], [0, 3, 0]]]), bank, 3)
    assert torch.allclose(d, torch.tensor([[[0., 1, 2], [0, 1, 1]]]))


def test_bank_has_few_windows_of_every_clip():
    lengths, offset = np.array([60, 20, 100]), np.array([0, 60, 80])
    index = window_index(lengths, offset)
    picks = bank_picks(lengths, offset, index, per_clip=4, vectors=100)
    assert len(picks) == 100 and len(np.unique(picks, axis=0)) == 100 and picks[:, 1].max() < R
    clip = np.searchsorted(offset, index[np.unique(picks[:, 0]), 0], "right")
    assert np.bincount(clip).max() <= 4
    assert (picks == bank_picks(lengths, offset, index, per_clip=4, vectors=100)).all()


def test_a_stopped_run_continues(tmp_path):
    calls = []

    def compute(first, last):
        calls.append(first)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return {"x": np.arange(first, last)}
    with pytest.raises(KeyboardInterrupt):
        in_parts(tmp_path, "a", 10, 4, compute)
    assert in_parts(tmp_path, "a", 10, 4, compute)["x"].tolist() == list(range(10))
    assert calls == [0, 4, 8, 8]


def test_names_and_simplicity():
    order = ["vjepa2_step1_surprise_tmean_mean_s1", "vjepa2_step1_surprise_tlast_mean_s1", "vjepa2_step2_surprise_tmean_mean_s1"]
    assert parse(order[0])[0] == ("vjepa2", "surprise")
    assert sorted(order, key=lambda n: parse(n)[1]) == order
    assert parse("videomae_step1_knn_k1_max_s5")[1] < parse("videomae_step1_knn_k5_mean_s1")[1]


def test_report_on_all_and_on_common_frames():
    rng = np.random.default_rng(0)
    clips = [Clip(f"{i}", 60, s, s + 15, "", True, "") for i, s in enumerate((5, 20, 30, 40))]
    raw = [np.r_[np.full(10, np.nan), rng.random(50)] for _ in clips]
    methods = {"a": [raw]}
    full = restrict(methods, clips, 0)["a"]
    mine, thresholds = Report(full, clips, 0), Report(full, clips, 0).thresholds
    theirs = FullReport(full, [c.labels for c in clips], clips, thresholds)()
    assert {k: mine()[k] for k in theirs} == pytest.approx(theirs)
    # the first frames do not count: another start changes nothing
    changed = [np.r_[rng.random(12), s[12:]] for s in raw]
    a, b = (Report([s], clips, 12)() for s in (raw, changed))
    assert a == pytest.approx(b)
    assert a["auc"] != pytest.approx(mine()["auc"])
    with pytest.raises(ValueError):
        restrict(methods, clips, 5)
    assert fill_missing(raw)[0][0] == raw[0][10]


def test_interval_of_an_undefined_metric():
    assert np.isnan(bounds(np.full(5, np.nan))).all()
    assert bounds(np.array([1., np.nan, 1.])) == (1, 1)
