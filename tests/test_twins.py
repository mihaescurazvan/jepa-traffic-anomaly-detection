"""Small models with random weights; train_twins.py repeats the causal check with the real ones."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from frozen_scores import variants
from tad.config import load_config
from tad.data.dota import Clip
from tad.data.windows import training_index
from tad.future import normalise, window_index
from tad.models.videomae import pixel_cubes
from tad.twins import (SEEN, TARGETS, Trainer, augment, clip_means, encode, last_constant, make_predictor, mean_targets, measure,
                       predict, rate, references, score_variants)
from tests.test_vjepa2 import CTX, LENGTH, SIZE, clip, frames, small_videomae, small_vjepa2, small_vjepa21, with_other_future
from train import batch_positions, save_atomic
from train_twins import continued_state, few_windows, keep_constant

SHAPE = {"embed_dim": 48, "dim": 48, "depth": 2, "heads": 2}
CFG = {"size": SIZE, "seed": 0, "lrs": {"high": 1e-3, "low": 1e-4}, "weight_decay": 0.04, "warmup": 0.05,
       "start_lr": 0.2, "flip": 0.5, "light": 0.1, "batch": 4, "n_ctx": CTX}


@pytest.fixture(scope="module", params=[small_vjepa2, small_videomae, small_vjepa21], ids=["vjepa2", "videomae", "vjepa21"])
def backbone(request):
    return request.param().requires_grad_(False)


@pytest.fixture(scope="module")
def predictors(backbone):
    return {t: make_predictor(t, SIZE, 0, **SHAPE).eval() for t in TARGETS}


def same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values(), strict=True))


def test_twins_start_equal_except_the_output_layer(predictors):
    a, b = (predictors[t].state_dict() for t in TARGETS)
    assert a.keys() == b.keys()
    differ = {k for k in a if a[k].shape != b[k].shape or not torch.equal(a[k], b[k])}
    assert differ == {"predictor_proj.weight", "predictor_proj.bias"}
    assert b["predictor_proj.weight"].shape == (1536, 48)
    assert not a["predictor_proj.bias"].any() and not b["predictor_proj.bias"].any()
    assert a["predictor_proj.weight"].shape == (48, 48)
    assert not same(make_predictor("latent", SIZE, 1, **SHAPE), predictors["latent"])


def test_number_of_parameters_of_the_protocol(predictors):
    n = [sum(p.numel() for p in make_predictor(t, 256, 0).parameters()) for t in TARGETS]
    assert n == [22_086_016, 22_283_136]


@torch.no_grad()
def test_prediction_does_not_see_the_future(backbone, predictors):
    x = clip()
    y = with_other_future(x)
    (a, fa, ka), (b, fb, kb) = encode(backbone, x, CTX), encode(backbone, y, CTX)
    ids = backbone.split(x, CTX)
    for t in TARGETS:
        assert torch.equal(predict(predictors[t], a, ids), predict(predictors[t], b, ids))
        assert torch.equal(ka[t], kb[t]) and not torch.equal(fa[t], fb[t])
        assert predict(predictors[t], a, ids).shape == fa[t].shape


@torch.no_grad()
def test_targets(backbone):
    x = clip()
    _, future, known = encode(backbone, x, CTX)
    whole = backbone.encode_whole(x)
    k = backbone.split(x, CTX)[0].shape[1]
    assert torch.equal(future["latent"], F.layer_norm(whole, (48,))[:, k:])
    assert torch.equal(torch.cat([known["pixel"], future["pixel"]], 1), pixel_cubes(x))
    for z in future.values():
        assert abs(float(z.std()) - 1) < 0.05                        # the losses of the twins have the same scale


@torch.no_grad()
def test_references_are_those_of_the_frozen_models(backbone):
    x = clip()
    _, future, known = encode(backbone, x, CTX)
    own = "latent" if backbone.targets_see_future else "pixel"
    per_t = (SIZE // 16) ** 2
    expected = backbone.errors(x, CTX)
    for k, g in references(known[own], future[own], per_t).items():
        e = (g - future[own]).abs().mean(-1).view(1, -1, SIZE // 16, SIZE // 16)
        assert torch.allclose(e, expected[k], atol=1e-6)


@pytest.mark.parametrize("step", [1, 2])
def test_score_is_causal(backbone, predictors, step):
    x = frames(40)
    index = window_index([40], [0], LENGTH, step)
    named = {f"{t}_high": p for t, p in predictors.items()}

    def score(v):
        errors = measure(backbone, named, v, index, CTX, 4, "cpu", controls=True)
        assert set(errors) == {f"{t}_{k}" for t in TARGETS for k in ("high", "copy", "average")}
        return {(k, n): s[0] for k, e in errors.items() for n, s in score_variants(e, index, [40], [0]).items()}
    before, t = score(x), int(index[2, -1])
    y = x.clone()
    y[t] = 255 - y[t]
    after = score(y)
    for k in before:
        assert np.array_equal(before[k][:t], after[k][:t], equal_nan=True), k
    assert all(before[k][t] != after[k][t] for k in before if k[1] == "mean_s1")
    assert np.isnan(before["latent_high", "mean_s1"][:(LENGTH - 1) * step]).all()


def test_variants_are_those_of_the_frozen_models():
    lengths, offset = [30, 25], [0, 30]
    index = window_index(lengths, offset, LENGTH)
    errors = np.random.default_rng(0).random((len(index), 4, 33))
    mine = score_variants(errors, index, lengths, offset)
    other = {f"{pool}_{s}": v for _, setting, pool, s, v in variants({"surprise": errors}, index, lengths, offset)
             if setting == "tmean"}
    assert mine.keys() == other.keys() and len(mine) == 6
    for k in mine:
        for a, b in zip(mine[k], other[k], strict=True):
            np.testing.assert_allclose(a, b)


@pytest.mark.parametrize("step", [1, 2])
def test_training_windows_end_before_the_anomaly(step):
    clips = [Clip("a_1", 60, 40, 50, "x", True, "a"), Clip("b_1", 50, 20, 30, "x", True, "b")]
    bank = SimpleNamespace(clips=clips, offset=np.array([0, 40]))    # only the normal frames are in the bank
    index = training_index(bank, LENGTH, [step])
    assert len(index) == sum(max(c.start - (LENGTH - 1) * step, 0) for c in clips)
    assert index.max() < 60 and (np.diff(index) == step).all()
    assert not ((index[:, 0] < 40) & (index[:, -1] >= 40)).any()


def test_augmentation_is_the_same_for_a_window_and_repeatable():
    x = frames(2 * LENGTH).view(2, LENGTH, 3, SIZE, SIZE)
    x = x[:, :1].expand(-1, LENGTH, -1, -1, -1)
    y = augment(x, np.random.default_rng(3), 0.5, 0.1)
    assert (y == y[:, :1]).all() and y.min() >= 0 and y.max() <= 255
    assert torch.equal(y, augment(x, np.random.default_rng(3), 0.5, 0.1))
    assert torch.equal(augment(x, np.random.default_rng(0), 0, 0).round(), x.float())
    assert torch.equal(augment(x, np.random.default_rng(0), 1, 0).round(), x.float().flip(-1))
    assert not torch.equal(y[0], y[1])


def test_schedule_by_hand():
    r = [rate(s, 100, 0.05, 0.2) for s in range(100)]
    np.testing.assert_allclose(r[:6], [0.2, 0.36, 0.52, 0.68, 0.84, 1])
    assert set(r[5:96]) == {1} and r[96] == 0.8 and np.isclose(r[99], 0.2)


def test_schedule_of_the_larger_budget():
    old, new = (load_config(f"configs/twins_vjepa2{x}.yaml") for x in ("", "_double"))
    a, b = ([rate(s, c["steps"], c["warmup"], c["start_lr"], c["rise"]) for s in range(c["steps"])] for c in (old, new))
    assert last_constant(old) == 6750 and last_constant(new) == 14250
    assert a[:7126] == b[:7126] and a[7126] < 1
    assert a[374] < 1 and set(b[375:14251]) == {1} and b[14251] < 1 and 0 < b[-1] < 0.01
    assert last_constant(load_config("configs/twins_vjepa2_pilot.yaml")) == 600


def steps(trainer, backbone, first, last, total=6):
    x = frames(40)
    index = window_index([40], [0], LENGTH)
    for step in range(first, last):
        rows = index[batch_positions(step, len(index), 4, 0)]
        v = normalise(augment(x[torch.as_tensor(rows)], np.random.default_rng([0, step, 1]), 0.5, 0.1))
        context, future, _ = encode(backbone, v, CTX)
        losses = trainer.step(step, total, context, backbone.split(v, CTX), future)
    return losses


def test_a_resumed_training_gives_the_same_weights(backbone):
    whole, first, second = (Trainer(CFG, "cpu", **SHAPE) for _ in range(3))
    steps(whole, backbone, 0, 4)
    steps(first, backbone, 0, 2)
    second.load(copy.deepcopy(first.state()))
    steps(second, backbone, 2, 4)
    assert all(same(whole.predictors[k], second.predictors[k]) for k in whole.predictors)
    assert not same(whole.predictors["latent_high"], first.predictors["latent_high"])


def test_a_larger_budget_continues_the_kept_state(backbone, tmp_path):
    """As one run with the same learning rates, also after the first run has replaced its files."""
    old = CFG | {"steps": 10, "warmup": 0.2, "eval_every": 4, "rise": None, "continues": None, "keep": True}
    new = old | {"steps": 20, "rise": 2, "continues": "first", "keep": False}
    keep = last_constant(old)
    assert keep == 8
    whole, first, second = Trainer(new, "cpu", **SHAPE), Trainer(old, "cpu", **SHAPE), Trainer(new, "cpu", **SHAPE)
    a, b = tmp_path / "first", tmp_path / "second"
    a.mkdir()
    b.mkdir()

    def save(trainer, step):
        log = {"config": old, "git": "x", "points": [{"step": s} for s in range(4, step + 1, 4)]}
        save_atomic(a / "last.pt", lambda p: torch.save({**trainer.state(), "step": step, "git": "x", "log": log}, p))
        for k, m in trainer.predictors.items():
            save_atomic(a / f"best_{k}.pt", lambda p: torch.save({"model": m.state_dict(), "step": step}, p))
    steps(first, backbone, 0, keep, 10)
    save(first, keep)
    keep_constant(a, first.predictors)
    steps(first, backbone, keep, 10, 10)
    save(first, 10)
    keep_constant(a, first.predictors)                                # a second call changes nothing

    state = continued_state(new, b, "cpu")
    assert state["step"] == keep and state["log"]["config"] == new and state["log"]["points"][-1]["step"] == keep
    assert torch.load(b / "best_pixel_low.pt", weights_only=True)["step"] == keep
    assert torch.load(a / "best_pixel_low.pt", weights_only=True)["step"] == 10
    second.load(state)
    end, expected = steps(second, backbone, keep, 20, 20), steps(whole, backbone, 0, 20, 20)
    assert end == expected
    assert all(same(whole.predictors[k], second.predictors[k]) for k in whole.predictors)
    assert not any(same(first.predictors[k], second.predictors[k]) for k in whole.predictors)
    with pytest.raises(ValueError, match="learning rate"):
        continued_state(new | {"rise": None}, b, "cpu")
    with pytest.raises(ValueError, match="batch"):
        continued_state(new | {"batch": 8}, b, "cpu")


def test_only_the_chosen_predictors_are_trained(backbone):
    names = ["latent_high", "pixel_low"]
    both, some = Trainer(CFG, "cpu", **SHAPE), Trainer(CFG | {"predictors": names}, "cpu", **SHAPE)
    steps(both, backbone, 0, 2)
    assert list(steps(some, backbone, 0, 2)) == names
    assert all(same(both.predictors[k], some.predictors[k]) for k in names)


def test_the_diagnostic_does_not_change_the_twins(backbone):
    names = {"latent_low": 3, "pixel_low": 4}
    two, three = (Trainer(CFG | {"predictors": names, "seen": s}, "cpu", **SHAPE) for s in (None, "low"))
    assert list(two.predictors) == list(names) and list(three.predictors) == [*names, "seen_low"]
    assert same(three.predictors["seen_low"], three.predictors["pixel_low"])          # the same start as the pixel twin
    a, b = steps(two, backbone, 0, 4), steps(three, backbone, 0, 4)
    assert all(a[k] == b[k] and same(two.predictors[k], three.predictors[k]) for k in names)
    assert not same(three.predictors["seen_low"], three.predictors["pixel_low"])
    x, index = frames(40), window_index([40], [0], LENGTH)
    e, f = (measure(backbone, t.predictors, x, index, CTX, 4, "cpu", controls=True) for t in (two, three))
    assert set(f) - set(e) == {"seen_low"} and all(np.array_equal(e[k], f[k], equal_nan=True) for k in e)
    assert all(np.isfinite(e[k][:, :, 0]).all() for k in e)


@torch.no_grad()
def test_places_of_the_context_as_questions(backbone, predictors):
    x = clip()
    context, target, known = encode(backbone, x, CTX)
    ids = backbone.split(x, CTX)
    guess = predict(predictors["pixel"], context, ids, SEEN)
    assert torch.equal(target[SEEN], known["pixel"]) and guess.shape == target[SEEN].shape
    # every answer belongs to its place, although the place is also that of a context token
    order = torch.randperm(ids[0].shape[1], generator=torch.Generator().manual_seed(0))
    turned = predictors["pixel"](context, [ids[0]], [ids[0][:, order]], mask_index=0)
    assert torch.allclose(turned, guess[:, order], atol=1e-5)
    assert not torch.allclose(turned, guess, atol=1e-5)
    # neither the answer nor the target sees the later frames
    other, target_other, _ = encode(backbone, with_other_future(x), CTX)
    assert torch.equal(predict(predictors["pixel"], other, ids, SEEN), guess) and torch.equal(target_other[SEEN], target[SEEN])


def test_the_diagnostic_learns_the_places_of_the_context(backbone):
    """With one window, the error must fall below that of the best prediction that ignores the place."""
    trainer = Trainer(CFG | {"lrs": {"high": 3e-3}, "predictors": ["pixel_high"], "seen": "high", "warmup": 0.05}, "cpu", **SHAPE)
    v = clip()
    context, target, _ = encode(backbone, v, CTX)
    losses = [trainer.step(s, 400, context, backbone.split(v, CTX), target) for s in range(400)]
    z = target[SEEN]
    assert float(losses[-1]["seen_high"]) < 0.7 * float((z - z.median(1, keepdim=True).values).abs().mean())


def test_configuration_of_the_third_encoder():
    old, new = (load_config(f"configs/twins_{m}_step2.yaml") for m in ("vjepa2", "vjepa21"))
    assert {k for k in new if new[k] != old[k]} == {"model", "checkpoint", "context"}


def test_configurations_of_the_seeds():
    for m, at in {"vjepa2": (6750, 7500), "videomae": (7500, 6750)}.items():
        old = load_config(f"configs/twins_{m}_step2.yaml")
        for seed in (1, 2):
            new = load_config(f"configs/twins_{m}_step2_seed{seed}.yaml")
            assert {k for k in new if new[k] != old[k]} == {"seed", "predictors", "keep"} | ({"seen"} if seed == 1 else set())
            assert new["seed"] == seed and new["predictors"] == dict(zip(("latent_low", "pixel_low"), at))


def test_every_predictor_is_trained_alone(backbone):
    both, one = Trainer(CFG, "cpu", **SHAPE), Trainer(CFG, "cpu", **SHAPE)
    one.stopped = {k: 0 for k in one.predictors if k != "pixel_low"}
    steps(both, backbone, 0, 2)
    assert set(steps(one, backbone, 0, 2)) == {"pixel_low"}
    assert same(both.predictors["pixel_low"], one.predictors["pixel_low"])


def test_a_loss_that_is_not_finite_stops_only_its_predictor(backbone):
    trainer = Trainer(CFG, "cpu", **SHAPE)
    with torch.no_grad():
        trainer.predictors["latent_high"].predictor_proj.bias.fill_(float("nan"))
    assert set(steps(trainer, backbone, 0, 1)) == {"latent_low", "pixel_high", "pixel_low"}
    assert trainer.stopped == {"latent_high": 0}


def test_training_lowers_the_loss(backbone):
    trainer = Trainer(CFG | {"lrs": {"high": 3e-3}}, "cpu", **SHAPE)
    v = clip()
    context, future, _ = encode(backbone, v, CTX)
    losses = [trainer.step(s, 120, context, backbone.split(v, CTX), future) for s in range(120)]
    assert all(float(losses[-1][k]) < 0.97 * float(losses[0][k]) for k in losses[0])


def test_mean_targets(backbone):
    x = frames(20)
    index = window_index([20], [0], LENGTH)
    mean = mean_targets(backbone, x, index, CTX, 2, "cpu")
    future = encode(backbone, normalise(x[torch.as_tensor(index)]), CTX)[1]
    for t in TARGETS:
        assert torch.allclose(mean[t], future[t].mean(0), atol=1e-5)


def test_clip_means_and_few_windows():
    e = np.zeros((4, 4, 33))
    e[:, :, 0] = np.array([1, 3, 5, 9])[:, None]
    assert clip_means(e, np.array([0, 0, 2, 2])).tolist() == [2, 7]
    clip_of = np.repeat([0, 3], [10, 2])
    index = np.arange(12)[:, None]
    assert few_windows(index, clip_of)[:, 0].tolist() == [0, 3, 6, 9, 10, 11]
