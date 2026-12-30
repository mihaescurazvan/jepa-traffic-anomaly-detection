import numpy as np
import pytest
import torch

from tad.future import window_index
from tad.twins import TARGETS, make_predictor, measure
from tests.test_twins import SHAPE
from tests.test_vjepa2 import CTX, LENGTH, SIZE, frames, small_videomae, small_vjepa2
from twins_order import ORIGINAL, fixed_permutation, measure_orders, orders, reading


@pytest.fixture(scope="module", params=[small_vjepa2, small_videomae], ids=["vjepa2", "videomae"])
def backbone(request):
    return request.param().requires_grad_(False)


@pytest.fixture(scope="module")
def twins():
    return {(t, 0): make_predictor(t, SIZE, 0, **SHAPE).eval() for t in TARGETS}


def test_the_orders_are_those_of_the_protocol():
    assert (fixed_permutation(8) + 1).tolist() == [7, 3, 8, 5, 6, 2, 1, 4]
    assert orders(8)["reversed"].tolist() == [7, 6, 5, 4, 3, 2, 1, 0]
    assert all(sorted(o) == list(range(8)) for o in orders(8).values())


def test_the_original_order_gives_the_errors_of_the_training(backbone, twins):
    x, index = frames(40), window_index([40], [0], LENGTH)
    own = backbone.targets_see_future
    e = measure_orders(backbone, twins, x, index, CTX, 4, "cpu", original=own)
    saved = measure(backbone, {f"{t}_low": m for (t, _), m in twins.items()}, x, index, CTX, 4, "cpu", controls=True)
    assert set(e[ORIGINAL]) == {f"{t}_{k}" for t in TARGETS for k in ("seed0", "average")} | ({"latent_original"} if own else set())
    for t in TARGETS:
        for mine, other in ((f"{t}_seed0", f"{t}_low"), (f"{t}_average", f"{t}_average")):
            np.testing.assert_allclose(e[ORIGINAL][mine][:, 0], saved[other].mean(1), rtol=1e-5)
    if own:
        with torch.no_grad():
            surprise = backbone.errors(torch.cat([clip_of(x, i) for i in index[:2]]), CTX)["surprise"].mean((1, 2, 3))
        np.testing.assert_allclose(e[ORIGINAL]["latent_original"][:2, 0, 0], surprise, rtol=1e-5)


def clip_of(x, row):
    from tad.future import normalise
    return normalise(x[torch.as_tensor(row)][None])


def test_only_the_context_changes(backbone, twins):
    """The changed order equals a window whose context frames were moved, with the target of the original window."""
    x, index = frames(16), np.arange(16)[None]
    e = measure_orders(backbone, twins, x, index, CTX, 1, "cpu")
    for name in ("reversed", "permuted"):
        for k in e[ORIGINAL]:
            assert not np.allclose(e[name][k], e[ORIGINAL][k], rtol=1e-6), (name, k)
    moved = np.r_[orders(CTX)["permuted"], np.arange(CTX, 16)][None]
    other = measure_orders(backbone, twins, x, moved, CTX, 1, "cpu")[ORIGINAL]
    # the cubes of the later pixels do not depend on the context, so here both ways are the same
    for k in ("pixel_seed0", "pixel_average"):
        np.testing.assert_allclose(other[k], e["permuted"][k], rtol=1e-5)


def test_equal_context_frames_have_no_order(backbone, twins):
    x = frames(16)
    x[:CTX] = x[0]
    e = measure_orders(backbone, twins, x, np.arange(16)[None], CTX, 1, "cpu")
    for name in ("reversed", "permuted"):
        for k in e[ORIGINAL]:
            np.testing.assert_array_equal(e[name][k], e[ORIGINAL][k])


def test_reading_needs_the_whole_interval():
    up, flat, down = (2, 1, 3), (0.5, -1, 2), (-2, -3, -1)
    assert reading(up, down).startswith("uses the order, and") and "no loss" in reading(up, flat)
    assert reading(flat, flat).startswith("no use") and reading(flat, down).startswith("unexpected")
