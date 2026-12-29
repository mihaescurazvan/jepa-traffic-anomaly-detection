import numpy as np
import pytest
import torch

from tad.future import window_index
from tad.twins import TARGETS, make_predictor
from tests.test_twins import SHAPE
from tests.test_vjepa2 import CTX, LENGTH, SIZE, frames, small_vjepa2
from twins_motion import change, compare, measure_change, partners, table


def test_change_by_hand():
    real, other = torch.randn(3, 5, 7), torch.randn(3, 5, 7)
    exact, half_size, still, opposite = (compare(g, real, other) for g in (real, real / 2, 0 * real, -real))
    assert torch.allclose(exact["size"], torch.ones(3)) and torch.allclose(exact["same"], torch.ones(3))
    assert torch.allclose(half_size["size"], torch.full((3,), 0.5)) and torch.allclose(half_size["same"], torch.ones(3))
    assert not still["size"].any() and not still["same"].any()
    assert torch.allclose(opposite["same"], -torch.ones(3))
    assert torch.allclose(compare(other, real, other)["other"], torch.ones(3))
    tokens = torch.arange(8.0).view(1, 8, 1)                              # 4 tubelets of 2 places
    assert change(tokens, 2).flatten().tolist() == [6, 6]


def test_partners_are_from_another_clip():
    clip = np.repeat([0, 2, 5], [4, 2, 7])
    other = partners(clip)
    assert (clip[other] != clip).all()
    assert other[:4].tolist() == [4, 4, 5, 5]


def test_a_perfect_prediction_follows_the_change():
    backbone, x = small_vjepa2().requires_grad_(False), frames(40)
    index = window_index([40], [0], LENGTH)
    twins = {("twin, seed 0", t): make_predictor(t, SIZE, 0, **SHAPE).eval() for t in TARGETS}
    rows = measure_change(backbone, twins, "latent", x, index, index[::-1].copy(), CTX, 4, "cpu")
    assert set(rows) == set(twins) | {("original", "latent")}
    assert all(np.isfinite(v).all() and len(v) == len(index) for r in rows.values() for v in r.values())
    # with itself as the other window, both cosines are the same
    same = measure_change(backbone, twins, "latent", x, index, index, CTX, 4, "cpu")
    for r in same.values():
        assert r["same"] == pytest.approx(r["other"], abs=1e-5)


def test_table():
    row = {"size": np.array([0.2, 0.4, 0.6]), "same": np.array([0.5, 0.5, 0.5]), "other": np.array([0.1, 0.1, 0.1])}
    line = table({"vjepa2": ({("original", "latent"): row}, np.array([0, 0, 1]))}).splitlines()[-1]
    assert "| 0.45 [0.30, 0.60] | 0.50 [0.50, 0.50] | 0.10 [0.10, 0.10] | 0.40 [0.40, 0.40] |" in line   # clips, not windows
