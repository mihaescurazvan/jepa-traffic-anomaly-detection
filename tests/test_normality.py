import subprocess
import sys

import numpy as np
import pytest

from normality_scores import pool_regions, smooth, training_picks
from tad.classic.descriptors import SIZES, describe, hof, hog, l2_hys, mbh, orientation_histograms, pixels
from tad.classic.normality import MODELS, score_settings
from tad.data.dota import Clip
from tad.eval.metrics import Evaluator
from tests.conftest import ROOT
from tests.test_classic import H, W, texture, translation, with_object


def test_orientation_votes():
    one, zero = np.ones((H, W)), np.zeros((H, W))
    h = orientation_histograms(one, zero, signed=True)
    assert np.allclose(h[:, 0], 1) and np.allclose(h[:, 1:], 0)
    # opposite directions differ only with signed orientations
    assert not np.allclose(orientation_histograms(-one, zero, signed=True), h)
    assert np.allclose(orientation_histograms(-one, zero, signed=False), orientation_histograms(one, zero, False))
    # the votes of a pixel add up to its magnitude
    assert np.allclose(orientation_histograms(3 * one, 4 * one, signed=True).sum(1), 5)


def test_hog_finds_the_direction_of_edges():
    img = np.zeros((H, W, 3), np.uint8)
    img[:, W // 2 + 5:, 1] = 200  # vertical edge, only in one colour channel
    h = hog(img).reshape(4, 8, 4, 9).sum((0, 2))
    assert h.sum(1).argmax() == 4 and h[4].argmax() == 0


def test_mbh_ignores_a_uniform_motion_but_hof_does_not():
    flow = np.full((H, W, 2), 3, np.float32)
    assert np.allclose(mbh(flow), 0) and hof(flow).max() > 1
    flow[64:128, 224:280] = -3
    assert mbh(flow).sum(1).max() > 0


def test_descriptor_sizes_and_missing_homography():
    d = describe(*translation(2))
    assert {k: v.shape for k, v in d.items()} == {k: (32, n) for k, n in SIZES.items()}
    flat = np.full((H, W, 3), 90, np.uint8)
    assert np.isnan(describe(flat, flat)["hof_res"]).all()


def test_l2_hys():
    v = np.random.default_rng(0).random((5, 36)) * 100
    a = l2_hys(v, 1e-3)
    assert np.allclose(np.linalg.norm(a, axis=1), 1, atol=1e-3)
    assert np.allclose(a, l2_hys(10 * v, 1e-3), atol=1e-4)  # contrast does not matter
    assert np.linalg.norm(l2_hys(np.full((1, 36), 1e-6), 1.0)) < 0.1  # empty regions stay close to zero


@pytest.mark.parametrize("model, setting", [(m, s) for m in MODELS for s in MODELS[m]])
def test_models_rank_outliers_higher(model, setting):
    rng = np.random.default_rng(0)
    mix = rng.normal(size=(3, 12))
    normal = rng.normal(size=(3000, 3)) @ mix + 0.1 * rng.normal(size=(3000, 12))
    test = rng.normal(size=(200, 3)) @ mix + 0.1 * rng.normal(size=(200, 12))
    m = MODELS[model][setting]().fit(normal)
    assert np.median(m.score(test + 5)) > np.percentile(m.score(test), 95)


def test_object_against_the_traffic_is_abnormal():
    normal = [describe(f[t - 1], f[t])["hof_res"] for f in (translation(8, 5, 2), translation(8, 3, 1))
              for t in range(1, 8)]
    x = np.concatenate(normal)
    f = with_object(4)
    s = MODELS["knn"]["k1"]().fit(x).score(describe(f[2], f[3])["hof_res"])
    assert s.argmax() in (1 * 8 + 4, 1 * 8 + 5)  # the object covers these regions


def test_training_frames_are_normal_and_smoothing_is_causal():
    clips = [Clip("a_000001", 50, 30, 40, "turning", True, "a"), Clip("b_000001", 20, 4, 9, "turning", True, "b"),
             Clip("c_000001", 20, 0, 9, "turning", True, "c")]
    picks = training_picks(clips, 10)
    assert [len(p) for p in picks] == [10, 3, 0]
    assert all(p.min() >= 1 and p.max() < c.start for p, c in zip(picks, clips) if len(p))
    s = np.r_[np.nan, np.arange(9.0)]
    assert np.isnan(smooth(s, 5)[0]) and smooth(s, 5)[1] == 0 and smooth(s, 5)[7] == np.mean([2, 3, 4, 5, 6])


def test_onset_auc_ignores_frames_after_the_anomaly():
    labels = [np.r_[np.zeros(40), np.ones(30), np.zeros(30)].astype(int) for _ in range(30)]
    starts = np.random.default_rng(0).integers(0, 30, 30)
    labels = [np.roll(y, -k) for y, k in zip(labels, starts)]
    rng = np.random.default_rng(1)
    # motion that says nothing about the anomaly, but stops after it
    scores = [rng.random(100) - 10 * (np.arange(100) > np.flatnonzero(y).max()) for y in labels]
    m = Evaluator(scores, labels)()
    assert m["auc_position"] > 60 and m["auc_onset"] == pytest.approx(50, abs=4)


def test_pooling_uses_the_valid_regions():
    s = np.array([[1.0, 2, 3, 6], [np.nan, 2, 3, 7], [np.nan, np.nan, np.nan, 9]])
    assert np.allclose(pool_regions(s, "mean")[:2], [3, 4]) and np.isnan(pool_regions(s, "mean")[2])
    assert np.allclose(pool_regions(s, "max")[:2], [6, 7])
    assert np.allclose(pool_regions(s, "top3")[:2], [11 / 3, 4])


def test_shared_neighbour_search_matches_the_definition():
    rng = np.random.default_rng(0)
    bank, x = rng.normal(size=(500, 8)), rng.normal(size=(50, 8))
    d = np.sort(np.linalg.norm(x[:, None] - bank[None], axis=-1), axis=1)
    for (setting, s), k in zip(score_settings("knn", ["k1", "k5"], bank, x, chunk=7), (1, 5)):
        assert np.allclose(s, d[:, :k].mean(1))
        assert np.allclose(s, MODELS["knn"][setting]().fit(bank).score(x))


def test_reduced_pixels_of_a_region():
    first, second = np.zeros((H, W, 3), np.uint8), np.full((H, W, 3), 10, np.uint8)
    second[: H // 4, W // 8: W // 4] = 200  # row 0, column 1 of the 4x8 regions
    v = pixels(first, second)
    assert v.shape == (32, 72) and (v[:, :36] == 0).all()
    assert (v[1, 36:] == 200).all() and (np.delete(v, 1, 0)[:, 36:] == 10).all()


def test_reduced_pixels_are_not_for_the_test_split():
    done = subprocess.run([sys.executable, "normality_scores.py", "--split", "test", "--test-run", "--pixels"], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode != 0 and "after the test run" in done.stderr
