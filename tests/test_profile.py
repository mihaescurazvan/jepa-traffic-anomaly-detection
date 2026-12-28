import numpy as np
import pytest

from clips_figure import pick
from score_profile import (AFTER, FIRST, SPAN, Parts, after_end, aligned, analyse, average, donors,
                           moved_labels, null_round, rise, scale, standardise)
from tad.data.dota import Clip
from tad.eval.metrics import Evaluator


def clip(i, n=150, start=60, end=90):
    return Clip(f"c{i}", n, start, end, "x", i % 2 == 0, f"source{i // 2}")


@pytest.fixture
def clips():
    rng = np.random.default_rng(0)
    return [clip(i, 150 + int(rng.integers(20)), 55 + int(rng.integers(10)), 85 + int(rng.integers(10))) for i in range(20)]


def weights(n, k=200):
    return np.random.default_rng(1).multinomial(n, np.full(n, 1 / n), k).astype(float)


def test_alignment_leaves_out_missing_scores():
    s = np.r_[np.full(3, np.nan), np.arange(3, 10)].astype(float)
    np.testing.assert_array_equal(aligned([s], [4], (-3, 7))[0], [np.nan, np.nan, 3, 4, 5, 6, 7, 8, 9, np.nan, np.nan])


def test_mean_without_missing_scores():
    rows = np.array([[1, np.nan], [3, 5.0], [np.nan, np.nan]])
    np.testing.assert_array_equal(average(rows, np.array([[1, 1, 1], [3, 1, 0], [0, 0, 1.0]])), [[2, 5], [1.5, 5], [np.nan, np.nan]])


def test_scale_comes_from_the_frames_before_the_anomaly(clips):
    rng = np.random.default_rng(0)
    s = standardise([rng.normal(3, 2, c.num_frames) + 100 * c.labels for c in clips], clips)
    normal = np.concatenate([x[FIRST:c.start] for x, c in zip(s, clips)])
    assert abs(normal.mean()) < 1e-9 and abs(normal.std() - 1) < 1e-9


@pytest.mark.parametrize("delay", [-5, 0, 8])
def test_time_of_a_known_rise(clips, delay):
    rng = np.random.default_rng(0)
    scores = [rng.normal(0, 0.05, c.num_frames) + 3 * (np.arange(c.num_frames) >= c.start + delay) for c in clips]
    r = rise(aligned(scores, [c.start for c in clips], SPAN["start"]), weights(len(clips)))
    assert r["begins"] == r["half"][0] == delay / 10
    assert abs(r["height"][0] - 3) < 0.2


def test_no_rise_of_a_constant_score(clips):
    r = rise(aligned([np.ones(c.num_frames) for c in clips], [c.start for c in clips], SPAN["start"]), weights(len(clips)))
    assert np.isnan(r["begins"])


def test_level_after_the_end_and_window_length(clips):
    """A score that is high as long as a window of 31 frames touches the anomaly."""
    scores = [((np.arange(c.num_frames) >= c.start) & (np.arange(c.num_frames) < c.end + 30)).astype(float) for c in clips]
    level = dict(zip(AFTER, after_end(scores, clips).T))
    assert (level["last 1 s inside"] == 1).all() and (level["0-1.5 s after"] == 1).all()
    assert (level["1.6-3.0 s after"] > 0.9).all() and (level["3.1-4.0 s after"] == 0).all()
    assert np.isnan(after_end([np.ones(100)], [clip(0, 100, FIRST + 4, 60)])).all()


@pytest.mark.parametrize("first", [0, FIRST])
def test_parts_add_up_to_the_standard_auc(clips, first):
    rng = np.random.default_rng(0)
    scores = [rng.normal(size=c.num_frames).round(1) + 0.5 * c.labels for c in clips]
    masked = [np.where(np.arange(len(s)) < first, np.nan, s) for s in scores]
    for w in (np.ones(len(clips)), weights(len(clips), 1)[0]):
        assert abs(Parts(scores, clips, first)(w)["all"][0] - Evaluator(masked, [c.labels for c in clips])(w)["auc"]) < 1e-9


def test_donors_and_moved_labels(clips):
    sources = [c.source for c in clips]
    for seed in range(20):
        order = donors(sources, np.random.default_rng(seed))
        assert sorted(order) == list(range(len(clips))) and all(sources[i] != sources[j] for i, j in enumerate(order))
    y = clip(0, 100, 40, 60).labels
    np.testing.assert_array_equal(moved_labels(y, 100), y)
    np.testing.assert_array_equal(np.flatnonzero(moved_labels(y, 200)), np.arange(80, 120))
    np.testing.assert_array_equal(np.flatnonzero(moved_labels(y, 50)), np.arange(20, 30))


def test_null_removes_a_real_signal_but_not_the_position():
    rng = np.random.default_rng(0)
    varied = []
    for i in range(60):
        start = int(rng.integers(10, 100))
        varied.append(clip(i, 150, start, start + 30))
    methods = {"signal": [[rng.normal(size=c.num_frames) + 3 * c.labels for c in varied]],
               "middle": [[-np.abs(np.arange(150) - 75.0) for _ in varied]]}
    true = null_round((methods, varied, 0, None))
    rounds = [null_round((methods, varied, 0, s)) for s in range(20)]
    null = {k: np.mean([r[k] for r in rounds], axis=0) for k in methods}
    # the standard AUC keeps what the position gives; the one inside intervals of position goes to chance
    assert true["signal"][3] > 95 and abs(null["signal"][3] - 50) < 3
    assert abs(null["middle"][0] - true["middle"][0]) < 1e-9


def test_whole_analysis(clips):
    rng = np.random.default_rng(0)
    names = ("HOF + GMM", "V-JEPA 2 surprise", "V-JEPA 2 context average", "V-JEPA 2 surprise, step 1")
    methods = {k: [[np.where(np.arange(c.num_frames) < 20, np.nan, rng.normal(size=c.num_frames) + c.labels) for c in clips]] for k in names}
    r = analyse(methods, clips, weights(len(clips), 50))
    own = r["profile"]["start"]["methods"]["HOF + GMM"]
    assert own["same"]["clips"].min() == own["same"]["clips"].max() and own["own"]["clips"].max() <= len(clips)
    assert abs(sum(r["parts"][0]["pairs"].values()) - 100) < 1e-9


def test_scale_of_another_split_and_a_clip_without_a_score(clips):
    rng = np.random.default_rng(0)
    names = ("HOF + GMM", "V-JEPA 2 surprise", "V-JEPA 2 context average", "V-JEPA 2 surprise, step 1")
    short = Clip("short", 26, 10, 20, "x", True, "s")
    methods = {k: [[*(rng.normal(5, 2, c.num_frames) + c.labels for c in clips), np.full(26, np.nan)]] for k in names}
    own = {k: [(*scale(v[0][:-1], clips), 5.0)] for k, v in methods.items()}
    a = analyse(methods, [*clips, short], weights(len(clips) + 1, 20), own)
    b = analyse({k: [v[0][:-1]] for k, v in methods.items()}, clips, weights(len(clips), 20))
    for part in ("start", "end"):
        x, y = (r["profile"][part]["methods"]["HOF + GMM"]["same"]["mean"] for r in (a, b))
        np.testing.assert_allclose(x, y)
    assert abs(a["parts"][FIRST]["auc"]["HOF + GMM"]["all"][0] - b["parts"][FIRST]["auc"]["HOF + GMM"]["all"][0]) < 1e-9


def test_clips_of_the_figure_follow_the_rule():
    auc = np.array([50, np.nan, 90, 10, 70, 30, 80, 20, 60, 40, 100, 0.0])
    assert [auc[i] for i in pick(auc)] == [90, 50, 10]
