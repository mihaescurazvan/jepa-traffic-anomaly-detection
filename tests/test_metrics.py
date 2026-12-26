import numpy as np
import pytest

from tad.data.dota import Clip, load_split
from tad.eval.metrics import (Evaluator, WeightedAUC, bootstrap, detection_delay, false_alarm_rate, fill_missing,
                                   interval)
from tad.eval.position import position_baselines
from tad.scores import git_hash, load_scores, save_scores


def pairwise_auc(s, y):
    p, n = s[y == 1], s[y == 0]
    return 100 * np.mean((p[:, None] > n) + 0.5 * (p[:, None] == n))


def test_auc_with_ties_and_weights():
    rng = np.random.default_rng(0)
    s, y = rng.integers(0, 8, 200).astype(float), rng.integers(0, 2, 200)
    w = rng.integers(0, 4, 200)
    assert WeightedAUC(s, y)(np.ones(200))[0] == pytest.approx(pairwise_auc(s, y))
    assert WeightedAUC(s, y)(w.astype(float))[0] == pytest.approx(pairwise_auc(np.repeat(s, w), np.repeat(y, w)))


def test_missing_scores():
    s = fill_missing([[np.nan, np.nan, 3, np.nan, 5]])[0]
    assert s.tolist() == [3, 3, 3, 3, 5]
    labels = [np.array([0, 0, 1, 1])]
    assert Evaluator([np.array([np.nan, 1, 2, 3])], labels)()["auc"] == 100


@pytest.mark.parametrize("name, auc, clip, position", [
    ("random", 50.3, 50.2, 50.3), ("frame_index", 58.2, 57.1, 50.2),
    ("anomaly_frequency", 76.7, 81.2, 55.0), ("middle", 81.0, 83.8, 53.6)])
def test_position_baselines(annotations, name, auc, clip, position):
    train, val = load_split(annotations, "train"), load_split(annotations, "val")
    m = Evaluator(position_baselines(val, train)[name], [c.labels for c in val])()
    assert m["auc"] == pytest.approx(auc, abs=0.3)
    assert m["auc_clip"] == pytest.approx(clip, abs=0.3)
    assert m["auc_position"] == pytest.approx(position, abs=0.3)


def test_stratified_auc_keeps_a_real_signal(annotations):
    labels = [c.labels for c in load_split(annotations, "val")]
    rng = np.random.default_rng(0)
    m = Evaluator([y + rng.normal(0, 2, len(y)) for y in labels], labels)()
    assert m["auc"] == pytest.approx(63.7, abs=0.5)
    assert m["auc_position"] == pytest.approx(63.6, abs=0.5)


def test_bootstrap_is_paired_and_covers_the_estimate(annotations):
    val = load_split(annotations, "val")[:200]
    labels = [c.labels for c in val]
    ev = Evaluator(position_baselines(val, val)["middle"], labels)
    a, b = bootstrap([ev, ev], [c.name for c in val], n=50)
    assert np.array_equal(a["auc"], b["auc"])
    low, high = interval(a["auc"])
    assert low < ev()["auc"] < high


def test_alarms():
    clip = Clip("a_000001", 6, 2, 5, "turning", True, "a")
    s = [np.array([0, 1, 0, 1, 1, 0.0])]
    assert false_alarm_rate(s, [clip], 0.5) == 50
    assert detection_delay(s, [clip], 0.5) == (1, 100)


def test_scores_round_trip(tmp_path):
    clips = [Clip("a_000001", 3, 1, 2, "turning", True, "a")]
    save_scores(tmp_path / "x.npz", {"a_000001": [np.nan, 1, 2]}, {"seed": 0})
    assert np.isnan(load_scores(tmp_path / "x.npz", clips)[0][0])
    save_scores(tmp_path / "y.npz", {"a_000001": [1, 2]})
    with pytest.raises(ValueError):
        load_scores(tmp_path / "y.npz", clips)


def test_git_hash_without_a_repository(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")
    assert git_hash(tmp_path) == "unknown"
    (tmp_path / ".git_hash").write_text("abc1234-dirty\n")
    assert git_hash(tmp_path) == "abc1234-dirty"
