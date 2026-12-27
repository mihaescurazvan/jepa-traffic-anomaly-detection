import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from tad.data.dota import Clip, load_split
from evaluate import Report, parse
from tad.eval.metrics import (Alarms, AveragePrecision, Evaluator, WeightedAUC, alarm_threshold, bootstrap, fill_missing,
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


def test_average_precision_by_hand():
    ap = AveragePrecision(np.array([4, 3, 2, 1.0]), np.array([1, 0, 1, 0]))
    assert ap(np.ones(4)) == pytest.approx(100 * (1 / 1 + 2 / 3) / 2)         # precision at each of the two positives
    # the clip of the first two frames drawn twice: 2 positives of 2 alarms, then 3 of 5
    assert ap(np.array([2, 2, 1, 1.0])) == pytest.approx(100 * (2 * 2 / 2 + 3 / 5) / 3)
    assert ap(np.array([0, 0, 1, 1.0])) == 100
    # equal scores enter together, so a constant score gets the share of positives
    assert AveragePrecision(np.zeros(4), np.array([1, 0, 0, 0]))(np.ones(4)) == 25


def test_average_precision_as_in_scikit_learn():
    rng = np.random.default_rng(0)
    s, y, w = rng.integers(0, 20, 300).astype(float), rng.integers(0, 2, 300), rng.integers(0, 4, 300).astype(float)
    assert AveragePrecision(s, y)(w) == pytest.approx(100 * average_precision_score(y, s, sample_weight=w))


def test_alarms_by_hand():
    clips = [Clip("a_000001", 6, 2, 5, "turning", True, "a"), Clip("b_000001", 5, 2, 4, "turning", True, "b"),
             Clip("c_000001", 4, 1, 3, "turning", True, "c")]
    s = [np.array([0, 1, 0, 1, 1, 0.0]), np.array([0, 0, 1, 0, 1.0]), np.array([0, 0, 0, 1.0])]
    m = Alarms(s, clips, 0.5)
    # inside: 2 of 3, 1 of 2, 0 of 2; before: 1 of 2, 0 of 2, 0 of 1; alarms: 3, 2, 1; delays: 1, 0, none
    assert m() == pytest.approx({"recall": 300 / 7, "precision": 50, "false_alarms": 20, "delay": 0.5,
                                 "detected": 200 / 3})
    # the first clip drawn twice, the last one not at all; delays 1, 1, 0
    assert m(np.array([2, 1, 0.0])) == pytest.approx({"recall": 100 * 5 / 8, "precision": 100 * 5 / 8,
                                                      "false_alarms": 100 * 2 / 6, "delay": 1, "detected": 100})
    assert np.isnan(Alarms(s, clips, 2)()["delay"]) and Alarms(s, clips, 2)()["detected"] == 0


def test_threshold_uses_only_the_frames_before_the_anomaly():
    clips = [Clip("a_000001", 9, 6, 8, "turning", True, "a"), Clip("b_000001", 7, 5, 6, "turning", True, "b")]
    s = [np.array([0, 1, 2, 3, 4, 5, 99, 99, 99.0]), np.array([6, 7, 8, 9, 10, 99, 99.0])]
    assert alarm_threshold(s, clips) == pytest.approx(9)                      # 0 ... 10, one of eleven is above
    assert Alarms(s, clips, 9)()["false_alarms"] == pytest.approx(100 / 11)


def test_report_keeps_the_auc_and_averages_the_seeds():
    clips = [Clip(f"{i}_000001", 40, 8 + 2 * i, 25 + i, "turning", True, str(i)) for i in range(6)]
    labels, rng = [c.labels for c in clips], np.random.default_rng(0)
    a, b = ([y + rng.normal(0, 1, len(y)) for y in labels] for _ in range(2))
    w = np.array([1, 0, 2, 1, 1, 1.0])
    one, two = (Report([s], labels, clips, [alarm_threshold(s, clips)]) for s in (a, b))
    both = Report([a, b], labels, clips, [alarm_threshold(a, clips), alarm_threshold(b, clips)])
    assert {k: one(w)[k] for k in Evaluator(a, labels)(w)} == Evaluator(a, labels)(w)
    assert both(w) == pytest.approx({k: (one(w)[k] + two(w)[k]) / 2 for k in one(w)})
    assert "recall" not in Report([a], labels, clips, None)()                 # a dataset without a development split
    assert parse("x=a.npz,b.npz") == ("x", ["a.npz", "b.npz"]) and parse("a.npz") == (None, ["a.npz"])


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
