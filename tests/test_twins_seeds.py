import numpy as np
import pytest

from twins_seeds import CHOSEN, mean_of, ratio, reading


def test_mean_of_the_metric_over_the_seeds():
    value, boot = mean_of([(60, np.array([59.0, 61])), (62, np.array([63.0, 61]))])
    assert value == 61 and boot.tolist() == [61, 61]


def test_ratio_of_the_mean_errors():
    b = np.random.default_rng(0).random(100) + 1
    assert ratio(b / 2, b) == pytest.approx((0.5, 0.5, 0.5))
    value, low, high = ratio(np.random.default_rng(1).random(100), b)
    assert low < value < high


def test_reading_follows_the_limits_of_the_protocol():
    assert reading(0.3, 0.5).startswith("at most 0.5") and reading(0.6, 0.8).startswith("between")
    assert reading(0.9, 1.1).startswith("at least 0.9")
    assert reading(0.4, 0.6).startswith("the interval crosses") and "at least" not in reading(0.4, 0.6)


def test_chosen_scores_are_those_of_the_table():
    rows = [r.split("|") for r in open("results/dota/twins_dev.md") if "low, " in r]
    assert {(r[1].strip(), r[2].strip()): r[3].split(",")[1].strip() for r in rows} == CHOSEN
