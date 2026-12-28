import numpy as np
import pytest

from twins_choice import best_step, choose_frame_step, choose_trial, falls, onset, run_with

NOISE = np.random.default_rng(0).normal(0, 1, 500)


def test_fall_between_the_last_evaluations_with_a_constant_rate():
    errors = {600: 0.55, 5250: 0.53, 6000: 0.50, 6750: 0.49, 7500: 0.40}
    log = {"config": {"steps": 7500, "warmup": 0.05, "eval_every": 750},
           "points": [{"step": s, "rows": {"latent_high": {"dev": [e, e]}}} for s, e in errors.items()]}
    assert falls(log)["latent_high"] == pytest.approx(2)


def test_best_step_takes_the_first_of_equal_values():
    log = {"points": [{"step": s, "rows": {"a": {"scores": {"mean_s1": {"auc_onset": v}}}}}
                      for s, v in ((750, 60), (1500, 62), (2250, 62))]}
    assert best_step(log, "a") == 1500


def test_a_tie_goes_to_the_low_rate_and_then_to_the_simpler_score():
    trials = {("high", "mean_s1"): (60.0, 60 + NOISE), ("low", "max_s5"): (59.5, 59.5 + NOISE[::-1]),
              ("low", "mean_s5"): (59.6, 59.6 + NOISE[::-1]), ("low", "mean_s1"): (50.0, 50 + NOISE)}
    assert choose_trial(trials) == (("low", "mean_s5"), ("high", "mean_s1"), 3)


def test_frame_step_two_only_if_clearly_better():
    assert choose_frame_step({1: 60, 2: 61}, {1: 60 + NOISE, 2: 61 + NOISE[::-1]})[0] == 1
    assert choose_frame_step({1: 60, 2: 61}, {1: 60 + NOISE, 2: 61 + NOISE})[0] == 2
    assert choose_frame_step({1: 61, 2: 60}, {1: 61 + NOISE, 2: 60 + NOISE})[0] == 1


def test_onset_on_common_frames():
    labels = [np.r_[np.zeros(n), np.ones(10), np.zeros(30 - n)].astype(int) for n in (10, 15, 20, 25)]
    rng = np.random.default_rng(1)
    scores = [np.where(np.arange(40) < 5, np.nan, rng.random(40)) for _ in labels]
    value, boot = onset((scores, labels, 0, [np.ones(4), np.array([2.0, 0, 1, 1])]))
    assert boot[0] == value != boot[1]
    onset((scores, labels, 5, [np.ones(4)]))
    with pytest.raises(ValueError):
        onset((scores, labels, 3, [np.ones(4)]))


def test_errors_of_a_continued_run(tmp_path):
    log = {"continued": {"run": "first", "step": 6750}}
    run = tmp_path / "second"
    assert run_with(run, 6750, log) == tmp_path / "first/errors_step006750.npz"
    assert run_with(run, None, log) == tmp_path / "first/errors_controls.npz"
    assert run_with(run, 7500, log) == run / "errors_step007500.npz"
    assert run_with(run, None, {}) == run / "errors_controls.npz"
