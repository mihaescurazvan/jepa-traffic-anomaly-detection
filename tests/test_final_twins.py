from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from final_scores import allow_test, final_methods, read
from final_table import MAIN, verdict
from final_table import TITLES as EARLIER
from final_twins import PENDING, errors_of, listed_files, scores_of, twin_methods
from final_twins_table import UNKNOWN, WORDING, alarm_row, comparisons, conclusions, held, title
from tad.config import load_config
from tad.data.dota import Clip
from tad.future import window_index
from tad.reconstruction import MAIN as FIRST_SCORE
from tad.twins import TARGETS, make_predictor, measure, score_variants
from tests.conftest import ROOT
from tests.test_twins import SHAPE
from tests.test_vjepa2 import CTX, SIZE, frames, small_vjepa2
from twins_seeds import CHOSEN, SEEDS, run_of

LIST, METHODS = read("final_twins", ROOT / "configs"), twin_methods(ROOT / "configs")


def test_the_list_holds_the_twelve_chosen_twins():
    main = {n: m for n, m in METHODS.items() if m["role"] == "main"}
    assert len(main) == 12 == len({m["sha256"] for m in main.values()}) and all(len(m["sha256"]) == 64 for m in main.values())
    assert {(m["group"], m["target"]): m["score"] for m in main.values()} == CHOSEN
    for m in main.values():
        seeds = load_config(ROOT / f"configs/{run_of(m['group'], 1).name}.yaml")
        assert m["step"] == seeds["predictors"][f"{m['target']}_low"]
        assert m["weights"].startswith(f"{run_of(m['group'], m['seed'])}/") and f"_{m['target']}_low.pt" in m["weights"]
    assert {m["seed"] for m in main.values()} == set(SEEDS)
    assert "vjepa21" not in LIST["encoders"] and set(LIST["controls"]["constant"]) == set(LIST["encoders"])


def test_the_encoders_are_those_of_the_first_test_run():
    models = yaml.safe_load((ROOT / "configs" / "final_frozen.yaml").read_text())["models"]
    for e, m in LIST["encoders"].items():
        assert (m["weights"], m["sha256"]) == (models[e]["weights"], models[e]["sha256"])
        cfg = load_config(ROOT / m["config"])
        assert (cfg["model"], cfg["checkpoint"], cfg["step"]) == (e, m["weights"], 2)


def test_every_twin_has_its_controls_and_the_same_scores():
    for e in LIST["encoders"]:
        for t in TARGETS:
            own = METHODS[f"{e}_{t}_seed0"]["score"]
            for n in ("average", "copy", "constant", *(f"untrained_seed{s}" for s in range(5))):
                assert METHODS[f"{e}_{t}_{n}"]["score"] == own
    same = {n: m["score"] for n, m in METHODS.items() if m["role"] == "same score"}
    assert same == {f"vjepa2_{t}_{s}_seed{i}": s for t, s in (("latent", "max_s1"), ("pixel", "mean_s1")) for i in SEEDS}
    assert not set(METHODS) & set(final_methods(ROOT / "configs"))


def test_the_test_split_needs_a_complete_list_and_is_scored_once(tmp_path):
    names = [n for n, m in METHODS.items() if m["group"] == "vjepa2"]
    allow_test(names, ["vjepa2"], tmp_path, True, False, "abc1234")
    with pytest.raises(SystemExit, match="needs --test-run"):
        allow_test(names, ["vjepa2"], tmp_path, False, False, "abc1234")
    (tmp_path / f"{names[0]}.npz").touch()
    with pytest.raises(SystemExit, match="already scored"):
        allow_test(names, ["vjepa2"], tmp_path, True, True, "abc1234")
    files = listed_files("vjepa2", {n: METHODS[n] for n in names}, ROOT / "configs")
    assert {"encoder", "constant"} < set(files) and len(files) == 2 + 12        # 3 seeds x 2 targets x 2 scores
    assert all(len(f["sha256"]) == 64 or f["sha256"] == PENDING for f in files.values())


def test_scores_are_those_of_the_training_code(tmp_path):
    """Also with a clip shorter than the window, which has no score and does not change the others."""
    backbone, lengths = small_vjepa2().requires_grad_(False), np.array([37, 26, 40])
    offset = np.r_[0, np.cumsum(lengths)[:-1]]
    clips = [Clip(f"c{i}", int(n), 5, 10, "", False, "") for i, n in enumerate(lengths)]
    target = SimpleNamespace(clips=clips, lengths=lengths, offset=offset, frames=frames(int(lengths.sum())))
    cfg = {"length": 16, "n_ctx": CTX, "step": 2}
    twins = {f"{t}_seed0": make_predictor(t, SIZE, 0, **SHAPE).eval() for t in TARGETS}
    constant = {"latent": torch.zeros(64, 48), "pixel": torch.zeros(64, 1536)}
    methods = {f"{k}_{v}": {"key": k, "score": v} for v in ("mean_s1", "max_s1")
               for k in (*twins, *(f"{t}_{c}" for t in TARGETS for c in ("average", "copy", "constant")))}
    out = scores_of(methods, target, cfg, lambda index: errors_of(backbone, twins, constant, target, index, cfg, "cpu", tmp_path))
    assert out.keys() == methods.keys()
    for i in (0, 2):
        x, n = target.frames[offset[i]:offset[i] + lengths[i]], int(lengths[i])
        index = window_index([n], [0], 16, 2)
        saved = measure(backbone, twins, x, index, CTX, 4, "cpu", constant=constant, controls=True)
        for name, m in methods.items():
            np.testing.assert_allclose(out[name][f"c{i}"], score_variants(saved[m["key"]], index, [n], [0])[m["score"]][0], rtol=1e-4)
    assert all(np.isnan(s["c1"]).all() and len(s["c1"]) == 26 for s in out.values())


def test_comparisons_are_those_of_the_protocol():
    pairs, known = comparisons(), {title(m["method"]) for m in METHODS.values()}
    assert pairs["main"] == [("vjepa2 latent", "vjepa2 pixel")] and pairs["encoder"] == [("videomae latent", "videomae pixel")]
    assert pairs["prediction"] == [(f"{e} {t}", f"{e} {t} average") for e in ("vjepa2", "videomae") for t in TARGETS]
    assert pairs["same score"] == [("vjepa2 latent", "vjepa2 pixel, mean_s1"), ("vjepa2 latent, max_s1", "vjepa2 pixel")]
    assert {b for _, b in pairs["earlier"]} == {"anomaly_frequency", "HOF + GMM", "future frame, 3 seeds", "vjepa2 surprise"}
    assert {x for g, v in pairs.items() if g != "earlier" for p in v for x in p} == known
    assert not known & set(EARLIER.values())                                    # no title stands for two methods
    assert FIRST_SCORE == "mean_s1"


def test_the_wording_covers_every_verdict():
    kinds = ("better", "worse", "cannot say")
    assert set(WORDING) == {(a, b) for a in kinds[:2] for b in kinds}


def test_conclusions_follow_the_rules():
    pairs = {"main": [("a", "b")], "encoder": [("c", "d")], "prediction": [("a", "a average")], "same score": [("a", "b, mean_s1")]}

    def sets(main, control, prediction):
        diff = {"a - b": main, "c - d": control, "a - a average": prediction, "a - b, mean_s1": [(-1, -2, 0)] * 2}
        diff |= {f"{t} - anomaly_frequency": [(1, 0.5, 2)] * 2 for t in "abcd"}
        return [{"diff": {k: {MAIN: v[i]} for k, v in diff.items()}} for i in (0, 1)]
    up, flat, down = (2, 1, 3), (0.5, -1, 2), (-2, -3, -1)
    published, value = {"method": "X", "auc_minmax": 76.6}, {t: (77, 0) if t == "a" else (70, 0) for t in "abcd"}

    def say(*s):
        return "\n".join(conclusions(sets(*s), "test", pairs, published, value))
    text = say((up, flat), (flat, flat), (up, flat))
    assert WORDING["better", "cannot say"] in text and "The common frames do not agree" in text and "another one" in text
    assert "a: the prediction is not shown to help" in text                    # not above zero on the common frames
    assert "77.0, above 76.6" in text and "70.0, not above" in text and "indicative" not in text
    assert "a: the prediction helps" in say((up, up), (up, up), (up, up))
    assert UNKNOWN in say((flat, flat), (up, up), (up, up)) and WORDING["worse", "better"] in say((down, down), (up, up), (up, up))
    assert verdict(up) == "better"


def test_alarms_by_hand():
    assert held(np.array([1.0, 3, 2, 5]), 2).tolist() == [-np.inf, 1, 2, 2] and np.isinf(held(np.ones(2), 5)).all()
    # 600 normal frames after the first 30: one minute; 100 different values, so 10% are above 89
    clip = Clip("a", 700, 630, 660, "", False, "a")
    base = np.r_[np.zeros(30), np.arange(600) % 100, np.zeros(70)].astype(float)
    r = alarm_row([[base]], [[base]], [clip], [clip], 30, 10)
    assert r["false_alarms"] == pytest.approx(10) and r["per_minute"] == 6 and r["detected"] == 0
    # the last run goes on into the anomaly: still one alarm, which started before it
    x = base.copy()
    x[630:633] = 100
    r = alarm_row([[x]], [[base]], [clip], [clip], 30, 10)
    assert r["per_minute"] == 6 and r["recall"] == pytest.approx(10) and r["delay"] == 0
    five = alarm_row([[x]], [[base]], [clip], [clip], 30, 10, frames=5)
    assert five["false_alarms"] == pytest.approx(6) and five["per_minute"] == 6
    assert alarm_row([[x]], [[base]], [clip], [clip], 30, 10, frames=14)["false_alarms"] == 0
