import csv
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

import final_scores as final
from final_scores import allow_test, compare, final_methods, score_frozen, verify_frames, verify_weights, write_check
from frozen_scores import measure, variants
from tad.data.dota import Clip
from tad.eval.metrics import fill_missing, normal_level
from tad.future import window_index
from tad.scores import save_scores
from tests.conftest import ROOT
from tests.test_frozen import bank_of, frames, model  # noqa: F401

METHODS = final_methods(ROOT / "configs")


def test_the_frozen_list_holds_the_chosen_configurations():
    with open(ROOT / "results" / "dota" / "frozen_dev_chosen.csv") as f:
        chosen = {(r["descriptor"], r["model"]): r["chosen"] for r in csv.DictReader(f)}
    for (m, kind), name in chosen.items():
        assert METHODS[f"{m}_{kind}"]["dev"] == f"scores/frozen_dev/{name}.npz"
        for control in ("average", "copy", "untrained_seed3") if kind == "surprise" else ():
            method = control.replace("_seed", "")
            assert METHODS[f"{m}_{control}"]["dev"] == f"scores/frozen_dev_controls/{name.replace('_surprise_', f'_{method}_')}.npz"
    first = METHODS["vjepa2_surprise_step1"]
    assert first["role"] == "secondary" and first["dev"] == METHODS["vjepa2_surprise"]["dev"].replace("_step2_", "_step1_")


def test_list_is_complete():
    roles = {}
    assert {m["group"] for m in METHODS.values()} == final.RUN.keys()
    for n, m in METHODS.items():
        roles.setdefault(m["role"], set()).add(n)
        assert m["group"] in final.RUN and ("sha256" in m) == ("weights" in m)
        assert "weights" not in m or len(m["sha256"]) == 64
    assert len({m["dev"] for m in METHODS.values()}) == len(METHODS)
    assert roles["literature check"] == {"anopred_full"} and roles["appendix"] == {"sparse_combinations"}
    assert sum(n.startswith("vjepa2_untrained") for n in roles["control"]) == 5
    assert {f"{m}_seed{s}" for m in ("convae", "future_frame") for s in range(3)} <= roles["main"]
    classic = yaml.safe_load((ROOT / "configs" / "final_classic.yaml").read_text())
    assert classic["methods"].keys() | classic["appendix"].keys() <= METHODS.keys()
    comparisons = yaml.safe_load((ROOT / "configs" / "final_test.yaml").read_text())["main_comparisons"]
    known = {m["method"] for m in METHODS.values()} | {"anomaly_frequency"}
    assert {comparisons["method"], *comparisons["against"]} <= known


def test_the_test_split_is_scored_once(tmp_path):
    def ask(test_run=True, after_failure=False, git="abc1234"):
        allow_test(["convae_seed0"], ["convae"], tmp_path, test_run, after_failure, git)
    ask()
    for wrong in ({"test_run": False}, {"git": "abc1234-dirty"}, {"git": "unknown"}):
        with pytest.raises(SystemExit):
            ask(**wrong)
    (tmp_path / "convae.started").touch()
    with pytest.raises(SystemExit, match="stopped before its end"):
        ask()
    ask(after_failure=True)
    (tmp_path / "convae_seed0.npz").touch()
    for after_failure in (False, True):
        with pytest.raises(SystemExit, match="already scored"):
            ask(after_failure=after_failure)


@pytest.mark.parametrize("command", [["final_scores.py", "--only", "convae"], ["classic_scores.py"], ["normality_scores.py"],
                                     ["literature_scores.py"]])
def test_no_script_scores_the_test_split_by_default(command):
    done = subprocess.run([sys.executable, *command, "--split", "test"], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode != 0 and "run once" in done.stderr


def test_other_weights_are_refused(tmp_path):
    (tmp_path / "a.pt").write_bytes(b"abc")
    m = {"weights": str(tmp_path / "a.pt"), "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}
    verify_weights({"a": m})
    with pytest.raises(ValueError):
        verify_weights({"a": m | {"sha256": "0" * 64}})


def test_missing_images_are_found_before_the_run(tmp_path):
    clip = Clip("c", 2, 1, 2, "", False, "c")
    (tmp_path / "c" / "images").mkdir(parents=True)
    for i in range(2):
        with pytest.raises(SystemExit):
            verify_frames([clip], tmp_path)
        (tmp_path / "c" / "images" / f"{i}.jpg").touch()
    verify_frames([clip], tmp_path)


def test_frozen_scores_are_those_of_the_development_code(model, tmp_path):  # noqa: F811
    """Also with a clip shorter than the window of step 2, which has no score and does not change the others."""
    lengths, bank = np.array([37, 26, 40]), bank_of(model)
    offset = np.r_[0, np.cumsum(lengths)[:-1]]
    clips = [Clip(f"c{i}", int(n), 5, 10, "", False, "") for i, n in enumerate(lengths)]
    target = SimpleNamespace(clips=clips, lengths=lengths, offset=offset, frames=frames(int(lengths.sum())))
    methods = {"surprise": ("surprise", 2, "tmean", "mean_s1"), "average": ("average", 2, "tmean", "mean_s1"),
               "u0": ("untrained0", 2, "tmean", "mean_s1"), "u1": ("untrained1", 2, "tmean", "mean_s1"),
               "knn": ("knn", 1, "k1", "mean_s1"), "first": ("surprise", 1, "tmean", "top3_s1")}
    methods = {n: dict(zip(("kind", "step", "setting", "score"), m)) | {"seed": int(n[1]) if n[0] == "u" else None} for n, m in methods.items()}
    cfg = {"length": 16, "n_ctx": 8}
    out = dict(score_frozen(model, target, bank, methods, cfg, "cpu", 4, tmp_path))
    assert out.keys() == methods.keys()
    for i in (0, 2):
        x, n = target.frames[offset[i]:offset[i] + lengths[i]], int(lengths[i])
        for step in (1, 2):
            index = window_index([n], [0], 16, step)
            saved = {tuple(k): s[0] for *k, s in variants(measure(model, x, index, bank, 8, 4, "cpu"), index, [n], [0])}
            for name, m in methods.items():
                if m["step"] == step:
                    np.testing.assert_allclose(out[name][f"c{i}"], saved[(m["kind"], m["setting"], *m["score"].split("_"))], rtol=1e-4)
    assert np.isnan(out["surprise"]["c1"]).all() and len(out["surprise"]["c1"]) == 26
    assert np.isfinite(out["knn"]["c1"][15:]).all()


def test_comparison_with_the_saved_scores():
    rng = np.random.default_rng(0)
    labels = [np.r_[np.zeros(30), np.ones(20), np.zeros(10)].astype(int) for _ in range(5)]
    saved = [np.r_[np.nan, rng.normal(size=59)] for _ in labels]
    assert compare(saved, saved, labels)["same"]
    assert compare([s + 1e-4 for s in saved], saved, labels)["same"]
    assert not compare([s + 0.1 for s in saved], saved, labels)["same"]
    assert not compare([np.r_[0, s[1:]] for s in saved], saved, labels)["same"]


def test_value_of_a_clip_without_a_score_comes_from_dev():
    dev = [Clip("a", 6, 3, 5, "", False, "a")]
    level = normal_level(fill_missing([[np.nan, 1, 2, 9, 9, 9]]), dev)
    assert level == 1
    filled = fill_missing([[np.nan] * 3, [np.nan, 4, 5]], level)
    np.testing.assert_array_equal(np.concatenate(filled), [1, 1, 1, 4, 4, 5])
    with pytest.raises(ValueError):
        fill_missing([[np.nan] * 3])


def test_check_of_a_group_fails_for_missing_or_other_scores(tmp_path):
    rng = np.random.default_rng(0)
    dev = [Clip(f"c{i}", 60, 30, 50, "", False, f"c{i}") for i in range(4)]
    saved = {c.name: rng.normal(size=60) for c in dev}
    save_scores(tmp_path / "saved.npz", saved)
    group, new = {n: {"dev": tmp_path / "saved.npz"} for n in ("a", "b")}, tmp_path / "new"

    def passes():
        return write_check(group, dev, new, tmp_path / "check.md")
    assert not passes()
    save_scores(new / "a.npz", saved)
    assert not passes() and "not computed" in (tmp_path / "check.md").read_text()
    save_scores(new / "b.npz", {k: v + 0.1 for k, v in saved.items()})
    assert not passes() and "NO" in (tmp_path / "check.md").read_text()
    save_scores(new / "b.npz", saved)
    assert passes()
