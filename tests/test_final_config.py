import re
from pathlib import Path

import pytest
import yaml

import literature_scores
import normality_scores
from seeds_table import seed_interval
from tad.classic import color, combinations, descriptors, motion, regions, surprise
from tad.config import load_config
from tad.reconstruction import MAIN
from tests.conftest import ROOT

CONFIG = yaml.safe_load((ROOT / "configs" / "final_classic.yaml").read_text())
ALL = CONFIG["methods"] | CONFIG["appendix"]


def test_the_fixed_parameters_are_those_of_the_code():
    p = {k: v["parameters"] for k, v in ALL.items()}
    flow = dict(p["flow_prediction"]["flow"])
    assert flow.pop("method") == "farneback" and flow == {k: v for k, v in motion.FLOW.items() if k != "flags"}
    assert tuple(p["flow_prediction"]["grid"]) == tuple(p["color_chi2"]["grid"]) == regions.GRID
    assert tuple(p["color_chi2"]["histogram_bins"].values()) == color.BINS
    for name in ("hof_gmm_regions", "hog_hof_mbh_knn"):
        assert tuple(p[name]["cells"]) == descriptors.CELLS and p[name]["orientations"] == descriptors.BINS
    assert tuple(p["hog_hof_mbh_knn"]["descriptor"]) == descriptors.COMBINED
    s = p["bayesian_surprise"]
    assert (s["channels"], tuple(s["cells"])) == (len(surprise.CHANNELS), surprise.CELLS)
    assert s["decay"] == literature_scores.DECAYS["z0.7"] and s["frames_without_score"] == literature_scores.BURN_IN + 1
    c = p["sparse_combinations"]
    assert (c["pca"], c["limit"]) == (literature_scores.DIM, literature_scores.LIMITS["l0.2"])
    assert c["static_threshold"] == combinations.STATIC


def test_commands_write_the_listed_scores():
    for m in ALL.values():
        only = re.search(r"--only (\S+)", m["command"])
        stem = m["scores"].rsplit("/", 1)[1]
        if only and "normality" in m["command"]:
            descriptor, norm, model, setting = only[1].rsplit("_", 3)
            assert descriptor in normality_scores.DESCRIPTORS and norm in normality_scores.NORMS
            assert setting in normality_scores.MODELS[model] and stem.startswith(only[1])
            assert ("_zones/" in m["scores"]) == ("--zones" in m["command"])
        smoothing = m["parameters"]["smoothing"]
        assert "classic_scores" in m["command"] or stem.endswith(f"_mean_s{smoothing}.npz")


def test_the_final_convae_differs_between_seeds_only_by_the_seed():
    final = yaml.safe_load((ROOT / "configs" / "final_convae.yaml").read_text())
    base = load_config(ROOT / final["config"])
    assert final["score"] == MAIN and final["frames_without_score"] == base["frames"] - 1
    for step in (final["step"], final["also_report"]["step"]):
        assert step % base["eval_every"] == 0 and step <= base["steps"]
    for seed, run in final["seeds"].items():
        assert load_config(ROOT / run["config"]) == base | {"seed": seed}
        assert run["weights"] == f"runs/{Path(run['config']).stem}/step{final['step']:06d}.pt"


def test_interval_over_three_seeds():
    # mean 58, standard deviation 1, Student quantile 4.303 with 2 degrees of freedom
    assert seed_interval([57, 58, 59]) == pytest.approx((58 - 4.303 / 3 ** 0.5, 58 + 4.303 / 3 ** 0.5), abs=1e-3)
