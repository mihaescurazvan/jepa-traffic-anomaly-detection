import re

import yaml

import literature_scores
import normality_scores
from tad.classic import color, combinations, descriptors, motion, regions, surprise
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
