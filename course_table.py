"""Usage: python course_table.py [--out results/dota/course_dev]

One model of normal driving, the nearest neighbours, on three representations: reduced pixels, HOG + HOF + MBH and
V-JEPA 2 tokens. The reduced pixels were added after the single test run, so they have only development values."""
import argparse
import csv
import json
from pathlib import Path

import yaml

from final_table import analyse
from frozen_table import cell
from tad.data.dota import is_consistent, load_split, split_dev
from tad.eval.position import position_baselines
from tad.scores import GIT_HASH, load_scores

FIRST = 15  # from here on every representation has its own score
PIXELS, HAND, TOKENS = "reduced pixels, kNN (*)", "HOG + HOF + MBH, kNN", "V-JEPA 2 tokens, kNN"
IN_TEST = {HAND: "HOG + HOF + MBH, kNN", TOKENS: "vjepa2 kNN", "HOF + GMM": "HOF + GMM", "anomaly_frequency": "anomaly_frequency"}


def chosen(path, descriptor, model):
    with open(path) as f:
        return next((r["chosen"], r["tied"], r["configurations"]) for r in csv.DictReader(f) if (r["descriptor"], r["model"]) == (descriptor, model))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--out", default="results/dota/course_dev")
    a = p.parse_args()
    root = yaml.safe_load(Path("configs/paths.yaml").read_text())["annotations"]
    fit, dev = split_dev([c for c in load_split(root, "train") if is_consistent(c)])
    picks = {PIXELS: ("scores/pixels_dev", *chosen("results/dota/pixels_dev_chosen.csv", "pixels", "knn")),
             HAND: ("scores/normality_dev", *chosen("results/dota/normality_dev_chosen.csv", "all", "knn")),
             TOKENS: ("scores/frozen_dev", *chosen("results/dota/frozen_dev_chosen.csv", "vjepa2", "knn"))}
    if len({v[3] for v in picks.values()}) != 1:
        raise ValueError("the representations had different budgets")
    classic = yaml.safe_load(Path("configs/final_classic.yaml").read_text())["methods"]["hof_gmm_regions"]["scores"].format(split="dev")
    methods = {k: [load_scores(f"{folder}/{name}.npz", dev)] for k, (folder, name, *_) in picks.items()}
    methods |= {"HOF + GMM": [load_scores(classic, dev)], "anomaly_frequency": [position_baselines(dev, fit)["anomaly_frequency"]]}
    pairs = [(HAND, PIXELS), (TOKENS, PIXELS), (TOKENS, HAND), *((k, "anomaly_frequency") for k in (PIXELS, HAND, TOKENS))]
    sets = [analyse((methods, methods, dev, dev, "all", first, pairs, a.bootstrap, "name")) for first in (0, FIRST)]
    test = json.loads(Path("results/dota/final_test_all.json").read_text())["results"]["all"][0]["rows"]
    text = ["# One model of normal driving on three representations", "",
            f"Nearest neighbours, {picks[PIXELS][3]} configurations for each representation, chosen on the same {len(dev)} development clips by auc_onset, "
            f"so the development values are optimistic. 95% intervals from a bootstrap over clips (n = {a.bootstrap}). HOF + GMM, the best "
            "hand-crafted method, and the position baseline are only for reference.", "",
            "**(\\*) Added after the single test run: development split only, no test value.**", "",
            "| representation | auc_onset, dev | auc_onset, dev, from frame 15 on | auc, dev | auc_onset, test | auc, test |", "|---|---:|---:|---:|---:|---:|"]
    for k in methods:
        t = test[IN_TEST[k]] if k in IN_TEST else None
        text.append(f"| {k} | {cell(sets[0]['rows'][k]['auc_onset'])} | {cell(sets[1]['rows'][k]['auc_onset'])} | {cell(sets[0]['rows'][k]['auc'])} | "
                    + (f"{cell(t['auc_onset'])} | {cell(t['auc'])} |" if t else "not run | not run |"))
    text += ["", "| paired difference, auc_onset, dev | all frames | from frame 15 on |", "|---|---:|---:|",
             *(f"| {x} - {y} | " + " | ".join(cell(s["diff"][f"{x} - {y}"]["auc_onset"], sign="+") for s in sets) + " |" for x, y in pairs), "",
             "| representation | input | vector of a region | distance | chosen | tied |", "|---|---|---|---|---|---:|"]
    about = {PIXELS: ("frames t-1 and t, gray, 24x48", "72 pixels, standardised", "Euclidean"),
             HAND: ("frames t-1 and t", "144 values, standardised", "Euclidean"),
             TOKENS: ("window of 16 frames that ends at t", "1024 values, mean of the tokens", "cosine")}
    text += [f"| {k} | " + " | ".join(about[k]) + f" | `{picks[k][1]}` | {picks[k][2]}/{picks[k][3]} |" for k in about]
    text += ["", "The bank is built in the same way for all: at most 10 frames or windows of every training clip before its anomaly, 100,000 vectors of "
             "regions. The representations differ also by the length of the input and the distance, so the table does not isolate the features alone."]
    text = "\n".join(text) + "\n"
    print(text)
    Path(a.out + ".md").write_text(text)
    Path(a.out + ".json").write_text(json.dumps({"git": GIT_HASH, "chosen": {k: v[1] for k, v in picks.items()}, "sets": sets}, indent=1, default=float))


if __name__ == "__main__":
    main()
