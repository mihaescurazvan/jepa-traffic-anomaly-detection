"""Usage: python vjepa21_table.py [--new scores/frozen_dev_vjepa21] [--out results/dota/vjepa21_dev]

V-JEPA 2.1 against V-JEPA 2 on the development split, without a trained network: copy, average of the context and nearest
neighbours, with the configurations chosen earlier for V-JEPA 2. Nothing is chosen here."""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

from tad.data.dota import is_consistent, load_split, split_dev
from tad.eval.metrics import interval
from tad.eval.position import position_baselines
from tad.scores import GIT_HASH, load_scores
from twins_choice import COMMON, cell, onset

# results/dota/frozen_dev_chosen.md; the controls have the configuration of the surprise
METHODS = {"average of the context": ("_controls", "step2_average_tmean_mean_s1"),
           "copy": ("_controls", "step2_copy_tmean_mean_s1"),
           "nearest neighbours": ("", "step1_knn_k1_mean_s1")}
THRESHOLD = "anomaly frequency at frame t"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--old", default="scores/frozen_dev")
    p.add_argument("--new", default="scores/frozen_dev_vjepa21")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--paths", default="configs/paths.yaml")
    p.add_argument("--out", default="results/dota/vjepa21_dev")
    a = p.parse_args()
    root = yaml.safe_load(Path(a.paths).read_text())["annotations"]
    fit, clips = split_dev([c for c in load_split(root, "train") if is_consistent(c)])
    labels, n = [c.labels for c in clips], len(clips)
    rng = np.random.default_rng(0)
    samples = [np.bincount(rng.integers(0, n, n), minlength=n).astype(float) for _ in range(a.bootstrap)]
    scores = {(m, k): load_scores(f"{folder}{end}/{m}_{name}.npz", clips) for k, (end, name) in METHODS.items()
              for m, folder in (("vjepa2", a.old), ("vjepa21", a.new))}
    scores[THRESHOLD] = position_baselines(clips, fit)["anomaly_frequency"]
    with Pool(a.workers) as pool:
        sets = [dict(zip(scores, pool.map(onset, [(s, labels, first, samples) for s in scores.values()]))) for first in (0, COMMON)]

    def show(x):
        low, high = interval(x[1])
        return f"{x[0]:.1f} [{low:.1f}, {high:.1f}]"

    def gap(x, y):
        return cell(x[0] - y[0], *interval(x[1] - y[1]))
    text = (f"V-JEPA 2.1 ViT-L against V-JEPA 2 ViT-L on the DoTA development split: {n} clips, auc_onset, paired bootstrap over "
            f"the clips (n = {a.bootstrap}), commit {GIT_HASH}. Same windows, frames of 256 px and scores; the configurations are those "
            f"chosen for V-JEPA 2 on the same clips, which can favour it. Common frames: from frame {COMMON} on. The last stage of the "
            f"training of V-JEPA 2.1 used 384 px. {THRESHOLD.capitalize()}, without the image: {show(sets[0][THRESHOLD])}, common "
            f"frames {show(sets[1][THRESHOLD])}.\n\n"
            "| score | frames | V-JEPA 2 | V-JEPA 2.1 | 2.1 minus 2 | 2.1 minus the frequency at frame t |\n|---|---|---:|---:|---:|---:|\n")
    for k in METHODS:
        for title, r in zip(("all", "common"), sets):
            old, new = r["vjepa2", k], r["vjepa21", k]
            text += f"| {k} | {title} | {show(old)} | {show(new)} | {gap(new, old)} | {gap(new, r[THRESHOLD])} |\n"
    Path(a.out + ".md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
