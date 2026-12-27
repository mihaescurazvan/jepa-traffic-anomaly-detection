"""Usage: python prediction_seeds.py [--final configs/final_anopred.yaml] [--out results/dota/anopred_seeds]

Development results of the final future frame prediction for every seed, at the chosen step and at the last one, with the
paired differences to the copied frame, to the final ConvAE and to the best hand-crafted method."""
import argparse
from pathlib import Path

import numpy as np
import yaml

from seeds_table import METRICS, seed_interval
from tad.data.dota import is_consistent, load_split, split_dev
from tad.eval.metrics import Evaluator, bootstrap, fill_missing, interval
from tad.eval.position import anomaly_frequency
from tad.scores import load_scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", default="configs/final_anopred.yaml")
    ap.add_argument("--convae", default="configs/final_convae.yaml")
    ap.add_argument("--classic", default="configs/final_classic.yaml")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--out", default="results/dota/anopred_seeds")
    a = ap.parse_args()
    paths, final, convae, classic = (yaml.safe_load(Path(p).read_text()) for p in (a.paths, a.final, a.convae, a.classic))
    fit, dev = split_dev([c for c in load_split(paths["annotations"], "train") if is_consistent(c)])
    labels, root = [c.labels for c in dev], Path(paths["scores"])

    def evaluator(path):
        return Evaluator(fill_missing(load_scores(path, dev)), labels)

    def seeds(cfg, step):
        return [evaluator(root / Path(run["config"]).stem / f"step{step:06d}_{cfg['score']}.npz")
                for run in cfg["seeds"].values()]
    hof = classic["methods"]["hof_gmm_regions"]["scores"].format(split="dev")
    steps = (final["step"], final["also_report"]["step"])
    groups = {**{step: seeds(final, step) for step in steps},
              "anomaly frequency at frame t": [Evaluator(anomaly_frequency(dev, fit), labels)],
              "copy of the last frame": [evaluator(root / Path(final["config"]).stem / f"copy_{final['score']}.npz")],
              "ConvAE, mean of 3 seeds": seeds(convae, convae["step"]), "HOF and GMM": [evaluator(hof)]}
    value = {k: np.mean([ev()["auc_onset"] for ev in g]) for k, g in groups.items()}
    boot = iter(bootstrap([ev for g in groups.values() for ev in g], [c.name for c in dev], a.bootstrap))
    samples = {k: np.mean([next(boot)["auc_onset"] for _ in g], 0) for k, g in groups.items()}

    text = (f"{final['title']}, DoTA dev: {len(dev)} clips, score {final['score']}. The step was chosen on seed 0 only and "
            f"does not change.\n\n| step | seed | {' | '.join(METRICS)} |\n|---:|---|{'---:|' * len(METRICS)}\n")
    notes = ""
    for step in steps:
        rows = [ev() for ev in groups[step]]
        for seed, m in zip(final["seeds"], rows):
            text += f"| {step} | {seed} | " + " | ".join(f"{m[k]:.1f}" for k in METRICS) + " |\n"
        text += f"| {step} | mean | " + " | ".join(
            f"{np.mean(v):.1f} [{seed_interval(v)[0]:.1f}, {seed_interval(v)[1]:.1f}]"
            for v in ([m[k] for m in rows] for k in METRICS)) + " |\n"
        low, high = interval(samples[step])
        notes += (f"\nStep {step}: standard deviation of auc_onset over the seeds "
                  f"{np.std([m['auc_onset'] for m in rows], ddof=1):.2f}; mean {value[step]:.1f}, interval over the clips "
                  f"[{low:.1f}, {high:.1f}].\n\n| difference in auc_onset to | its value | difference |\n|---|---:|---:|\n")
        for k in groups:
            if k not in steps:
                low, high = interval(samples[step] - samples[k])
                notes += f"| {k} | {value[k]:.1f} | {value[step] - value[k]:+.1f} [{low:.1f}, {high:.1f}] |\n"
    text += (f"\nIn the table, 95% Student intervals over the {len(final['seeds'])} seeds: only the training varies, the clips "
             f"are the same. Below, 95% paired bootstrap over the clips (n = {a.bootstrap}); for a method with several seeds, "
             "the mean of the metric over the seeds.\n" + notes)
    print(text)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".md").write_text(text)


if __name__ == "__main__":
    main()
