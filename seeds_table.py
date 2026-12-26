"""Usage: python seeds_table.py [--final configs/final_convae.yaml] [--out results/dota/convae_seeds]

Development results of the final model for every seed, at the chosen step and at the last one, with their mean."""
import argparse
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

from tad.data.dota import is_consistent, load_split, split_dev
from tad.eval.metrics import Evaluator, bootstrap, fill_missing, interval
from tad.eval.position import anomaly_frequency
from tad.scores import load_scores

METRICS = ["auc", "auc_minmax", "auc_position", "auc_onset"]


def seed_interval(values, level=0.95):
    """Student interval of the mean over the seeds."""
    values = np.asarray(values, float)
    half = stats.t.ppf((1 + level) / 2, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return values.mean() - half, values.mean() + half


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", default="configs/final_convae.yaml")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--out", default="results/dota/convae_seeds")
    a = ap.parse_args()
    paths, final = yaml.safe_load(Path(a.paths).read_text()), yaml.safe_load(Path(a.final).read_text())
    fit, dev = split_dev([c for c in load_split(paths["annotations"], "train") if is_consistent(c)])
    labels = [c.labels for c in dev]
    threshold = Evaluator(anomaly_frequency(dev, fit), labels)
    text = (f"DoTA dev: {len(dev)} clips, score {final['score']}. The step was chosen on seed 0 only. Anomaly frequency at "
            f"frame t, without the image: auc_onset {threshold()['auc_onset']:.1f}.\n\n"
            f"| step | seed | {' | '.join(METRICS)} |\n|---:|---|{'---:|' * len(METRICS)}\n")
    notes = ""
    for step in (final["step"], final["also_report"]["step"]):
        evaluators = [Evaluator(fill_missing(load_scores(
            Path(paths["scores"]) / Path(run["config"]).stem / f"step{step:06d}_{final['score']}.npz", dev)), labels)
            for run in final["seeds"].values()]
        rows = [ev() for ev in evaluators]
        for seed, m in zip(final["seeds"], rows):
            text += f"| {step} | {seed} | " + " | ".join(f"{m[k]:.1f}" for k in METRICS) + " |\n"
        cells = [f"{np.mean(v):.1f} [{seed_interval(v)[0]:.1f}, {seed_interval(v)[1]:.1f}]"
                 for v in ([m[k] for m in rows] for k in METRICS)]
        text += f"| {step} | mean | " + " | ".join(cells) + " |\n"
        *seeds, base = bootstrap([*evaluators, threshold], [c.name for c in dev], a.bootstrap)
        mean = np.mean([s["auc_onset"] for s in seeds], 0)
        value = np.mean([m["auc_onset"] for m in rows])
        low, high = interval(mean)
        d_low, d_high = interval(mean - base["auc_onset"])
        notes += (f"- Step {step}: standard deviation of auc_onset over the seeds "
                  f"{np.std([m['auc_onset'] for m in rows], ddof=1):.2f}. Mean over the seeds, interval over the clips: "
                  f"{value:.1f} [{low:.1f}, {high:.1f}]; difference to the anomaly frequency "
                  f"{value - threshold()['auc_onset']:+.1f} [{d_low:.1f}, {d_high:.1f}].\n")
    text += (f"\nIn the table, 95% Student intervals over the {len(final['seeds'])} seeds: only the training varies, the clips "
             f"are the same. Below, 95% paired bootstrap over the clips (n = {a.bootstrap}).\n\n" + notes)
    print(text)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".md").write_text(text)


if __name__ == "__main__":
    main()
