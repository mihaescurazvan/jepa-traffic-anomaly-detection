"""Usage: python budget_check.py [--run convae_100k] [--short convae] [--out results/dota/convae_100k]

Error and onset AUC of one long training; the rule for a clear and steady rise is in the configuration of the run."""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import yaml

from choose import CRITERION
from epochs_table import onset_samples
from tad.data.dota import is_consistent, load_split, split_dev
from tad.eval.metrics import Evaluator, fill_missing, interval
from tad.eval.position import anomaly_frequency
from tad.reconstruction import MAIN
from tad.scores import load_scores

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#52514e"


def is_steady(onset):
    """onset: {step: value}. Mean of the late steps above the middle ones, and these above the early ones."""
    early, middle, late = (np.mean([v for s, v in onset.items() if a <= s <= b])
                           for a, b in ((20_000, 40_000), (50_000, 70_000), (80_000, 100_000)))
    return bool(late > middle > early), (early, middle, late)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="convae_100k")
    ap.add_argument("--short", default="convae", help="the same configuration with the usual budget, drawn for comparison")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--out", default="results/dota/convae_100k")
    a = ap.parse_args()
    paths = yaml.safe_load(Path(a.paths).read_text())
    fit, dev = split_dev([c for c in load_split(paths["annotations"], "train") if is_consistent(c)])
    labels = [c.labels for c in dev]
    threshold = Evaluator(anomaly_frequency(dev, fit), labels)()[CRITERION]
    logs = {r: json.loads((Path("runs") / r / "log.json").read_text()) for r in (a.run, a.short)}
    points = logs[a.run]["points"]
    scores = {p["step"]: fill_missing(load_scores(
        Path(paths["scores"]) / a.run / f"step{p['step']:06d}_{MAIN}.npz", dev)) for p in points}
    samples = onset_samples(scores, dev, a.bootstrap)
    onset = {p["step"]: p["scores"][MAIN][CRITERION] for p in points}
    band = {s: interval(samples[s]) for s in onset}

    first, last = 20_000, max(onset)
    low, high = interval(samples[last] - samples[first])
    steady, means = is_steady(onset)
    text = (f"DoTA dev: {len(dev)} clips, score {MAIN}, seed 0. Budget check only: no step is chosen and "
            "`configs/final_convae.yaml` does not change. Anomaly frequency at frame t: "
            f"auc_onset {threshold:.1f}.\n\n| step | epoch | error on normal frames | auc | auc_minmax | auc_onset |\n"
            "|---:|---:|---:|---:|---:|---:|\n")
    for p in points:
        m, s = p["scores"][MAIN], p["step"]
        text += (f"| {s} | {p['epoch']:.1f} | {p['error_normal']:.5f} | {m['auc']:.1f} | {m['auc_minmax']:.1f} | "
                 f"{m[CRITERION]:.1f} [{band[s][0]:.1f}, {band[s][1]:.1f}] |\n")
    text += (f"\nIntervals: 95%, paired bootstrap over clips (n = {a.bootstrap}).\n\n"
             f"- Clear: {last} minus {first} steps {onset[last] - onset[first]:+.1f} [{low:.1f}, {high:.1f}]: "
             f"{'yes' if low > 0 else 'no'}.\n"
             f"- Steady: means of 20-40, 50-70 and 80-100 thousand steps "
             f"{', '.join(f'{m:.1f}' for m in means)}: {'yes' if steady else 'no'}.\n")
    print(text)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".md").write_text(text)

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#c3c2b7", "xtick.color": GRAY, "ytick.color": GRAY})
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6), layout="constrained")
    k = [s / 1000 for s in onset]
    train = [(s / 1000, np.mean([e for t, e in logs[a.run]["train"] if s - 500 < t <= s]))
             for s in range(1000, last + 1, 500)]
    ax[0].plot(*zip(*train), color=ORANGE, lw=1, label="training windows")
    ax[0].plot(k, [p["error_normal"] for p in points], color=BLUE, lw=2, marker="o", ms=4,
               label="development, normal frames")
    ax[0].set(ylabel="squared error per pixel", ylim=(0, None))
    ax[1].fill_between(k, *zip(*band.values()), color=BLUE, alpha=0.15, lw=0, label="95% interval")
    ax[1].plot(k, list(onset.values()), color=BLUE, lw=2, marker="o", ms=4, label="100,000 steps")
    short = logs[a.short]["points"]
    ax[1].plot([p["step"] / 1000 for p in short], [p["scores"][MAIN][CRITERION] for p in short], color=GRAY, lw=1,
               marker=".", ms=4, label="final run, 20,000 steps")
    ax[1].axhline(threshold, color=GRAY, lw=1, ls="--", label="anomaly frequency at frame t")
    ax[1].set(ylabel="onset AUC (%)", ylim=(44, None))
    for x in ax:
        x.axvline(20, color="#c3c2b7", lw=1)
        x.set(xlabel="training steps (thousands)", xlim=(0, None))
        x.grid(axis="y", color="#e1e0d9", lw=0.6)
        x.set_axisbelow(True)
        x.legend(frameon=False, fontsize=8, loc="lower left")
    fig.savefig(a.out + ".png", dpi=150)


if __name__ == "__main__":
    main()
