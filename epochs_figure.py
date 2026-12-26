"""Usage: python epochs_figure.py --runs convae convae_t20 convae_steps convae_adam [--out results/dota/convae_epochs.png]

Error and onset AUC on the development set over the training steps, one column per configuration."""
import argparse
import json
from pathlib import Path

import matplotlib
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--bootstrap", type=int, default=500)
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--out", default="results/dota/convae_epochs.png")
    a = ap.parse_args()
    paths = yaml.safe_load(Path(a.paths).read_text())
    fit, dev = split_dev([c for c in load_split(paths["annotations"], "train") if is_consistent(c)])
    labels = [c.labels for c in dev]
    threshold = Evaluator(anomaly_frequency(dev, fit), labels)()[CRITERION]

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#c3c2b7", "xtick.color": GRAY, "ytick.color": GRAY})
    fig, ax = plt.subplots(2, len(a.runs), figsize=(2.9 * len(a.runs), 5), sharex=True, sharey="row", squeeze=False,
                           layout="constrained")
    for i, run in enumerate(a.runs):
        log = json.loads((Path("runs") / run / "log.json").read_text())
        steps = [p["step"] for p in log["points"]]
        scores = {s: fill_missing(load_scores(Path(paths["scores"]) / run / f"step{s:06d}_{MAIN}.npz", dev))
                  for s in steps}
        onset = [Evaluator(s, labels)()[CRITERION] for s in scores.values()]
        band = [interval(b) for b in onset_samples(scores, dev, a.bootstrap).values()]
        k = [s / 1000 for s in steps]
        train = [(s / 1000, e) for s, e in log["train"] if s > 500]  # the first steps are far above the axis
        ax[0, i].plot(*zip(*train), color=ORANGE, lw=1, label="training windows")
        ax[0, i].plot(k, [p["error_normal"] for p in log["points"]], color=BLUE, lw=2, marker="o", ms=4,
                      label="development, normal frames")
        ax[1, i].fill_between(k, *zip(*band), color=BLUE, alpha=0.15, lw=0, label="95% interval")
        ax[1, i].plot(k, onset, color=BLUE, lw=2, marker="o", ms=4, label=f"score {MAIN}")
        best = max(range(len(k)), key=onset.__getitem__)
        ax[1, i].annotate(f"{onset[best]:.1f}", (k[best], onset[best]), xytext=(0, 7), textcoords="offset points",
                          ha="center")
        ax[1, i].axhline(threshold, color=GRAY, lw=1, ls="--", label="anomaly frequency at frame t")
        ax[0, i].set(title=run, ylim=(0, None))
        ax[1, i].set(xlabel="training steps (thousands)", ylim=(44, None))  # room for the legend
        for x in ax[:, i]:
            x.grid(axis="y", color="#e1e0d9", lw=0.6)
            x.set_axisbelow(True)
    ax[0, 0].set_ylabel("squared error per pixel")
    ax[1, 0].set_ylabel("onset AUC (%)")
    ax[0, 0].legend(frameon=False, fontsize=8)
    ax[1, 0].legend(frameon=False, fontsize=8, loc="lower left")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150)


if __name__ == "__main__":
    main()
