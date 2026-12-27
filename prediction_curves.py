"""Usage: python prediction_curves.py --runs anopred anopred_int anopred_full anopred_t10 --out results/dota/anopred_epochs.png

Error and onset AUC of the future frame prediction over the training steps, one column per configuration."""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import yaml

from epochs_figure import BLUE, GRAY, ORANGE
from epochs_table import onset_samples
from tad.data.dota import is_consistent, load_split, split_dev
from tad.eval.metrics import Evaluator, fill_missing, interval
from tad.eval.position import anomaly_frequency
from tad.reconstruction import MAIN
from tad.scores import load_scores

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--bootstrap", type=int, default=500)
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    paths = yaml.safe_load(Path(a.paths).read_text())
    fit, dev = split_dev([c for c in load_split(paths["annotations"], "train") if is_consistent(c)])
    labels = [c.labels for c in dev]

    def onset(scores):
        return Evaluator(scores, labels)()["auc_onset"]
    threshold = onset(anomaly_frequency(dev, fit))
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#c3c2b7", "xtick.color": GRAY, "ytick.color": GRAY})
    fig, ax = plt.subplots(2, len(a.runs), figsize=(2.9 * len(a.runs), 5), sharex=True, sharey="row", squeeze=False,
                           layout="constrained")
    for i, run in enumerate(a.runs):
        log = json.loads((Path("runs") / run / "log.json").read_text())
        steps, k = [p["step"] for p in log["points"]], [p["step"] / 1000 for p in log["points"]]
        for part, color, style, label in (("fit", ORANGE, "--", "training clips"), ("dev", BLUE, "-", "development clips")):
            ratio = [np.sum(p[part]) / np.sum(log["copy"][part]) for p in log["points"]]
            ax[0, i].plot(k, ratio, color=color, lw=2, ls=style, label=label, zorder=3 if part == "fit" else 2)
        root = Path(paths["scores"]) / run
        copy = onset(fill_missing(load_scores(root / f"copy_{MAIN}.npz", dev)))
        scores = {s: fill_missing(load_scores(root / f"step{s:06d}_{MAIN}.npz", dev)) for s in steps}
        value = [onset(s) for s in scores.values()]
        band = [interval(b) for b in onset_samples(scores, dev, a.bootstrap).values()]
        ax[1, i].fill_between(k, *zip(*band), color=BLUE, alpha=0.15, lw=0, label="95% interval over clips")
        ax[1, i].plot(k, value, color=BLUE, lw=2, marker="o", ms=4, label=f"score {MAIN}")
        best = int(np.argmax(value))
        ax[1, i].annotate(f"{value[best]:.1f}", (k[best], value[best]), xytext=(0, 7), textcoords="offset points",
                          ha="center")
        ax[1, i].axhline(copy, color=ORANGE, lw=1.2, ls="--", label="copy of the last frame")
        ax[1, i].axhline(threshold, color=GRAY, lw=1.2, ls=":", label="anomaly frequency at frame t")
        ax[0, i].set(title=run, ylim=(0, 0.5))
        ax[1, i].set(xlabel="training steps (thousands)", ylim=(46, None))  # room for the legend
        for x in ax[:, i]:
            x.grid(axis="y", color="#e1e0d9", lw=0.6)
            x.set_axisbelow(True)
    ax[0, 0].set_ylabel("error on normal frames / copy")
    ax[1, 0].set_ylabel("onset AUC (%)")
    ax[0, 0].legend(frameon=False, fontsize=8, loc="lower left")
    ax[1, 0].legend(frameon=False, fontsize=8, loc="lower left")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150)


if __name__ == "__main__":
    main()
