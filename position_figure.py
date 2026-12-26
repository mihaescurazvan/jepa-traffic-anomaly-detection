"""Usage: python position_figure.py [--out results/dota/position_effect.pdf]

Share of anomalous frames by relative position in the clip (test split) and by frame number (training split)."""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import yaml

from tad.data.dota import is_consistent, load_split
from tad.eval.metrics import BINS

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--out", default="results/dota/position_effect.pdf")
    a = ap.parse_args()
    root = yaml.safe_load(Path(a.paths).read_text())["annotations"]
    test = load_split(root, "val")
    train = [c for c in load_split(root, "train") if is_consistent(c)]

    y = np.concatenate([c.labels for c in test])
    rel = np.concatenate([np.arange(c.num_frames) / c.num_frames for c in test])
    bins = np.minimum((rel * BINS).astype(int), BINS - 1)
    share = [100 * y[bins == b].mean() for b in range(BINS)]
    longest = 150  # few clips are longer
    pos, total = np.zeros(longest), np.zeros(longest)
    for c in train:
        total[:c.num_frames] += 1
        pos[c.start:c.end] += 1

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 2, figsize=(5.5, 1.9), sharey=True)
    ax[0].bar((np.arange(BINS) + 0.5) / BINS, share, width=0.9 / BINS, color="#4477aa")
    ax[0].axhline(100 * y.mean(), color="black", lw=0.8, ls="--")
    ax[0].set(xlabel="relative position in the clip", ylabel="anomalous frames (%)", xlim=(0, 1))
    ax[1].plot(np.arange(longest), 100 * pos / total, color="#4477aa")
    ax[1].set(xlabel="frame number", xlim=(0, longest))
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out)
    print("share per interval (%):", " ".join(f"{s:.1f}" for s in share))


if __name__ == "__main__":
    main()
