"""Usage: python clips_figure.py [--out results/dota/final_test_clips]

Saved scores over time on three test clips, chosen by a rule fixed before the figure: the 90th, 50th and 10th percentile
of the AUC per clip of the V-JEPA 2 surprise. The scale of every method comes from the development split."""
import argparse
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import yaml

from profile_figure import COLORS, GRID, INK, MUTED
from score_profile import CLASSIC, MAIN, load_methods, load_test, scale
from tad.data.dota import is_consistent, load_split, split_dev
from tad.data.frames import clip_folder, load_frames
from tad.eval.metrics import Evaluator, fill_missing, normal_level

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SHOWN = (MAIN, "V-JEPA 2 context average", CLASSIC, "Future frame")
QUANTILES = (0.9, 0.5, 0.1)


def pick(auc, quantiles=QUANTILES):
    """Clips at the quantiles of the AUC per clip, among those with both classes."""
    order = [i for i in np.argsort(auc, kind="stable") if np.isfinite(auc[i])]
    return [int(order[int(q * (len(order) - 1))]) for q in quantiles]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="results/dota/final_test_clips")
    a = p.parse_args()
    paths = yaml.safe_load(Path("configs/paths.yaml").read_text())
    dev = split_dev([c for c in load_split(paths["annotations"], "train") if is_consistent(c)])[1]
    clips = load_split(paths["annotations"], "val")
    on_dev, methods = load_methods(dev), load_test(clips)
    # the AUC per clip of the tables: a frame without a score is completed
    completed = fill_missing(methods[MAIN][0], normal_level(fill_missing(on_dev[MAIN][0]), dev))
    auc = Evaluator(completed, [c.labels for c in clips]).per_clip
    chosen = pick(auc)
    lines = {}
    for k in SHOWN:
        scales = [scale(s, dev) for s in on_dev[k]]
        lines[k] = [np.mean([(s[i] - m) / d for s, (m, d) in zip(methods[k], scales, strict=True)], axis=0) for i in chosen]

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                         "axes.edgecolor": MUTED, "axes.labelcolor": MUTED})
    fig, axes = plt.subplots(len(SHOWN) + 1, 3, figsize=(10, 6), sharey="row", gridspec_kw={"height_ratios": [0.75] + [1] * len(SHOWN)})
    for j, (i, q) in enumerate(zip(chosen, QUANTILES)):
        c = clips[i]
        times = [c.start // 2, c.start, (c.start + c.end) // 2]
        frames = load_frames(clip_folder(paths["frames"], c.name), c.num_frames)
        axes[0, j].imshow(np.hstack([cv2.cvtColor(frames[t], cv2.COLOR_BGR2RGB) for t in times]))
        axes[0, j].axis("off")
        axes[0, j].set_title(f"{100 * q:.0f}th percentile, clip AUC {auc[i]:.0f}\n{c.name}, {'ego' if c.ego else 'non-ego'}, {c.category}\n"
                             "frames at " + ", ".join(f"{t / 10:.1f}" for t in times) + " s", fontsize=7, color=INK, loc="left")
        for ax, k in zip(axes[1:, j], SHOWN):
            ax.axvspan(c.start / 10, c.end / 10, color=COLORS[1], alpha=0.16, lw=0)
            ax.axhline(0, color=MUTED, lw=0.6)
            ax.plot(np.arange(c.num_frames) / 10, lines[k][j], color=COLORS[0], lw=1.4)
            ax.set_xlim(0, c.num_frames / 10)
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax.tick_params(colors=MUTED, length=0)
            if j == 0:
                ax.set_ylabel(k.replace("V-JEPA 2 ", "V-JEPA 2\n"), rotation=0, ha="right", va="center", labelpad=14)
        axes[-1, j].set_xlabel("seconds from the start of the clip")
    fig.text(0.01, 0.995, "Scores over time (std of the normal development frames); shaded: labelled anomaly", va="top", fontsize=9, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    for suffix in (".png", ".pdf"):
        fig.savefig(a.out + suffix, dpi=150)
    for i, q in zip(chosen, QUANTILES):
        print(q, clips[i].name, f"clip AUC {auc[i]:.1f}")
    print(f"{int(np.isfinite(auc).sum())} clips with both classes")


if __name__ == "__main__":
    main()
