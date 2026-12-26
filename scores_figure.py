"""Usage: python scores_figure.py --scores a.npz b.npz [--clips 100] [--show <clip> ...] [--out results/dota/classic]

Scores over time for a few development clips, and their mean profile around the start of the anomaly.
With --folder, clips without annotation: the images are the first frame, the peak of the first score and the last frame."""
import argparse
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import yaml

from tad.data.dota import is_consistent, load_split, sample_clips, split_dev
from tad.data.frames import clip_folder, folder_clips, load_frames
from tad.eval.metrics import Evaluator
from tad.scores import load_scores

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BEFORE, AFTER = 30, 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--clips", type=int, default=None)
    ap.add_argument("--folder", default=None, help="folder of images or of clips, without annotations")
    ap.add_argument("--show", nargs="*", default=None,
                    help="default: the clips at the 90th, 50th and 10th percentile of the clip AUC of the first score")
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--out", default="results/dota/classic")
    a = ap.parse_args()
    paths = yaml.safe_load(Path(a.paths).read_text())
    if a.folder:
        root, clips = folder_clips(a.folder)
    else:
        root = paths["frames"]
        train = [c for c in load_split(paths["annotations"], "train") if is_consistent(c)]
        clips = sample_clips(split_dev(train)[1], a.clips)

    scores = {}
    for p in a.scores:
        s = load_scores(p, clips)
        # one scale for all clips, from the normal frames; no normalisation inside a clip
        normal = np.concatenate([x[:c.start] for x, c in zip(s, clips)])
        scores[Path(p).stem] = [(x - np.nanmedian(normal)) / np.nanstd(normal) for x in s]
    first = next(iter(scores.values()))
    auc = None if a.folder else Evaluator(first, [c.labels for c in clips]).per_clip
    if a.folder and not a.show:
        shown = range(min(4, len(clips)))
    elif a.show:
        shown = [next(i for i, c in enumerate(clips) if c.name == n) for n in a.show]
    else:
        order = [i for i in np.argsort(auc) if np.isfinite(auc[i])]
        shown = [order[int(q * (len(order) - 1))] for q in (0.9, 0.5, 0.1)]

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    n = len(scores)
    fig, ax = plt.subplots(n + 1, len(shown), figsize=(4 * len(shown), 1.2 * n + 1.4), squeeze=False,
                           gridspec_kw={"height_ratios": [1.3] + [1] * n})
    for j, i in enumerate(shown):
        c = clips[i]
        frames = load_frames(clip_folder(root, c.name), c.num_frames)
        picks = [c.start // 2, c.start, (c.start + c.end) // 2]
        title = f"{c.name}\n"
        if a.folder:
            picks = [0, int(np.nanargmax(first[i])), c.num_frames - 1]
            title += f"frames {picks}"
        else:
            title += f"{'ego' if c.ego else 'non-ego'}, {c.category}; frames {picks}; clip AUC {auc[i]:.0f}"
        ax[0, j].imshow(np.hstack([cv2.cvtColor(frames[t], cv2.COLOR_BGR2RGB) for t in picks]))
        ax[0, j].set_title(title, fontsize=7)
        ax[0, j].axis("off")
        for k, (name, s) in enumerate(scores.items(), 1):
            if c.end > c.start:
                ax[k, j].axvspan(c.start, c.end, color="#ee6677", alpha=0.2, lw=0)
            ax[k, j].plot(s[i], color="#4477aa", lw=1)
            ax[k, j].set_xlim(0, c.num_frames)
            if j == 0:
                ax[k, j].set_ylabel(name.replace("_", "\n"), rotation=0, ha="right", va="center", fontsize=7)
        ax[n, j].set_xlabel("frame (10 per second)")
    fig.tight_layout()
    fig.savefig(f"{a.out}_clips.png", dpi=130)

    print("clips shown:", [clips[i].name for i in shown])
    if a.folder:
        return

    t = np.arange(-BEFORE, AFTER)
    fig, ax = plt.subplots(figsize=(5.5, 3))
    for name, s in scores.items():
        rows = np.full((len(clips), len(t)), np.nan)
        for r, x, c in zip(rows, s, clips):
            ok = (t + c.start >= 0) & (t + c.start < c.end)  # frames after the anomaly are left out
            r[ok] = x[t[ok] + c.start]
        ax.plot(t / 10, np.nanmean(rows, axis=0), lw=1.2, label=name)
    ax.axvline(0, color="black", lw=0.8, ls="--")
    ax.set(xlabel="seconds from the start of the anomaly", ylabel="score (std of normal frames)")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{a.out}_profile.png", dpi=130)


if __name__ == "__main__":
    main()
