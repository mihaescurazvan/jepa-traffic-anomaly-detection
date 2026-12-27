"""Usage: python profile_figure.py [--profile results/dota/profile_dev.json]

Figures of score_profile.py: mean scores around the start and the end of the anomaly, the two steps of V-JEPA 2, and the
clips with and without the ego vehicle."""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

from score_profile import MAIN, STEP1

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = ("#257de0", "#f47230")
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def draw(ax, moments, curves):
    """curves: [(label, summary)], at most two."""
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.axvline(0, color=INK, lw=0.8)
    for (label, s), color in zip(curves, COLORS):
        mean, low, high = (np.array(s[k], float) for k in ("mean", "low", "high"))
        ax.fill_between(moments, low, high, color=color, alpha=0.18, lw=0)
        ax.plot(moments, mean, color=color, lw=1.6, label=label)
    ax.set_xlim(moments[0], moments[-1])
    ax.set_xticks(range(int(moments[0]), int(moments[-1]) + 1))
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)


def clips_of(s):
    n = s["clips"]
    return f"{min(n)}" if min(n) == max(n) else f"{min(n)}-{max(n)}"


def finish(fig, axes, path, title):
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.text(0.01, 0.995, title, ha="left", va="top", fontsize=9, color=INK).set_in_layout(False)
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.005, 1 - 0.24 / fig.get_figheight()), ncol=2, frameon=False).set_in_layout(False)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / fig.get_figheight()))
    for suffix in (".png", ".pdf"):
        fig.savefig(f"{path}{suffix}", dpi=170)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", default="results/dota/profile_dev.json")
    a = p.parse_args()
    results = json.loads(Path(a.profile).read_text())["results"]
    out = str(Path(a.profile).with_suffix(""))
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                         "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "axes.titlecolor": INK})
    whole = results["all"]["profile"]
    names = [k for k in whole["start"]["methods"] if k != STEP1]
    unit = "score (std of normal frames)"

    for boundary in ("start", "end"):
        fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), sharex=True, sharey="row")
        for ax, k in zip(axes.flat, names):
            s = whole[boundary]["methods"][k]
            draw(ax, whole[boundary]["moments"], [("all clips with their own score at the moment", s["own"]),
                                                  ("the same clips at every moment", s["same"])])
            ax.set_title(f"{k}\n{clips_of(s['own'])} clips; the same {clips_of(s['same'])}", loc="left", fontsize=8)
        for ax in axes[1]:
            ax.set_xlabel(f"seconds from the {boundary} of the anomaly")
        for ax in axes[:, 0]:
            ax.set_ylabel(unit)
        finish(fig, axes, f"{out}_{boundary}", f"Mean score around the {boundary} of the anomaly, with 95% intervals over clips (one scale per row)")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, boundary in zip(axes, ("start", "end")):
        s = whole[boundary]["methods"]
        draw(ax, whole[boundary]["moments"], [("step 2, window of 31 frames", s[MAIN]["same"]), ("step 1, window of 16 frames", s[STEP1]["same"])])
        ax.set_title(f"around the {boundary}, the same {clips_of(s[MAIN]['same'])} clips", loc="left", fontsize=8)
        ax.set_xlabel(f"seconds from the {boundary} of the anomaly")
    for x, step in ((1.5, 1), (3.0, 2)):
        axes[1].axvline(x, color=MUTED, lw=0.6)
        axes[1].text(x + 0.05, axes[1].get_ylim()[1], f"last window at\nstep {step} with the\nanomaly", fontsize=6, color=MUTED, va="top")
    axes[0].set_ylabel(unit)
    finish(fig, axes, f"{out}_steps", "Surprise of V-JEPA 2 with windows of two lengths")

    fig, axes = plt.subplots(4, 3, figsize=(7.2, 7.8), sharey=True)
    for half, boundary in enumerate(("start", "end")):
        for ax, k in zip(axes[2 * half:2 * half + 2].flat, names):
            curves = [(label, results[g]["profile"][boundary]["methods"][k]["own"]) for g, label in (("ego", "ego"), ("non_ego", "non-ego"))]
            draw(ax, whole[boundary]["moments"], curves)
            ax.set_title(f"{k}, {boundary}\n{clips_of(curves[0][1])} ego; {clips_of(curves[1][1])} non-ego", loc="left", fontsize=7)
        for ax in axes[2 * half + 1]:
            ax.set_xlabel(f"seconds from the {boundary} of the anomaly")
    for ax in axes[:, 0]:
        ax.set_ylabel(unit)
    finish(fig, axes, f"{out}_ego", "Clips with and without the ego vehicle, all with their own score at the moment; only for information")


if __name__ == "__main__":
    main()
