"""Usage: python twins_table.py --runs twins_vjepa2_pilot twins_vjepa2_pilot_seed1 --out results/dota/twins_pilot

Error curves of the twins on normal frames next to the references without training, with paired intervals over the
clips. The AUC values are shown for information; nothing is chosen here."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from future_checks import paired
from tad.reconstruction import MAIN
from tad.twins import TARGETS, last_constant

RATES = {"high": "#1f77b4", "low": "#ff7f0e"}
STYLE = {"copy": ("--", "copy of the last tubelet"), "average": ("-", "mean of the context"),
         "constant": (":", "constant"), "untrained": ("-.", "untrained, 5 seeds")}


def reference(controls, target, name, split="dev"):
    rows = [r[split] for k, r in controls.items() if k.startswith(f"{target}_{name}")]
    return np.mean(rows, 0)


def interval(a, b):
    """Mean of (b - a) / mean of b over the clips, in %, with its 95% interval: how far a stays below b."""
    a, b = np.asarray(a), np.asarray(b)
    d = paired(b, a, np.arange(len(a)))
    return "{:+.1f}% [{:.1f}, {:.1f}]".format(*(100 * x / b.mean() for x in d[:3]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    logs = {r: json.loads((Path("runs") / r / "log.json").read_text()) for r in a.runs}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, target in zip(axes, TARGETS):
        controls = next(iter(logs.values()))["controls"]
        for name, (line, label) in STYLE.items():
            ax.axhline(reference(controls, target, name).mean(), color="gray", ls=line, lw=1.2, label=label)
        for i, log in enumerate(logs.values()):
            for r, color in RATES.items():
                x = [p["step"] for p in log["points"]]
                for split, alpha in (("dev", 1), ("fit", 0.35)):
                    y = [np.mean(p["rows"][f"{target}_{r}"][split]) for p in log["points"]]
                    ax.plot(x, y, color=color, alpha=alpha, marker="os"[i % 2], ms=3.5, lw=1.3,
                            label=f"rate {log['config']['lrs'][r]:.2e}" if i == 0 and split == "dev" else None)
        ax.set(title=f"{target} twin", xlabel="training step", ylabel="mean absolute error, normal frames")
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out + ".png", dpi=160)

    text = ("Twins on the DoTA development set, normal frames: mean absolute error, averaged per clip and then over the "
            "clips. Lower than a reference is a positive difference, in % of the reference, with paired 95% intervals from "
            "a bootstrap over the clips. fit: training clips. `auc_onset` is shown for the mean error without smoothing; "
            "it chooses nothing.\n")
    for run, log in logs.items():
        last, controls = log["points"][-1], log["controls"]
        text += (f"\n## {run}, step {last['step']}\n\nCommit {log['git']}, {log['windows']} training windows, "
                 f"{len(controls['latent_copy']['dev'])} development clips.\n\n"
                 "| predictor | error dev | error fit | below the copy | below the average | below the constant | auc_onset |\n"
                 "|---|---:|---:|---:|---:|---:|---:|\n")
        for t in TARGETS:
            for k, row in {**{k: r for k, r in last["rows"].items()}, **controls}.items():
                if not k.startswith(t) or "untrained" in k:
                    continue
                cells = [interval(row["dev"], controls[f"{t}_{c}"]["dev"]) if k != f"{t}_{c}" else "–"
                         for c in ("copy", "average", "constant")]
                text += (f"| {k.replace('_', ' ')} | {np.mean(row['dev']):.4f} | {np.mean(row['fit']):.4f} | "
                         + " | ".join(cells) + f" | {row['scores'][MAIN]['auc_onset']:.1f} |\n")
            seeds = [r for k, r in controls.items() if k.startswith(f"{t}_untrained")]
            text += (f"| {t} untrained, 5 seeds | {np.mean([r['dev'] for r in seeds]):.4f} | "
                     f"{np.mean([r['fit'] for r in seeds]):.4f} | | | | "
                     f"{np.mean([r['scores'][MAIN]['auc_onset'] for r in seeds]):.1f} |\n")
        end = last_constant(log["config"])
        before, after = (next(p["rows"] for p in log["points"] if p["step"] == s) for s in (end - log["config"]["eval_every"], end))
        text += (f"\nFall of the error on dev between steps {end - log['config']['eval_every']} and {end}, the last two "
                 "evaluations with a constant learning rate: "
                 + ", ".join(f"{k.replace('_', ' ')} {100 * (1 - np.mean(after[k]['dev']) / np.mean(before[k]['dev'])):.1f}%"
                             for k in after) + ".\n")
        spent = np.mean([[p["encoder_s"], p["predictors_s"]] for p in log["train"]], 0)
        text += (f"\nPer step of {log['config']['batch']} windows: encoder {spent[0]:.2f} s, four predictors {spent[1]:.2f} s; "
                 f"one evaluation {np.mean([p['seconds'] for p in log['points']]):.0f} s.\n")
    Path(a.out + ".md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
