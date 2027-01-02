"""Usage: python scratch_choice.py [--approved scratch_latent_low_full ...] [--out results/dota/scratch_dev]

Choice of the twins trained from scratch on the development split, by auc_onset: training step, then learning rate, weight of
SIGReg and score. Only trainings that passed the tests of collapse are evaluated; a marked one needs --approved."""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

from choose import ORDER
from scratch_checks import RATES, RUNS, allowed_steps, load_log, state
from tad.data.dota import is_consistent, load_split, split_dev
from tad.eval.metrics import interval
from tad.future import window_index
from tad.models.lewm import TARGETS
from tad.reconstruction import MAIN
from tad.scores import GIT_HASH
from tad.twins import score_variants
from train_scratch import LENGTH
from twins_choice import cell, onset

PLAIN = {"latent": ("full", "small"), "pixel": ("small", "full")}      # order of the weights: published; without SIGReg


def select(logs, approved):
    """(trainings to evaluate, marked ones without approval). A stopped training cannot be approved."""
    states = {r: state(log) for r, log in logs.items()}
    wrong = [r for r in approved if states.get(r) != "marked"]
    if wrong:
        raise ValueError(f"{wrong}: only a marked training can be approved")
    return ([r for r, s in states.items() if s == "passed" or r in approved],
            [r for r, s in states.items() if s == "marked" and r not in approved])


def rank(trial):
    """Simplicity of (training, score): the published rate, then the order of the weights, then that of choose.py."""
    run, variant = trial
    target, r, weight = run.split("_")[1:4]
    pool, smooth = variant.split("_")
    return RATES.index(r), PLAIN[target].index(weight), ORDER[2].index(pool), ORDER[3].index(smooth)


def choose_trial(trials):
    """trials: {(training, score): (value, bootstrap values)}. The simplest one not clearly worse than the best."""
    best = max(trials, key=lambda k: trials[k][0])
    tied = [k for k in trials if k == best or interval(trials[best][1] - trials[k][1])[0] <= 0]
    return min(tied, key=rank), best, len(tied)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="+", default=RUNS)
    p.add_argument("--approved", nargs="*", default=[], help="marked trainings that may be evaluated")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--paths", default="configs/paths.yaml")
    p.add_argument("--out", default="results/dota/scratch_dev")
    a = p.parse_args()
    logs = {r: load_log(r) for r in a.runs}
    runs, waiting = select(logs, a.approved)
    if waiting:
        sys.exit(f"marked, to be looked at before any AUC: {', '.join(waiting)}")
    missing = [t for t in TARGETS if not any(r.split("_")[1] == t for r in runs)]
    if missing:
        sys.exit(f"no training left for: {', '.join(missing)}")
    root = yaml.safe_load(Path(a.paths).read_text())["annotations"]
    clips = split_dev([c for c in load_split(root, "train") if is_consistent(c)])[1]
    labels, lengths = [c.labels for c in clips], np.array([c.num_frames for c in clips])
    offset, n = np.r_[0, np.cumsum(lengths)[:-1]], len(clips)
    rng = np.random.default_rng(0)
    samples = [np.bincount(rng.integers(0, n, n), minlength=n).astype(float) for _ in range(a.bootstrap)]

    def scores_of(run, step, name="model"):
        index = window_index(lengths, offset, LENGTH, logs[run]["config"]["step"], stride=1)
        with np.load(Path("runs") / run / f"errors_step{step:06d}.npz") as f:
            return score_variants(f[name], index, lengths, offset)
    with Pool(a.workers) as pool:
        curve = {(r, s): scores_of(r, s)[MAIN] for r in runs for s in allowed_steps(logs[r])}
        value = dict(zip(curve, (x[0] for x in pool.imap(onset, [(s, labels, 0, []) for s in curve.values()]))))
        steps = {r: max((s for q, s in value if q == r), key=lambda s: (value[r, s], -s)) for r in runs}
        jobs = {(r, name, v): s for r in runs for name in ("model", "average", "copy", "spread") for v, s in scores_of(r, steps[r], name).items()}
        every = dict(zip(jobs, pool.map(onset, [(s, labels, 0, samples) for s in jobs.values()], chunksize=2)))
    picked = {t: choose_trial({(r, v): x for (r, name, v), x in every.items() if name == "model" and r.split("_")[1] == t}) for t in TARGETS}

    def full(key):
        x = every[key]
        low, high = interval(x[1])
        return f"{x[0]:.1f} [{low:.1f}, {high:.1f}]"

    def difference(x, y):
        return cell(every[x][0] - every[y][0], *interval(every[x][1] - every[y][1]))
    text = (f"Twins trained from scratch on the DoTA development split: {n} clips, auc_onset, paired bootstrap over the clips (n = {a.bootstrap}), "
            f"commit {GIT_HASH}. The values of chosen configurations are optimistic, because they were chosen on the same clips.\n\n"
            "| training | tests | training step | auc_onset | best of the 6 scores | mean of the context | copy | spread of the predictions |\n"
            "|---|---|---:|---:|---:|---:|---:|---:|\n")
    for r in a.runs:
        if r not in runs:
            text += f"| {r} | {state(logs[r])} | – | – | – | – | – | – |\n"
            continue
        v = max((k[2] for k in every if k[:2] == (r, "model")), key=lambda v: every[r, "model", v][0])
        text += (f"| {r} | {state(logs[r])} | {steps[r]} | {every[r, 'model', MAIN][0]:.1f} | {every[r, 'model', v][0]:.1f} ({v}) | "
                 + " | ".join(f"{every[r, k, MAIN][0]:.1f}" for k in ("average", "copy", "spread")) + " |\n")
    text += "\n| twin | chosen | training step | auc_onset | best trial | tied |\n|---|---|---:|---:|---|---:|\n"
    for t, ((r, v), best, tied) in picked.items():
        text += f"| {t} | {r}, {v} | {steps[r]} | {full((r, 'model', v))} | {', '.join(best)}: {every[best[0], 'model', best[1]][0]:.1f} | {tied} |\n"
    (lr, lv), (pr, pv) = (picked[t][0] for t in TARGETS)
    (blr, blv), (bpr, bpv) = (picked[t][1] for t in TARGETS)
    text += ("\n| difference | auc_onset |\n|---|---:|\n"
             f"| latent minus pixel | {difference((lr, 'model', lv), (pr, 'model', pv))} |\n"
             f"| latent minus its mean of the context | {difference((lr, 'model', lv), (lr, 'average', lv))} |\n"
             f"| pixel minus its mean of the context | {difference((pr, 'model', pv), (pr, 'average', pv))} |\n\n"
             "## Best trials, without a role in the verdict\n\nThe same difference between the trials with the highest auc_onset, before the rule "
             "for ties. Both values are more optimistic than those of the chosen trials.\n\n"
             f"| latent | pixel | latent minus pixel |\n|---|---|---:|\n| {blr}, {blv} | {bpr}, {bpv} | "
             f"{difference((blr, 'model', blv), (bpr, 'model', bpv))} |\n")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
