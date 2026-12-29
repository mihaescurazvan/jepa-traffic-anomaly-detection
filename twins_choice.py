"""Usage: python twins_choice.py [--suffix _double] [--encoders vjepa21 --step 2] [--out results/dota/twins_dev]

Budget rule, choice of the training step, of the step between frames, of the learning rate and of the score of the twins
on the development split, then their paired differences to each other and to the average of the context.
With --step, the step between frames is already chosen and only the rest is."""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

from choose import ORDER
from tad.data.dota import is_consistent, load_split, split_dev
from tad.eval.metrics import Evaluator, fill_missing, interval
from tad.future import window_index
from tad.reconstruction import MAIN
from tad.scores import GIT_HASH
from tad.twins import TARGETS, last_constant, score_variants

ENCODERS, STEPS, RATES = ("vjepa2", "videomae"), (1, 2), ("low", "high")
COMMON = 30     # first frame with a score at both steps
LIMIT = 2       # %, fall of the error that doubles the budget


def run_name(encoder, step):
    return f"twins_{encoder}" + ("_step2" if step == 2 else "")


def falls(log):
    """{predictor: fall of the error on normal frames, in %} between the last two evaluations with a constant rate."""
    end = last_constant(log["config"])
    before, after = (next(p["rows"] for p in log["points"] if p["step"] == s)
                     for s in (end - log["config"]["eval_every"], end))
    return {k: 100 * (1 - np.mean(after[k]["dev"]) / np.mean(before[k]["dev"])) for k in after}


def best_step(log, name):
    """Training step with the highest auc_onset of the mean error; the first one in a tie."""
    return max(log["points"], key=lambda p: (p["rows"][name]["scores"][MAIN]["auc_onset"], -p["step"]))["step"]


def rank(trial):
    """Simplicity of (rate, score variant): the low rate first, then the order of choose.py."""
    r, variant = trial
    pool, smooth = variant.split("_")
    return RATES.index(r), ORDER[2].index(pool), ORDER[3].index(smooth)


def choose_trial(trials):
    """trials: {(rate, variant): (value, bootstrap values)}. The simplest one not clearly worse than the best."""
    best = max(trials, key=lambda k: trials[k][0])
    tied = [k for k in trials if k == best or interval(trials[best][1] - trials[k][1])[0] <= 0]
    return min(tied, key=rank), best, len(tied)


def choose_frame_step(value, boot):
    """value and boot: {step: mean over the four models, each at its best trial}. Step 1 unless step 2 is clearly better."""
    d = interval(boot[2] - boot[1])
    return (2 if d[0] > 0 else 1), (value[2] - value[1], *d)


def onset(job):
    """auc_onset of one method and its values under resampling of the clips, on the frames from `first` on."""
    scores, labels, first, samples = job
    if first:
        # the position of a frame stays the one in the whole clip
        scores = [np.where(np.arange(len(s)) < first, np.nan, s) for s in scores]
        if any(np.isnan(s[first:]).any() for s in scores):
            raise ValueError(f"a frame after {first} has no score")
    else:
        scores = fill_missing(scores)
    ev = Evaluator(scores, labels)
    return ev.stratified(ev.onset, np.ones(len(ev.clip))), np.array([ev.stratified(ev.onset, w[ev.clip]) for w in samples])


def cell(value, low, high):
    return f"{value:+.1f} [{low:+.1f}, {high:+.1f}]"


def run_with(run, step, log):
    """File of the errors; the evaluations before a continuation are in the folder of the first run."""
    if "continued" in log and (step is None or step <= log["continued"]["step"]):
        run = run.parent / log["continued"]["run"]
    return run / ("errors_controls.npz" if step is None else f"errors_step{step:06d}.npz")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suffix", default="", help="end of the names of the runs, for the larger budget")
    p.add_argument("--encoders", nargs="+", default=list(ENCODERS))
    p.add_argument("--step", type=int, choices=STEPS, help="step between frames, if it is already chosen")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--paths", default="configs/paths.yaml")
    p.add_argument("--out", default="results/dota/twins_dev")
    a = p.parse_args()
    root = yaml.safe_load(Path(a.paths).read_text())["annotations"]
    clips = split_dev([c for c in load_split(root, "train") if is_consistent(c)])[1]
    labels, lengths = [c.labels for c in clips], np.array([c.num_frames for c in clips])
    offset = np.r_[0, np.cumsum(lengths)[:-1]]
    rng, n = np.random.default_rng(0), len(clips)
    samples = [np.bincount(rng.integers(0, n, n), minlength=n).astype(float) for _ in range(a.bootstrap)]

    logs, steps, scores = {}, {}, {}
    compared = (a.step,) if a.step else STEPS
    for key in ((e, s) for e in a.encoders for s in compared):
        run, index = Path("runs") / (run_name(*key) + a.suffix), window_index(lengths, offset, step=key[1])
        logs[key] = json.loads((run / "log.json").read_text())
        for t in TARGETS:
            for r in RATES:
                steps[*key, t, r] = best_step(logs[key], f"{t}_{r}")
                with np.load(run_with(run, steps[*key, t, r], logs[key])) as f:
                    for v, s in score_variants(f[f"{t}_{r}"], index, lengths, offset).items():
                        scores[*key, t, r, v] = s
            with np.load(run_with(run, None, logs[key])) as f:
                for v, s in score_variants(f[f"{t}_average"], index, lengths, offset).items():
                    scores[*key, t, "average", v] = s
    with Pool(a.workers) as pool:
        every = dict(zip(scores, pool.map(onset, [(s, labels, 0, samples) for s in scores.values()], chunksize=2)))

        models = [(e, t) for e in a.encoders for t in TARGETS]
        trials = {(e, s, t): {k[3:]: x for k, x in every.items() if k[:3] == (e, s, t) and k[3] in RATES}
                  for e, t in models for s in compared}
        value, boot = {}, {}
        for s in compared:
            top = [max(trials[e, s, t].values(), key=lambda x: x[0]) for e, t in models]
            value[s], boot[s] = np.mean([x[0] for x in top]), np.mean([x[1] for x in top], 0)
        step, step_diff = (a.step, None) if a.step else choose_frame_step(value, boot)
        picked = {(e, t): choose_trial(trials[e, step, t]) for e, t in models}
        used = [k for k in scores if k[1] == step]
        common = dict(zip(used, pool.map(onset, [(scores[k], labels, COMMON, samples) for k in used], chunksize=2)))

    def difference(x, y):
        """One cell for all frames and one for the common ones."""
        return [cell(d[x][0] - d[y][0], *interval(d[x][1] - d[y][1])) for d in (every, common)]

    text = (f"Twins on the DoTA development split: {n} clips, auc_onset, paired bootstrap over the clips (n = {a.bootstrap}), "
            f"seed 0, commit {GIT_HASH}. The values of chosen configurations are optimistic, because they were chosen on the "
            f"same clips. Common frames: from frame {COMMON} on.\n\n## Budget rule\n\n"
            f"Fall of the error on normal frames between the last two evaluations with a constant learning rate, in %. The "
            f"budget is doubled for all if one value is above {LIMIT}%.\n\n| encoder | step | steps compared | "
            + " | ".join(f"{t} {r}" for t in TARGETS for r in RATES) + " |\n|---|---:|---|" + "---:|" * 4 + "\n")
    largest = -np.inf
    for (e, s), log in logs.items():
        f, end = falls(log), last_constant(log["config"])
        largest = max(largest, *f.values())
        text += (f"| {e} | {s} | {end - log['config']['eval_every']} and {end} | "
                 + " | ".join(f"{f[f'{t}_{r}']:.2f}" for t in TARGETS for r in RATES) + " |\n")
    text += f"\n**Largest fall {largest:.2f}%: the budget is {'to be doubled' if largest > LIMIT else 'not doubled'}.**\n"
    text += ("\n## Every training\n\nMean error score without smoothing, at the training step with the highest auc_onset.\n\n"
             "| encoder | step | twin | rate | training step | auc_onset | best of the 6 scores | average of the context |\n"
             "|---|---:|---|---|---:|---:|---:|---:|\n")
    for (e, s, t, r), k in steps.items():
        six = {v: every[e, s, t, r, v][0] for v in (x[4] for x in every if x[:4] == (e, s, t, r))}
        v = max(six, key=six.get)
        text += (f"| {e} | {s} | {t} | {r} | {k} | {every[e, s, t, r, MAIN][0]:.1f} | {six[v]:.1f} ({v}) | "
                 f"{every[e, s, t, 'average', MAIN][0]:.1f} |\n")
    reason = (f"Step 2 minus step 1, mean of the four models at their best trial: {cell(*step_diff)}." if step_diff else
              "The step between frames is the one chosen earlier with the other encoders.")
    text += (f"\n## Choice\n\n{reason} **Step between frames: {step}.**\n\n"
             "| encoder | twin | chosen | auc_onset | best trial | tied |\n|---|---|---|---:|---|---:|\n")
    for (e, t), (pick, best, tied) in picked.items():
        x = every[e, step, t, *pick]
        low, high = interval(x[1])
        text += (f"| {e} | {t} | {', '.join(pick)} | {x[0]:.1f} [{low:.1f}, {high:.1f}] | {', '.join(best)}: "
                 f"{every[e, step, t, *best][0]:.1f} | {tied}/12 |\n")
    text += "\n## Differences\n\n| encoder | difference | all frames | common frames |\n|---|---|---:|---:|\n"
    for e in a.encoders:
        latent, pixel = ((e, step, t, *picked[e, t][0]) for t in TARGETS)
        mean = [(*k[:3], "average", k[4]) for k in (latent, pixel)]
        rows = [("latent minus pixel", latent, pixel), ("latent minus average of the context", latent, mean[0]),
                ("pixel minus average of the context", pixel, mean[1]),
                ("latent minus pixel, averages of the context", *mean)]
        for title, x, y in rows:
            text += f"| {e} | {title} | " + " | ".join(difference(x, y)) + " |\n"
    text += ("\n## Latent minus pixel at the same rate and score\n\nWithout a role in the verdict.\n\n"
             "| encoder | rate | score | all frames | common frames |\n|---|---|---|---:|---:|\n")
    for e in a.encoders:
        for r, v in sorted({picked[e, t][0] for t in TARGETS}, key=rank):
            text += f"| {e} | {r} | {v} | " + " | ".join(difference(*((e, step, t, r, v) for t in TARGETS))) + " |\n"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
