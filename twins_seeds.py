"""Usage: python twins_seeds.py [--out results/dota/twins_seeds]

The chosen twins with three seeds on the development split: auc_onset, paired differences, and how well the pixels of the
context are rebuilt from its tokens. Nothing is chosen here; the verdict is given on the test split."""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

from tad.config import load_config
from tad.data.dota import is_consistent, load_split, split_dev
from tad.eval.metrics import interval
from tad.eval.position import position_baselines
from tad.future import window_index
from tad.scores import GIT_HASH, load_scores
from tad.twins import SEEN, TARGETS, score_variants
from twins_choice import COMMON, cell, onset

SEEDS, STEP = (0, 1, 2), 2
CHOSEN = {("vjepa2", "latent"): "mean_s1", ("vjepa2", "pixel"): "max_s1",         # results/dota/twins_dev.md
          ("videomae", "latent"): "max_s1", ("videomae", "pixel"): "max_s1"}
ENCODERS = ("vjepa2", "videomae")
OTHERS = {"HOF + GMM": ["hof_gmm_regions"], "future frame prediction": [f"future_frame_seed{s}" for s in SEEDS],
          "V-JEPA 2 surprise, original predictor": ["vjepa2_surprise"]}


def run_of(encoder, seed):
    return Path("runs") / (f"twins_{encoder}_step2" + (f"_seed{seed}" if seed else ""))


def mean_of(results):
    """results: [(value, bootstrap values)], one per seed -> the mean of the metric, not of the scores."""
    return np.mean([r[0] for r in results]), np.mean([r[1] for r in results], 0)


def ratio(a, b, samples=2000, seed=0):
    """Mean of a / mean of b, both one value per clip, with its interval over the clips."""
    a, b = np.asarray(a), np.asarray(b)
    draw = np.random.default_rng(seed).integers(0, len(a), (samples, len(a)))
    return a.mean() / b.mean(), *interval(a[draw].mean(1) / b[draw].mean(1))


def reading(low, high):
    """The table of the protocol, point 9a."""
    names = ["at most 0.5: the tokens keep much of the detail", "between 0.5 and 0.9: both matter",
             "at least 0.9: the seen frames are not rebuilt well either"]
    first, last = (0 if x <= 0.5 else 1 if x < 0.9 else 2 for x in (low, high))
    return names[first] if first == last else "the interval crosses a limit: " + " / ".join(names[first:last + 1])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--paths", default="configs/paths.yaml")
    p.add_argument("--out", default="results/dota/twins_seeds")
    a = p.parse_args()
    root = yaml.safe_load(Path(a.paths).read_text())["annotations"]
    fit, clips = split_dev([c for c in load_split(root, "train") if is_consistent(c)])
    labels, lengths = [c.labels for c in clips], np.array([c.num_frames for c in clips])
    index = window_index(lengths, np.r_[0, np.cumsum(lengths)[:-1]], step=STEP)
    offset = np.r_[0, np.cumsum(lengths)[:-1]]
    rng, n = np.random.default_rng(0), len(clips)
    samples = [np.bincount(rng.integers(0, n, n), minlength=n).astype(float) for _ in range(a.bootstrap)]

    scores, steps, logs = {}, {}, {}
    for e in ENCODERS:
        steps |= {(e, k.split("_")[0]): at for k, at in load_config(f"configs/{run_of(e, 1).name}.yaml")["predictors"].items()}
        for s in SEEDS:
            logs[e, s] = json.loads((run_of(e, s) / "log.json").read_text())
        for t in TARGETS:
            variants = {CHOSEN[e, u] for u in TARGETS}
            for s in SEEDS:
                with np.load(run_of(e, s) / f"errors_step{steps[e, t]:06d}.npz") as f:
                    every = score_variants(f[f"{t}_low"], index, lengths, offset)
                scores |= {(e, t, s, v): every[v] for v in variants}
            with np.load(run_of(e, 0) / "errors_controls.npz") as f:
                every = score_variants(f[f"{t}_average"], index, lengths, offset)
            scores |= {(e, t, "average", v): every[v] for v in variants}
    other = {"anomaly frequency at frame t": [position_baselines(clips, fit)["anomaly_frequency"]]}
    other |= {k: [load_scores(f"scores/final_dev/{f}.npz", clips) for f in v] for k, v in OTHERS.items()}
    with Pool(a.workers) as pool:
        def run(jobs, first):
            return dict(zip(jobs, pool.map(onset, [(s, labels, first, samples) for s in jobs.values()])))
        sets = [run(scores, 0), run(scores, COMMON)]
        flat = run({(k, i): s for k, v in other.items() for i, s in enumerate(v)}, 0)
    baseline = {k: mean_of([flat[k, i] for i in range(len(v))]) for k, v in other.items()}
    twin = [{(e, t, v): mean_of([r[e, t, s, v] for s in SEEDS]) for (e, t, x, v) in r if x == 0} for r in sets]

    def gap(x, y):
        return cell(x[0] - y[0], *interval(x[1] - y[1]))
    text = (f"The chosen twins on the DoTA development split: {n} clips, auc_onset, mean of the metric over 3 seeds, paired "
            f"bootstrap over the clips (n = {a.bootstrap}), commit {GIT_HASH}. The settings were chosen on the same clips with "
            f"seed 0, so the values are optimistic; the verdict is given on the test split. Common frames: from frame {COMMON} on."
            "\n\n| encoder | twin | score | training step | seed 0 | seed 1 | seed 2 | mean |\n|---|---|---|---:|---:|---:|---:|---:|\n")
    for (e, t), v in CHOSEN.items():
        m = twin[0][e, t, v]
        low, high = interval(m[1])
        text += (f"| {e} | {t} | {v} | {steps[e, t]} | " + " | ".join(f"{sets[0][e, t, s, v][0]:.1f}" for s in SEEDS)
                 + f" | {m[0]:.1f} [{low:.1f}, {high:.1f}] |\n")
    text += ("\n## Differences\n\n| encoder | difference | all frames | common frames | seeds 0, 1, 2 (all frames) |\n"
             "|---|---|---:|---:|---|\n")
    for e in ENCODERS:
        v, w = (CHOSEN[e, t] for t in TARGETS)
        x, y, ax, ay = ("latent", v), ("pixel", w), ("latent", "average", v), ("pixel", "average", w)
        rows = [("latent minus pixel", [(m[e, *x], m[e, *y]) for m in twin],
                 [sets[0][e, "latent", s, v][0] - sets[0][e, "pixel", s, w][0] for s in SEEDS]),
                ("latent minus average of the context", [(m[e, *x], r[e, *ax]) for m, r in zip(twin, sets)],
                 [sets[0][e, "latent", s, v][0] - sets[0][e, *ax][0] for s in SEEDS]),
                ("pixel minus average of the context", [(m[e, *y], r[e, *ay]) for m, r in zip(twin, sets)],
                 [sets[0][e, "pixel", s, w][0] - sets[0][e, *ay][0] for s in SEEDS]),
                ("latent minus pixel, averages of the context", [(r[e, *ax], r[e, *ay]) for r in sets], [])]
        rows += [(f"latent minus pixel, both with {u}", [(m[e, "latent", u], m[e, "pixel", u]) for m in twin],
                  [sets[0][e, "latent", s, u][0] - sets[0][e, "pixel", s, u][0] for s in SEEDS]) for u in sorted({v, w}, reverse=True)]
        for title, pairs, seeds in rows:
            text += f"| {e} | {title} | " + " | ".join(gap(*q) for q in pairs) + " | " + ", ".join(f"{d:+.1f}" for d in seeds) + " |\n"
    text += "\n## Against the earlier methods, all frames\n\n| method | auc_onset | " + " | ".join(
        f"{e}, {t} minus it" for e, t in CHOSEN) + " |\n|---|---:|" + "---:|" * len(CHOSEN) + "\n"
    for k, b in baseline.items():
        text += f"| {k} | {b[0]:.1f} | " + " | ".join(gap(twin[0][e, t, v], b) for (e, t), v in CHOSEN.items()) + " |\n"
    text += ("\n## Pixels of the context rebuilt from its tokens\n\nDiagnostic with seed 1, without an anomaly score: the same "
             "predictor as the pixel twin, asked for the frames that the encoder has seen. Mean absolute error on normal frames, "
             "at the training step of the pixel twin; intervals over the clips.\n\n| encoder | error on the seen frames | constant "
             "per place, seen frames | error of the pixel twin on the later frames | seen / later | reading |\n"
             "|---|---:|---:|---:|---:|---|\n")
    for e in ENCODERS:
        log = logs[e, 1]
        rows = next(q["rows"] for q in log["points"] if q["step"] == steps[e, "pixel"])
        known, later = (rows[f"{t}_low"]["dev"] for t in (SEEN, "pixel"))
        r = ratio(known, later)
        text += (f"| {e} | {np.mean(known):.4f} | {np.mean(log['controls'][SEEN + '_constant']['dev']):.4f} | {np.mean(later):.4f} | "
                 f"{r[0]:.2f} [{r[1]:.2f}, {r[2]:.2f}] | {reading(*r[1:])} |\n")
    Path(a.out + ".md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
