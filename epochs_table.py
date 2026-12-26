"""Usage: python epochs_table.py --runs convae [--out results/dota/convae_epochs]

Development results of the trained models at every evaluated step, next to the position baselines, and the choice:
first the step, by the main score, then the way to obtain the frame score, only at that step."""
import argparse
import csv
import json
import zipfile
from pathlib import Path

import yaml

from choose import CRITERION, ORDER
from tad.data.dota import is_consistent, load_split, split_dev
from tad.eval.metrics import Evaluator, bootstrap, fill_missing, interval
from tad.eval.position import position_baselines
from tad.reconstruction import MAIN, SECONDARY, VARIANTS
from tad.scores import load_scores

METRICS = ["auc", "auc_minmax", "minmax_objects", "auc_position", "auc_onset"]


def with_objects(root, clips):
    """Clips of a known category with at least one annotated object: the subset of the DoTA paper (p. 11)."""
    with zipfile.ZipFile(Path(root) / "DoTA_annotations.zip") as z:
        files = {Path(n).stem: n for n in z.namelist() if n.endswith(".json") and "__MACOSX" not in n}
        return [c.category != "unknown" and any(f["objects"] for f in json.loads(z.read(files[c.name]))["labels"])
                for c in clips]


def metrics(scores, clips, use):
    labels = [c.labels for c in clips]
    m = Evaluator(scores, labels)()
    part = Evaluator([s for s, u in zip(scores, use) if u], [y for y, u in zip(labels, use) if u])()
    return {k: round(float(part["auc_minmax"] if k == "minmax_objects" else m[k]), 2) for k in METRICS}


def simplicity(variant):
    """Rank of a variant in the order of choose.py: pooling, then smoothing."""
    pool, sm = variant.split("_")
    return ORDER[2].index(pool), ORDER[3].index(sm)


def choose_variant(values, samples):
    """The rule of choose.py: the simplest variant that is not clearly worse than the best one.

    values: {variant: criterion}; samples: {variant: bootstrap values}, paired."""
    best = max(values, key=values.get)
    tied = [v for v in values if v == best or interval(samples[best] - samples[v])[0] <= 0]
    return min(tied, key=simplicity), best


def onset_samples(methods, clips, n):
    labels = [c.labels for c in clips]
    boot = bootstrap([Evaluator(s, labels) for s in methods.values()], [c.name for c in clips], n)
    return {k: b[CRITERION] for k, b in zip(methods, boot)}


def line(cells, m):
    return "| " + " | ".join([*cells, *(f"{m[k]:.1f}" for k in METRICS)]) + " |"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--bootstrap", type=int, default=500)
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--out", default="results/dota/convae_epochs")
    a = ap.parse_args()
    paths = yaml.safe_load(Path(a.paths).read_text())
    fit, dev = split_dev([c for c in load_split(paths["annotations"], "train") if is_consistent(c)])
    use = with_objects(paths["annotations"], dev)
    position = position_baselines(dev, fit)
    threshold = position["anomaly_frequency"]

    rows, chosen, header = [], "", ["score", "step", "epoch", "error on normal frames", *METRICS]
    text = (f"DoTA dev: {len(dev)} clips, {sum(use)} of them with objects and a known category (`minmax_objects`). "
            f"The main score is causal ({MAIN}: error of the last frame of the window that ends at the frame). "
            "`noncausal`: mean over all windows with the frame. `official`: separate windows, as in the DoTA code.\n\n"
            f"| {' | '.join(header)} |\n|---|{'---:|' * (len(header) - 1)}\n")
    for name, s in position.items():
        text += line([name, "", "", ""], metrics(s, dev, use)) + "\n"
    for run in a.runs:
        def scores(step, v):
            return fill_missing(load_scores(Path(paths["scores"]) / run / f"step{step:06d}_{v}.npz", dev))
        points, main_score = json.loads((Path("runs") / run / "log.json").read_text())["points"], {}
        for p in points:
            for v in (*VARIANTS, *SECONDARY):
                m = metrics(scores(p["step"], v), dev, use)
                rows.append({"run": run, "step": p["step"], "epoch": p["epoch"], "score": v,
                             "error_normal": p["error_normal"], **m})
                if v == MAIN:
                    main_score[p["step"]] = m[CRITERION]
                if v in (MAIN, *SECONDARY):
                    text += line([run if v == MAIN else f"{run}, {v}", str(p["step"]), f"{p['epoch']:.2f}",
                                  f"{p['error_normal']:.5f}"], m) + "\n"
        step, last = max(main_score, key=main_score.get), points[-1]["step"]
        by_error = min(points, key=lambda p: p["error_normal"])["step"]
        methods = {"frequency": threshold, **{v: scores(step, v) for v in VARIANTS}}
        samples = onset_samples(methods, dev, a.bootstrap)
        values = {r["score"]: r[CRITERION] for r in rows if r["run"] == run and r["step"] == step
                  and r["score"] in VARIANTS}
        variant, best = choose_variant(values, samples)
        low, high = interval(samples[variant] - samples["frequency"])
        base = metrics(threshold, dev, use)[CRITERION]
        final = {r["score"]: r[CRITERION] for r in rows if r["run"] == run and r["step"] == last}
        chosen += (f"- {run}: step {step} by `{CRITERION}` of {MAIN} ({main_score[step]:.1f}); at this step {variant} is "
                   f"chosen ({values[variant]:.1f}; the highest is {best}, {values[best]:.1f}). Difference to the anomaly "
                   f"frequency at frame t: {values[variant] - base:+.1f} [{low:.1f}, {high:.1f}]. Last step, {last}: "
                   f"{MAIN} {final[MAIN]:.1f}, {variant} {final[variant]:.1f}. Lowest error on normal frames: step "
                   f"{by_error}, {MAIN} {main_score[by_error]:.1f}.\n")
    text += f"\nIntervals: 95%, paired bootstrap over clips (n = {a.bootstrap}).\n\n" + chosen
    print(text)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".md").write_text(text)
    with open(a.out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
