"""Usage: python frozen_table.py [--chosen results/dota/frozen_dev_chosen.csv] [--out results/dota/frozen_dev]

Results of the chosen configurations of the frozen models on the development split, next to their controls and to the
final baselines: on all frames and only on the frames that have a score in every method. Nothing is chosen here."""
import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

from evaluate import SUBSETS
from tad.data.dota import Clip, is_consistent, load_split, sample_clips, split_dev
from tad.eval.metrics import Alarms, AveragePrecision, Evaluator, alarm_threshold, bootstrap, fill_missing, interval
from tad.eval.position import position_baselines
from tad.scores import GIT_HASH, load_scores

SEEDS = 5
CONTROLS = ("copy", "average", "untrained")
AUC = ("auc", "auc_minmax", "auc_clip", "auc_position", "auc_onset")
OTHER = ("ap", "recall", "precision", "false_alarms", "delay", "detected")
THRESHOLD, MAIN = "anomaly_frequency", "auc_onset"
FEW = 20  # clips of a category


class Report:
    """All metrics of a method, as the mean over its seeds. Only the frames from `first` on count."""

    def __init__(self, seeds, clips, first, thresholds=None):
        labels = [c.labels for c in clips]
        # the position of a frame stays the one in the whole clip
        masked = [[np.where(np.arange(len(s)) < first, np.nan, s) for s in scores] for scores in seeds]
        self.evaluators = [Evaluator(s, labels) for s in masked]
        cut = [Clip(c.name, c.num_frames - first, max(c.start - first, 0), max(c.end - first, 0), c.category, c.ego,
                    c.source) for c in clips]
        rest = [[s[first:] for s in scores] for scores in seeds]
        y = np.concatenate([z[first:] for z in labels])
        self.clip = np.repeat(np.arange(len(cut)), [c.num_frames for c in cut])
        self.precision = [AveragePrecision(np.concatenate(s), y) for s in rest]
        self.thresholds = thresholds or [alarm_threshold(s, cut) for s in rest]
        self.alarms = [Alarms(s, cut, t) for s, t in zip(rest, self.thresholds, strict=True)]

    def __call__(self, weights=None):
        w = np.ones(self.clip.max() + 1) if weights is None else weights
        rows = [e(w) | {"ap": p(w[self.clip])} | a(w) for e, p, a in zip(self.evaluators, self.precision, self.alarms)]
        return {k: np.mean([r[k] for r in rows]) for k in rows[0]}


def restrict(methods, clips, first):
    """The scores on one set of frames: all of them (first = 0), completed as in the protocol, or from `first` on."""
    if not first:
        return {k: [fill_missing(s) for s in seeds] for k, seeds in methods.items()}
    for k, seeds in methods.items():
        if any(np.isnan(s[first:]).any() for scores in seeds for s in scores):
            raise ValueError(f"{k} has no score on some frames after {first}")
    return methods


def bounds(values):
    """95% interval; NaN if the metric is undefined in every sample, e.g. in a group without normal frames."""
    values = values[np.isfinite(values)]
    return interval(values) if len(values) else (np.nan, np.nan)


def analyse(job):
    """{method: values and intervals}, {(a, b): paired difference} for one set of clips and frames."""
    methods, dev, subset, first, pairs, samples = job
    filled = restrict(methods, dev, first)
    keep = [i for i, c in enumerate(dev) if SUBSETS[subset](c)]
    clips = [dev[i] for i in keep]
    # the thresholds come from all development clips, also for a subset
    reports = {k: Report([[s[i] for i in keep] for s in seeds], clips, first, Report(seeds, dev, first).thresholds)
               for k, seeds in filled.items()}
    boot = dict(zip(reports, bootstrap(list(reports.values()), [c.name for c in clips], samples)))
    value = {k: r() for k, r in reports.items()}
    rows = {k: {m: [value[k][m], *bounds(boot[k][m])] for m in (*AUC, *OTHER)} for k in reports}
    diff = {f"{a} - {b}": {m: [value[a][m] - value[b][m], *bounds(boot[a][m] - boot[b][m])] for m in AUC}
            for a, b in pairs}
    frames = np.concatenate([c.labels[first:] for c in clips])
    normal = [max(c.start - first, 0) for c in clips]
    return {"clips": len(clips), "frames": len(frames), "anomalous": 100 * frames.mean(), "before": sum(normal),
            "with_before": sum(n > 0 for n in normal), "rows": rows, "diff": diff}


def onset(seeds, clips, first=0):
    """auc_onset without an interval, mean over the seeds."""
    seeds = restrict({"": seeds}, clips, first)[""]
    return np.mean([Evaluator([np.where(np.arange(len(s)) < first, np.nan, s) for s in scores],
                              [c.labels for c in clips])()[MAIN] for scores in seeds])


def cell(v, digits=1, sign=""):
    return f"{v[0]:{sign}.{digits}f} [{v[1]:{sign}.{digits}f}, {v[2]:{sign}.{digits}f}]"


def metric_table(rows, metrics):
    lines = ["| method | " + " | ".join(metrics) + " |", "|---|" + "---:|" * len(metrics)]
    return "\n".join(lines + [f"| {k} | " + " | ".join(cell(r[m]) for m in metrics) + " |" for k, r in rows.items()])


def conclusion(model, sets):
    """The rule of PLAN.md: the whole interval above zero on both sets of frames."""
    d = [s["diff"][f"{model} surprise - {model} average"][MAIN] for s in sets]
    text = "; ".join(f"{name}: {cell(v, sign='+')}" for name, v in zip(("all frames", "common frames"), d))
    verdict = ("the predictor brings a signal beyond the average of the context" if all(v[1] > 0 for v in d) else
               "the predictor brings no signal beyond the average of the context")
    return f"- **{model}: {verdict}.** Surprise minus average, {MAIN}: {text}."


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chosen", default="results/dota/frozen_dev_chosen.csv")
    p.add_argument("--scores", default="scores/frozen_dev")
    p.add_argument("--clips", type=int, help="only a fixed random sample of the clips, for a trial")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", default="results/dota/frozen_dev")
    a = p.parse_args()
    paths, classic, convae, future = (yaml.safe_load(Path(f"configs/{n}.yaml").read_text()) for n in (
        "paths", "final_classic", "final_convae", "final_anopred"))
    fit, dev = split_dev([c for c in load_split(paths["annotations"], "train") if is_consistent(c)])
    clips = sample_clips(dev, a.clips)
    root = Path(paths["scores"])

    def load(path):
        return load_scores(path, clips)

    def trained(cfg):
        return [load(root / Path(r["config"]).stem / f"step{cfg['step']:06d}_{cfg['score']}.npz") for r in cfg["seeds"].values()]

    def control(name, kind):
        """Files of a control for a configuration of the surprise."""
        kinds = [f"untrained{i}" for i in range(SEEDS)] if kind == "untrained" else [kind]
        return [load(f"{a.scores}_controls/{name.replace('_surprise_', f'_{k}_')}.npz") for k in kinds]
    with open(a.chosen) as f:
        chosen = {(r["descriptor"], r["model"]): r["chosen"] for r in csv.DictReader(f)}
    models = sorted({m for m, _ in chosen}, reverse=True)
    methods = {k: [s] for k, s in position_baselines(clips, fit).items()}
    baselines = {"HOF + GMM": [load(classic["methods"]["hof_gmm_regions"]["scores"].format(split="dev"))],
                 "ConvAE, 3 seeds": trained(convae), "future frame, 3 seeds": trained(future)}
    methods |= baselines
    pairs = []
    for m in models:
        surprise, knn = f"{m} surprise", f"{m} kNN"
        methods |= {surprise: [load(f"{a.scores}/{chosen[m, 'surprise']}.npz")],
                    **{f"{m} {k}": control(chosen[m, "surprise"], k) for k in CONTROLS},
                    knn: [load(f"{a.scores}/{chosen[m, 'knn']}.npz")]}
        pairs += [(surprise, f"{m} {k}") for k in CONTROLS] + [(surprise, knn)]
        pairs += [(x, b) for x in (surprise, knn) for b in (THRESHOLD, *baselines)]
    if len(models) == 2:
        pairs += [(f"{models[0]} {k}", f"{models[1]} {k}") for k in ("surprise", "kNN")]
    first = 30 if any("_step2_" in n for n in chosen.values()) else 15

    jobs = [(methods, clips, subset, f, pairs, a.bootstrap) for subset in SUBSETS for f in (0, first)]
    with Pool(a.workers) as pool:
        done = pool.map(analyse, jobs, chunksize=1)
    results = {subset: done[2 * i:2 * i + 2] for i, subset in enumerate(SUBSETS)}

    whole = results["all"]
    titles = (f"All frames, those without a score completed with the first valid score of the clip",
              f"Common frames: from frame {first} on, where every method has its own score")
    text = [f"# Frozen models on the development split", "",
            f"{len(clips)} clips, 95% intervals from a bootstrap over clips (n = {a.bootstrap}). The configurations were chosen "
            f"on all frames of the same clips, by {MAIN}, so their values are optimistic. The threshold to pass is the "
            f"{THRESHOLD} baseline, which does not look at the image. Seeds: mean of the metrics.", "",
            "| model | method | chosen configuration |", "|---|---|---|",
            *(f"| {m} | {k} | `{n}` |" for (m, k), n in sorted(chosen.items(), reverse=True)), "", "## Main results"]
    for title, r in zip(titles, whole):
        text += ["", f"### {title}", "",
                 f"{r['frames']} frames, {r['anomalous']:.1f}% anomalous; {r['before']} frames before the anomaly, from "
                 f"{r['with_before']} clips.", "", metric_table(r["rows"], AUC)]
    text += ["", "## Conclusion on the predictor, by the rule fixed before the run", "",
             *(conclusion(m, whole) for m in models), "",
             f"## Paired differences, {MAIN}", "", "| difference | all frames | common frames |", "|---|---:|---:|",
             *(f"| {k} | " + " | ".join(cell(r["diff"][k][MAIN], sign="+") for r in whole) + " |" for k in whole[0]["diff"]),
             "", "## Other metrics", "",
             "They choose nothing. One threshold per method, exceeded by 10% of the development frames before the anomaly in the "
             "same set of frames. On the common frames, the delay is counted from the first common frame if the anomaly "
             "starts before it."]
    for title, r in zip(titles, whole):
        text += ["", f"### {title}", "", metric_table(r["rows"], OTHER)]
    text += ["", "## Ego and non-ego", "", "The configurations are those chosen on all clips."]
    key = [k for m in models for k in (*(f"{m} surprise - {m} {c}" for c in CONTROLS), f"{m} surprise - {THRESHOLD}",
                                       f"{m} kNN - {THRESHOLD}")]
    head = [f"{s}, {n}" for s in ("ego", "non_ego") for n in ("all frames", "common frames")]
    parts = [r for s in ("ego", "non_ego") for r in results[s]]
    text += ["", f"Clips: {parts[0]['clips']} ego, {parts[2]['clips']} non-ego. Metric: {MAIN}.", "",
             "| method | " + " | ".join(head) + " |", "|---|" + "---:|" * 4,
             *(f"| {k} | " + " | ".join(cell(r["rows"][k][MAIN]) for r in parts) + " |" for k in methods),
             *(f"| {k} | " + " | ".join(cell(r["diff"][k][MAIN], sign="+") for r in parts) + " |" for k in key)]
    text += ["", "## The 4 configurations of every model", "",
             f"{MAIN} without an interval, with the way to obtain the frame score of the chosen configuration. The frames "
             "from 30 on have a score in every configuration. No role in the choice.", "",
             "| configuration | all frames | frames from 30 on |", "|---|---:|---:|"]
    for (m, k), n in sorted(chosen.items(), reverse=True):
        for step in (1, 2):
            for setting in ("tmean", "tlast") if k == "surprise" else ("k1", "k5"):
                name = f"{m}_step{step}_{k}_{setting}_{'_'.join(n.rsplit('_', 2)[1:])}"
                s = [load(f"{a.scores}/{name}.npz")]
                text.append(f"| `{name}`{' (chosen)' if name == n else ''} | {onset(s, clips):.1f} | {onset(s, clips, 30):.1f} |")
    text += ["", "## Best of the 24 variants of every control", "",
             f"{MAIN} on all frames, without an interval. The conclusion does not use them.", "",
             "| model | method | best variant | value |", "|---|---|---|---:|"]
    for m in models:
        names = sorted(f.stem for f in Path(a.scores).glob(f"{m}_step*_surprise_*.npz"))
        for kind in ("surprise", *CONTROLS):
            values = {n: onset(control(n, kind) if kind != "surprise" else [load(f"{a.scores}/{n}.npz")], clips) for n in names}
            best = max(values, key=values.get)
            text.append(f"| {m} | {kind} | {best.split('_surprise_')[0].split('_')[-1]}, "
                        f"{', '.join(best.split('_surprise_')[1].split('_'))} | {values[best]:.1f} |")
    count = {}
    for c in clips:
        count[c.category] = count.get(c.category, 0) + 1
    large = sorted((k for k, n in count.items() if n >= FEW), key=lambda k: -count[k])
    groups = {k: [i for i, c in enumerate(clips) if c.category == k] for k in large}
    groups["other categories"] = [i for i, c in enumerate(clips) if c.category not in large]
    groups = {k: v for k, v in groups.items() if v}
    shown = [THRESHOLD, *baselines, *(f"{m} {k}" for m in models for k in ("surprise", "average", "kNN"))]
    text += ["", "## Categories, only for information", "",
             f"{MAIN} on all frames, without an interval; the groups are small. Categories with fewer than {FEW} clips are "
             "together.", "", "| method | " + " | ".join(f"{k} ({len(v)})" for k, v in groups.items()) + " |",
             "|---|" + "---:|" * len(groups)]
    for k in shown:
        full = [fill_missing(s) for s in methods[k]]
        text.append(f"| {k} | " + " | ".join(
            f"{onset([[s[i] for i in v] for s in full], [clips[i] for i in v]):.1f}" for v in groups.values()) + " |")
    text = "\n".join(text) + "\n"
    print(text)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".md").write_text(text)
    Path(a.out + ".json").write_text(json.dumps({"git": GIT_HASH, "first": first, "chosen": {f"{m} {k}": n for (m, k), n in chosen.items()},
                                                 "results": results}, indent=1, default=float))


if __name__ == "__main__":
    main()
