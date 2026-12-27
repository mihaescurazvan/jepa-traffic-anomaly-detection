"""Usage: python evaluate.py --scores scores/a.npz b=scores/b0.npz,scores/b1.npz [--split dev] [--subset ego]

Compares methods with the position baselines, with 95% intervals. The test split is the official val split.
name=file,file,... is one method with several seeds: the mean of every metric, not the metric of averaged scores.
With --labels, another dataset: a json file with {clip: {"num_frames": n, "anomalies": [[start, end), ...]}}."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from tad.data.dota import Clip, is_consistent, load_split, sample_clips, split_dev
from tad.eval.metrics import Alarms, AveragePrecision, Evaluator, alarm_threshold, bootstrap, fill_missing, interval, normal_level
from tad.eval.position import middle, position_baselines, random_score
from tad.scores import load_scores

REPORTED = ("ap", "recall", "precision", "false_alarms", "delay", "detected")  # they choose nothing
SUBSETS = {"all": lambda c: True, "ego": lambda c: c.ego, "non_ego": lambda c: not c.ego}


def labelled_clips(path):
    """Clips and frame labels of a labels file; a clip can have several anomalies."""
    clips, labels = [], []
    for name, d in sorted(json.loads(Path(path).read_text()).items()):
        y = np.zeros(d["num_frames"], np.int8)
        for start, end in d["anomalies"]:
            y[start:end] = 1
        clips.append(Clip(name, len(y), 0, 0, "", False, name))
        labels.append(y)
    return clips, labels


class Report:
    """All metrics of a method. seeds: one list of scores per seed; thresholds: one per seed, None without alarms."""

    def __init__(self, seeds, labels, clips, thresholds):
        self.evaluators = [Evaluator(s, labels) for s in seeds]
        self.precision = [AveragePrecision(np.concatenate(s), np.concatenate(labels)) for s in seeds]
        self.clip = np.repeat(np.arange(len(labels)), [len(y) for y in labels])
        self.alarms = [Alarms(s, clips, t) for s, t in zip(seeds, thresholds, strict=True)] if thresholds else []

    def __call__(self, weights=None):
        weights = np.ones(self.clip.max() + 1) if weights is None else weights
        rows = [ev(weights) | {"ap": ap(weights[self.clip])} for ev, ap in zip(self.evaluators, self.precision)]
        rows = [row | alarms(weights) for row, alarms in zip(rows, self.alarms)] if self.alarms else rows
        return {k: np.mean([row[k] for row in rows]) for k in rows[0]}


def parse(argument):
    """(name or None, files) of an argument of --scores."""
    name, files = argument.split("=", 1) if "=" in argument else (None, argument)
    return name, files.split(",")


def table(rows, metrics):
    lines = ["| method | " + " | ".join(metrics) + " |", "|---|" + "---:|" * len(metrics)]
    for r in rows:
        cells = [f"{r[m]:.1f} [{r[m + '_low']:.1f}, {r[m + '_high']:.1f}]" for m in metrics]
        lines.append(f"| {r['method']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", nargs="*", default=[])
    ap.add_argument("--dev-scores", nargs="*", default=[],
                    help="with --split test: the development scores of the same methods, for the alarm thresholds")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--subset", choices=list(SUBSETS), default="all")
    ap.add_argument("--labels", default=None, help="labels file of a dataset other than DoTA")
    ap.add_argument("--clips", type=int, default=None, help="only a fixed random sample of the clips")
    ap.add_argument("--resample", choices=["clip", "source"], default="clip", help="unit of the bootstrap")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--out", default=None, help="prefix of the .md and .csv tables")
    a = ap.parse_args()

    if a.split == "test" and len(a.dev_scores) != len(a.scores):
        ap.error("--split test needs --dev-scores for every method: the thresholds come from the development split")

    thresholds = {}
    if a.labels:
        clips, labels = labelled_clips(a.labels)
        methods, title = {"random": random_score(clips), "middle": middle(clips)}, Path(a.labels).stem
    else:
        root = yaml.safe_load(Path(a.paths).read_text())["annotations"]
        train = [c for c in load_split(root, "train") if is_consistent(c)]
        fit, dev = split_dev(train)
        clips = [c for c in (load_split(root, "val") if a.split == "test" else dev) if SUBSETS[a.subset](c)]
        clips = sample_clips(clips, a.clips)
        labels = [c.labels for c in clips]
        methods, title = position_baselines(clips, train if a.split == "test" else fit), f"DoTA {a.split}, {a.subset}"
        # from all development clips, also for a subset of them
        thresholds = {k: [alarm_threshold(s, dev)] for k, s in position_baselines(dev, fit).items()}
    methods = {k: [s] for k, s in methods.items()}
    for argument, on_dev in zip(a.scores, a.dev_scores if a.split == "test" else a.scores):
        name, files = parse(argument)
        if name is None:
            # the folder is part of the name if two files have the same one
            path = Path(files[0])
            name = path.stem if path.stem not in methods else f"{path.parent.name}/{path.stem}"
        if a.labels:
            methods[name] = [fill_missing(load_scores(f, clips)) for f in files]
            continue
        dev_scores = [fill_missing(load_scores(f, dev)) for f in parse(on_dev)[1]]
        thresholds[name] = [alarm_threshold(s, dev) for s in dev_scores]
        methods[name] = [fill_missing(load_scores(f, clips), normal_level(s, dev)) for f, s in zip(files, dev_scores, strict=True)]
    reports = [Report(s, labels, clips, thresholds.get(name)) for name, s in methods.items()]
    groups = [c.name if a.resample == "clip" else c.source for c in clips]
    samples = bootstrap(reports, groups, a.bootstrap)

    rows = []
    for name, report, boot in zip(methods, reports, samples):
        row = {"method": name}
        for metric, value in report().items():
            low, high = interval(boot[metric])
            row |= {metric: round(value, 2), f"{metric}_low": round(low, 2), f"{metric}_high": round(high, 2)}
        rows.append(row)
    metrics = [k for k in rows[0] if k != "method" and not k.endswith(("_low", "_high"))]
    chance = 100 * np.concatenate(labels).mean()
    text = (f"{title}: {len(clips)} clips, bootstrap over {a.resample}s (n = {a.bootstrap})\n\n"
            + table(rows, [m for m in metrics if m not in REPORTED])
            + "\nReported next to the AUC, never used for a choice. `ap`: average precision; chance is the share of anomalous "
            f"frames, {chance:.1f}.")
    if thresholds:
        text += (" The other columns use one threshold per method, exceeded by 10% of the frames before the anomaly on "
                 "the development split and kept fixed in the bootstrap. `recall`: anomalous frames with an alarm; "
                 "`precision`: alarms on anomalous frames; `false_alarms`: frames before the anomaly with an alarm; "
                 "`delay`: median number of frames from the start of the anomaly to the first alarm inside it, over the "
                 "clips with such an alarm; `detected`: share of these clips, to be read next to `random`.")
    text += "\n\n" + table(rows, [m for m in metrics if m in REPORTED])
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out + ".md").write_text(text)
        with open(a.out + ".csv", "w", newline="") as f:
            w = csv.DictWriter(f, rows[0])
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
