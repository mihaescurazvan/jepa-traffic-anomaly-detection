"""Usage: python evaluate.py --scores scores/convae.npz scores/vjepa2.npz [--split dev] [--subset ego]

Compares methods with the position baselines, with 95% intervals. The test split is the official val split.
With --labels, another dataset: a json file with {clip: {"num_frames": n, "anomalies": [[start, end), ...]}}."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from tad.data.dota import Clip, is_consistent, load_split, sample_clips, split_dev
from tad.eval.metrics import Evaluator, bootstrap, fill_missing, interval
from tad.eval.position import middle, position_baselines, random_score
from tad.scores import load_scores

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", nargs="*", default=[])
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--subset", choices=list(SUBSETS), default="all")
    ap.add_argument("--labels", default=None, help="labels file of a dataset other than DoTA")
    ap.add_argument("--clips", type=int, default=None, help="only a fixed random sample of the clips")
    ap.add_argument("--resample", choices=["clip", "source"], default="clip", help="unit of the bootstrap")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--out", default=None, help="prefix of the .md and .csv tables")
    a = ap.parse_args()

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
    for path in a.scores:
        # the folder is part of the name if two files have the same one
        name = Path(path).stem if Path(path).stem not in methods else f"{Path(path).parent.name}/{Path(path).stem}"
        methods[name] = fill_missing(load_scores(path, clips))
    evaluators = [Evaluator(s, labels) for s in methods.values()]
    groups = [c.name if a.resample == "clip" else c.source for c in clips]
    samples = bootstrap(evaluators, groups, a.bootstrap)

    rows = []
    for name, ev, boot in zip(methods, evaluators, samples):
        row = {"method": name}
        for metric, value in ev().items():
            low, high = interval(boot[metric])
            row |= {metric: round(value, 2), f"{metric}_low": round(low, 2), f"{metric}_high": round(high, 2)}
        rows.append(row)
    metrics = [k for k in rows[0] if k != "method" and not k.endswith(("_low", "_high"))]
    table = ["| method | " + " | ".join(metrics) + " |", "|---|" + "---:|" * len(metrics)]
    for r in rows:
        cells = [f"{r[m]:.1f} [{r[m + '_low']:.1f}, {r[m + '_high']:.1f}]" for m in metrics]
        table.append(f"| {r['method']} | " + " | ".join(cells) + " |")
    text = f"{title}: {len(clips)} clips, bootstrap over {a.resample}s (n = {a.bootstrap})\n\n"
    text += "\n".join(table) + "\n"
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
