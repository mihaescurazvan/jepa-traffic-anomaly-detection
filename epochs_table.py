"""Usage: python epochs_table.py --runs convae [--out results/dota/convae_epochs]

Development results of the trained models at every evaluated step, next to the position baselines."""
import argparse
import csv
import json
import zipfile
from pathlib import Path

import yaml

from tad.data.dota import is_consistent, load_split, split_dev
from tad.eval.metrics import Evaluator, fill_missing
from tad.eval.position import position_baselines
from tad.reconstruction import VARIANTS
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


def line(cells, m):
    return "| " + " | ".join([*cells, *(f"{m[k]:.1f}" for k in METRICS)]) + " |"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--variant", choices=VARIANTS, default="mean_s1", help="score shown in the .md table")
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--out", default="results/dota/convae_epochs")
    a = ap.parse_args()
    paths = yaml.safe_load(Path(a.paths).read_text())
    fit, dev = split_dev([c for c in load_split(paths["annotations"], "train") if is_consistent(c)])
    use = with_objects(paths["annotations"], dev)

    rows, header = [], ["run", "step", "epoch", "error on normal frames", *METRICS]
    text = (f"DoTA dev: {len(dev)} clips, {sum(use)} of them with objects and a known category (`minmax_objects`). "
            f"Score: {a.variant}. `official`: separate windows, as in the DoTA code.\n\n"
            f"| {' | '.join(header)} |\n|---|{'---:|' * (len(header) - 1)}\n")
    for name, s in position_baselines(dev, fit).items():
        text += line([name, "", "", ""], metrics(s, dev, use)) + "\n"
    chosen = ""
    for run in a.runs:
        points = json.loads((Path("runs") / run / "log.json").read_text())["points"]
        table = []
        for p in points:
            for v in [*VARIANTS, "official"]:
                s = fill_missing(load_scores(Path(paths["scores"]) / run / f"step{p['step']:06d}_{v}.npz", dev))
                table.append({"run": run, "step": p["step"], "epoch": p["epoch"], "variant": v,
                              "error_normal": p["error_normal"], **metrics(s, dev, use)})
                if v in (a.variant, "official"):
                    name = run if v == a.variant else f"{run}, official"
                    text += line([name, str(p["step"]), f"{p['epoch']:.2f}", f"{p['error_normal']:.5f}"],
                                 table[-1]) + "\n"
        rows += table
        best = max((r for r in table if r["variant"] != "official"), key=lambda r: r["auc_onset"])
        low = min((r for r in table if r["variant"] == best["variant"]), key=lambda r: r["error_normal"])
        chosen += (f"- {run}: highest `auc_onset` {best['auc_onset']:.1f} at step {best['step']} ({best['variant']}); "
                   f"the lowest error on normal frames is at step {low['step']}, where the same score has "
                   f"{low['auc_onset']:.1f}.\n")
    text += "\n" + chosen
    print(text)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".md").write_text(text)
    with open(a.out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
