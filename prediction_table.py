"""Usage: python prediction_table.py --runs anopred_pilot [--out results/dota/anopred_pilot]

Development results of the future frame prediction at every evaluated step, next to the position baselines, the copy of
the last frame and the final ConvAE, and the comparison of the errors on training and development clips."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from epochs_table import METRICS, choose_variant, line, metrics, onset_samples, with_objects
from tad.data.dota import is_consistent, load_split, split_dev
from tad.eval.metrics import fill_missing, interval
from tad.eval.position import position_baselines
from tad.reconstruction import MAIN, VARIANTS
from tad.scores import load_scores


def ratio_samples(model, copy, n, rng):
    """Bootstrap over clips of the error of the model divided by the error of the copied frame."""
    model, copy = np.asarray(model), np.asarray(copy)
    rows = rng.integers(0, len(model), (n, len(model)))
    return model[rows].sum(1) / copy[rows].sum(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--bootstrap", type=int, default=500)
    ap.add_argument("--convae", default="configs/final_convae.yaml")
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    paths, convae = yaml.safe_load(Path(a.paths).read_text()), yaml.safe_load(Path(a.convae).read_text())
    root = Path(paths["scores"])
    fit, dev = split_dev([c for c in load_split(paths["annotations"], "train") if is_consistent(c)])
    use, position = with_objects(paths["annotations"], dev), position_baselines(dev, fit)

    def scores(run, label, v):
        return fill_missing(load_scores(root / run / f"{label}_{v}.npz", dev))
    reference = scores(Path(convae["config"]).stem, f"step{convae['step']:06d}", convae["score"])
    final = {}  # scores of every run at its chosen step and at the last one, with the main score
    rows, notes, header = [], "", ["score", "step", "epoch", "error on normal frames", *METRICS]
    text = (f"DoTA dev: {len(dev)} clips, {sum(use)} of them with objects and a known category (`minmax_objects`). Causal "
            f"scores: error of frame t, predicted from the frames before it ({MAIN}: mean of the frame, no smoothing; "
            "`psnr`: the same error as -PSNR, which only changes the AUC after min-max per clip). `copy`: the last frame "
            f"seen is the prediction, same input.\n\n| {' | '.join(header)} |\n|---|{'---:|' * (len(header) - 1)}\n")
    for name, s in position.items():
        text += line([name, "", "", ""], metrics(s, dev, use)) + "\n"
    text += line([f"{Path(convae['config']).stem}, final, seed 0", str(convae["step"]), "", ""],
                 metrics(reference, dev, use)) + "\n"
    for run in a.runs:
        log = json.loads((Path("runs") / run / "log.json").read_text())
        points, main_score = log["points"], {}
        for p in [log["copy"], *points]:
            label = "copy" if p["step"] is None else f"step{p['step']:06d}"
            for v in (*VARIANTS, "psnr"):
                m = metrics(scores(run, label, v), dev, use)
                rows.append({"run": run, "step": p["step"], "epoch": p.get("epoch"), "score": v,
                             "error_normal": p["error_normal"], **m})
                if v == MAIN and p["step"]:
                    main_score[p["step"]] = m["auc_onset"]
                if v in (MAIN, "psnr"):
                    text += line([f"{run}{', copy' * (p['step'] is None)}{', psnr' * (v == 'psnr')}",
                                  str(p["step"] or ""), f"{p['epoch']:.2f}" if "epoch" in p else "",
                                  f"{p['error_normal']:.5f}"], m) + "\n"
        step = max(main_score, key=main_score.get)
        methods = {"frequency": position["anomaly_frequency"], "copy": scores(run, "copy", MAIN), "convae": reference,
                   **{v: scores(run, f"step{step:06d}", v) for v in VARIANTS}}
        samples = onset_samples(methods, dev, a.bootstrap)
        value = {k: metrics(s, dev, use)["auc_onset"] for k, s in methods.items()}
        variant, best = choose_variant({v: value[v] for v in VARIANTS}, samples)
        differences = []
        for other in ("frequency", "copy", "convae"):
            low, high = interval(samples[variant] - samples[other])
            differences.append(f"{other} {value[variant] - value[other]:+.1f} [{low:.1f}, {high:.1f}]")
        notes += (f"- {run}: step {step} by `auc_onset` of {MAIN} ({value[MAIN]:.1f}); at this step {variant} is chosen "
                  f"({value[variant]:.1f}; the highest is {best}, {value[best]:.1f}). Differences: "
                  f"{'; '.join(differences)}. Last step, {points[-1]['step']}: {MAIN} "
                  f"{main_score[points[-1]['step']]:.1f}.\n")
        half, last = points[len(points) // 2 - 1]["step"], points[-1]["step"]
        final[run] = scores(run, f"step{step:06d}", MAIN)
        final[f"{run}, half"], final[f"{run}, last"] = (scores(run, f"step{s:06d}", MAIN) for s in (half, last))
        notes += "\n| step | error / copy, training clips | error / copy, development clips | development - training |\n"
        notes += "|---:|---:|---:|---:|\n"
        for p in points:
            rng = np.random.default_rng(0)
            r = {s: (np.sum(p[s]) / np.sum(log["copy"][s]), ratio_samples(p[s], log["copy"][s], 2000, rng))
                 for s in ("fit", "dev")}
            cells = [f"{x:.3f} [{interval(b)[0]:.3f}, {interval(b)[1]:.3f}]" for x, b in r.values()]
            low, high = interval(r["dev"][1] - r["fit"][1])
            notes += f"| {p['step']} | {' | '.join(cells)} | {r['dev'][0] - r['fit'][0]:+.3f} [{low:.3f}, {high:.3f}] |\n"
        notes += (f"\nMean error per clip on normal frames, {len(log['copy']['fit'])} training clips and "
                  f"{len(log['copy']['dev'])} development clips, divided by the error of the copied frame.\n\n")
    samples = onset_samples(final, dev, a.bootstrap)
    value = {k: metrics(s, dev, use)["auc_onset"] for k, s in final.items()}

    def difference(x, y):
        low, high = interval(samples[x] - samples[y])
        return f"{value[x] - value[y]:+.2f} [{low:.2f}, {high:.2f}]"
    notes += f"Differences in `auc_onset` of {MAIN}, paired. Budget: last step minus the middle of the training.\n\n"
    notes += "".join(f"- {run}: {difference(f'{run}, last', f'{run}, half')}\n" for run in a.runs)
    if len(a.runs) > 1:
        notes += "\nBetween configurations, each at its chosen step:\n\n" + "".join(
            f"- {x} - {y}: {difference(x, y)}\n" for i, x in enumerate(a.runs) for y in a.runs[i + 1:])
    text += f"\nIntervals: 95%, bootstrap over clips, paired between methods (n = {a.bootstrap}).\n\n" + notes.strip() + "\n"
    print(text)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".md").write_text(text)
    with open(a.out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
