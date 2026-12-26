"""Usage: python shake_table.py --scene ped1 [--speed-only] [--out results/any_video/shake_ped1]

Paired differences between the moving camera and the still window, averaged over the random paths, with 95% intervals."""
import argparse
import csv
from pathlib import Path

import numpy as np

from evaluate import labelled_clips
from prepare_shake import REPEATS, WHOLE, conditions, path_of
from tad.data import shake
from tad.data.frames import clip_folder, load_frames
from tad.eval.metrics import Evaluator, bootstrap, fill_missing, interval
from tad.scores import load_scores

METRICS = ["auc_onset", "auc_position", "auc"]
# {name: score file for a scene and a condition}; the five fixed methods, then two diagnostics
METHODS = {
    "HOF + GMM per region": "normality_{0}_zones/hof_none_gmm_K5_mean_s1",
    "Flow prediction": "classic_{0}/flow_prediction_mean",
    "Bayesian surprise": "literature_{0}/channels_raw_surprise_z0.7_mean_s5",
    "HOG + residual HOF + MBH, kNN": "normality_{0}/all_none_knn_k1_mean_s1",
    "Color histogram, chi-square (gray video: brightness only)": "classic_{0}/color_chi2_grid_mean",
}
DIAGNOSTICS = {"Optical flow": "classic_{0}/flow_mean", "Residual flow": "classic_{0}/residual_mean"}


def window_speed(clips, scene, level, repeat, groups, root):
    """Step of the window before every frame; it knows nothing about the image."""
    out = []
    for c in clips:
        shape = load_frames(clip_folder(Path(root) / scene / "test", c.name), None)[0].shape[:2]
        path = path_of(f"{scene}/test/{c.name}", level, repeat, c.num_frames, shape, groups)
        out.append(np.r_[np.nan, np.linalg.norm(np.diff(path, axis=0), axis=1)])
    return fill_missing(out)


def summary(value, samples):
    # on Ped2 a rare resample has no frame before an anomaly, so the onset AUC is undefined there
    low, high = interval(samples[~np.isnan(samples)])
    return value, low, high


def cell(x, sign=False):
    return f"{x[0]:{'+' * sign}.1f} [{x[1]:.1f}, {x[2]:.1f}]"


def secondary(names, points, boots, metric="auc_onset"):
    """High speed: does the difference of a path follow its window speed score? Difference on the line where that is 50."""
    def at_50(speed, difference):
        s, d = speed - speed.mean(0), difference - difference.mean(0)
        slope = (s * d).sum(0) / (s ** 2).sum(0)
        return difference.mean(0) - slope * (speed.mean(0) - 50), slope

    paths = [r for m, level, r in names if (m, level) == ("Window speed", "high")]

    def get(source, method):
        return np.array([source[method, "high", r][metric] for r in paths])

    text = (f"\nSecondary check, high speed, {metric}: the difference of each of the {len(paths)} paths against the window "
            "speed score of the same path. The difference at 50 comes from a straight line.\n\n"
            "| method | correlation | slope | mean difference | difference where the window speed gives 50 |\n"
            "|---|---:|---:|---:|---:|\n")
    speed, speed_boot = get(points, "Window speed"), get(boots, "Window speed")
    for m in METHODS | DIAGNOSTICS:
        d = get(points, m) - points[m, "control", 0][metric]
        d_boot = get(boots, m) - boots[m, "control", 0][metric]
        (value, slope), (sample, _) = at_50(speed, d), at_50(speed_boot, d_boot)
        text += (f"| {m} | {np.corrcoef(speed, d)[0, 1]:+.2f} | {slope:+.2f} | "
                 f"{cell(summary(d.mean(), d_boot.mean(0)), True)} | {cell(summary(value, sample), True)} |\n")
    return text


def whole_pixels(clips, labels, scores, n, metric="auc_onset"):
    """Loss at high speed on the same paths, with interpolated frames and with frames copied at whole pixels."""
    keys = [(m, kind, suffix) for m in METHODS | DIAGNOSTICS for kind in ("", "whole_") for suffix, _, _ in WHOLE]
    evaluators = [Evaluator(fill_missing(load_scores(
        Path(scores) / f"{(METHODS | DIAGNOSTICS)[m].format(f'ped1_{kind}{suffix}')}.npz", clips)), labels)
        for m, kind, suffix in keys]
    boots = {k: b[metric] for k, b in zip(keys, bootstrap(evaluators, [c.name for c in clips], n))}
    points = {k: ev()[metric] for k, ev in zip(keys, evaluators)}
    moving = [s for s, level, _ in WHOLE if level]

    def loss(source, m, kind):
        return np.mean([source[m, kind, s] for s in moving], axis=0) - source[m, kind, "control"]

    text = (f"ped1, high speed, first {len(moving)} paths, {metric}: the window at whole pixels, without interpolation, against "
            f"the interpolated frames of the main result. 95% bootstrap intervals over {len(clips)} clips (n = {n}).\n\n"
            "| method | still window, whole pixels | change, interpolated | change, whole pixels | "
            "whole pixels - interpolated | share of the change that remains (%) |\n|---|---:|---:|---:|---:|---:|\n")
    for m in METHODS | DIAGNOSTICS:
        (d0, b0), (d1, b1) = ((loss(points, m, k), loss(boots, m, k)) for k in ("", "whole_"))
        still = summary(points[m, "whole_", "control"], boots[m, "whole_", "control"])
        # the share has no meaning if the interpolated change may be zero
        share = cell(summary(100 * d1 / d0, 100 * b1 / b0)) if interval(b0)[1] < 0 else "-"
        text += (f"| {m} | {cell(still)} | {cell(summary(d0, b0), True)} | {cell(summary(d1, b1), True)} | "
                 f"{cell(summary(d1 - d0, b1 - b0), True)} | {share} |\n")
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", choices=["ped1", "ped2"], required=True)
    ap.add_argument("--speed-only", action="store_true", help="only the check that the motion does not follow the labels")
    ap.add_argument("--whole-pixels", action="store_true", help="only the check without interpolation, high speed")
    ap.add_argument("--root", default="data/ucsd")
    ap.add_argument("--scores", default="scores/shake")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--out", default=None, help="prefix of the .md and .csv tables")
    a = ap.parse_args()
    repeats = REPEATS[a.scene]

    clips, labels = labelled_clips(Path(a.root) / f"{a.scene}.json")
    if a.whole_pixels:
        text = whole_pixels(clips, labels, a.scores, a.bootstrap)
        print(text)
        if a.out:
            Path(a.out + ".md").write_text(text)
        return
    with np.load("runs/camera_motion_fit.npz") as f:
        groups = shake.thirds({k: f[k] for k in f.files})
    names, evaluators = [], []
    for level in shake.LEVELS:
        for r in range(repeats):
            names.append(("Window speed", level, r))
            evaluators.append(Evaluator(window_speed(clips, a.scene, level, r, groups, a.root), labels))
    if not a.speed_only:
        for method, pattern in (METHODS | DIAGNOSTICS).items():
            for suffix, level, r in conditions(repeats):
                path = Path(a.scores) / f"{pattern.format(f'{a.scene}_{suffix}')}.npz"
                names.append((method, level or "control", r))
                evaluators.append(Evaluator(fill_missing(load_scores(path, clips)), labels))
    boots = bootstrap(evaluators, [c.name for c in clips], a.bootstrap)
    points = {n: ev() for n, ev in zip(names, evaluators)}
    boots = dict(zip(names, boots))

    def mean(method, level, metric):
        """(value, bootstrap samples), averaged over the random paths."""
        runs = [n for n in names if n[:2] == (method, level)]
        return np.mean([points[n][metric] for n in runs]), np.mean([boots[n][metric] for n in runs], axis=0)

    rows, text = [], f"{a.scene}: {len(clips)} test clips, 95% bootstrap intervals over clips (n = {a.bootstrap})\n"
    speeds = {level: summary(*mean("Window speed", level, "auc_onset")) for level in shake.LEVELS}
    text += "\nWindow speed as a score, onset AUC (it should be about 50): "
    text += ", ".join(f"{k} {cell(v)}" for k, v in speeds.items()) + "\n"
    if not a.speed_only:
        for metric in METRICS:
            text += (f"\n{metric}: still window, then the difference to it (mean of {repeats} random paths)\n\n"
                     "| method | still window | low | medium | high |\n|---|---:|---:|---:|---:|\n")
            for method in METHODS | DIAGNOSTICS:
                value, sample = mean(method, "control", metric)
                cells = [summary(value, sample)]
                for level in shake.LEVELS:
                    v, s = mean(method, level, metric)
                    cells.append(summary(v - value, s - sample))
                text += f"| {method} | {cell(cells[0])} | " + " | ".join(cell(c, True) for c in cells[1:]) + " |\n"
                rows += [{"method": method, "metric": metric, "condition": k, "value": round(c[0], 2),
                          "low": round(c[1], 2), "high": round(c[2], 2)}
                         for k, c in zip(("control", *(f"{x} - control" for x in shake.LEVELS)), cells)]
            parts = []
            for level in shake.LEVELS:
                (r1, s1), (r0, s0) = mean("Residual flow", level, metric), mean("Residual flow", "control", metric)
                (f1, t1), (f0, t0) = mean("Optical flow", level, metric), mean("Optical flow", "control", metric)
                c = summary((r1 - r0) - (f1 - f0), (s1 - s0) - (t1 - t0))
                parts.append(c)
                rows.append({"method": "Residual flow - optical flow", "metric": metric, "condition": f"{level} - control",
                             "value": round(c[0], 2), "low": round(c[1], 2), "high": round(c[2], 2)})
            text += "| Change of the residual flow minus change of the optical flow | | "
            text += " | ".join(cell(c, True) for c in parts) + " |\n"
        text += secondary(names, points, boots) if a.scene == "ped1" else ""
        per_path = [f"{m}, {lv}: " + ", ".join(f"{points[m, lv, r]['auc_onset']:.1f}" for r in range(repeats))
                    for m in METHODS | DIAGNOSTICS for lv in shake.LEVELS]
        text += "\nauc_onset of the separate random paths:\n\n" + "\n".join(f"- {p}" for p in per_path) + "\n"
    print(text)
    if a.out:
        Path(a.out + ".md").write_text(text)
        with open(a.out + ".csv", "w", newline="") as f:
            w = csv.DictWriter(f, rows[0])
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
