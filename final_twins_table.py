"""Usage: python final_twins_table.py [--split dev]

Tables of the twins with fixed weights: the comparisons and the rules fixed in configs/final_twins.yaml before the test run,
next to the saved scores of the earlier methods. The test split needs all score files of final_twins.py; alarm thresholds
come from the development split."""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

from epochs_table import with_objects
from evaluate import SUBSETS
from final_scores import info, read
from final_table import FIRST, MAIN, analyse, differences, load_all, minmax, prepare, verdict
from final_table import TITLES as EARLIER
from final_twins import twin_methods
from frozen_table import AUC, FEW, OTHER, cell, metric_table
from tad.data.dota import Clip, is_consistent, load_split, split_dev
from tad.eval.metrics import Alarms, Evaluator, alarm_threshold
from tad.scores import GIT_HASH, load_scores

FPS = 10
# table of the protocol: verdict of latent minus pixel over V-JEPA 2, then over VideoMAE
WORDING = {
    ("better", "better"): "the latent target helps with both encoders",
    ("better", "cannot say"): "the latent target helps over V-JEPA 2; whether it also does with another encoder is not known",
    ("better", "worse"): "the gain comes from the match between the encoder and the target, not from the latent space",
    ("worse", "worse"): "the pixels are better, with both encoders",
    ("worse", "cannot say"): "the pixels are better over V-JEPA 2; whether they also are with another encoder is not known",
    ("worse", "better"): "the pixels are better over V-JEPA 2, the latent target over VideoMAE: the result depends on the encoder"}
UNKNOWN = "nothing can be said, which does not mean that the two are equal; the pair over VideoMAE is only reported next to it"


def title(method):
    """vjepa2_latent_average -> vjepa2 latent average; vjepa2_latent_max_s1 -> vjepa2 latent, max_s1"""
    encoder, target, *rest = method.split("_")
    return f"{encoder} {target}" + ("" if not rest else f", {'_'.join(rest)}" if rest[-1].startswith("s") else f" {rest[0]}")


def load_twins(split, clips, dev, scores):
    """{title: seeds}, the same on dev."""
    methods, on_dev = {}, {}
    names = twin_methods()
    for part in {split, "dev"}:
        files = [f"{scores}/final_{part}_twins/{n}.npz" for n in names]
        missing = [f for f in files if not Path(f).exists()]
        if missing:
            raise SystemExit(f"{len(missing)} of {len(files)} score files of the {part} split are missing, e.g. {missing[0]}: no table")
        wrong = [f for f in files if info(f).get("split") != part]
        if wrong:
            raise SystemExit(f"{wrong[0]} is not from the {part} split")
    for n, m in names.items():
        t = title(m["method"])
        methods.setdefault(t, []).append(load_scores(f"{scores}/final_{split}_twins/{n}.npz", clips))
        on_dev.setdefault(t, []).append(load_scores(f"{scores}/final_dev_twins/{n}.npz", dev))
    return methods, on_dev


def comparisons():
    """{name of the group: pairs of titles}."""
    c = read("final_twins")["comparisons"]
    assert c["metric"] == MAIN
    main, control = (tuple(title(m) for m in c[k]) for k in ("main", "encoder_control"))
    twins = [*main, *control]
    out = {"main": [main], "encoder": [control], "prediction": [(t, f"{t} {c['prediction_helps']}") for t in twins]}
    out["references"] = [tuple(f"{t} {k}" for t in pair) for pair in (main, control) for k in ("copy", "average")]
    own = {f"{e}_{t}": read("final_twins")["twins"][f"{e}_{t}"]["score"] for e in ("vjepa2", "videomae") for t in ("latent", "pixel")}
    same = []
    for a, b in (c["main"], c["encoder_control"]):
        for score in dict.fromkeys((own[a], own[b])):
            same.append(tuple(title(m if own[m] == score else f"{m}_{score}") for m in (a, b)))
    out["same score"] = [p for p in same if p not in (main, control)]
    out["earlier"] = [(t, EARLIER.get(b, b)) for t in twins for b in c["against"]]
    out["controls"] = [(t, f"{t} {k}") for t in twins for k in ("copy", "constant", "untrained")]
    return out


def held(s, n):
    """Lowest score of the last n frames: above a threshold only if all of them are."""
    out = np.full(len(s), -np.inf)
    if len(s) >= n:
        out[n - 1:] = np.lib.stride_tricks.sliding_window_view(s, n).min(1)
    return out


def alarm_row(seeds, dev_seeds, clips, dev, first, rate, frames=1):
    """Metrics of the alarms on the frames from `first` on, mean over the seeds. One threshold per seed: the score exceeded by
    `rate` % of the normal development frames. frames: an alarm needs so many frames in a row above it.

    per_minute: runs of alarm frames that start before the anomaly, per minute of these frames."""
    def cut(group):
        return [Clip(c.name, c.num_frames - first, max(c.start - first, 0), max(c.end - first, 0), c.category, c.ego, c.source) for c in group]
    clips, dev, rows = cut(clips), cut(dev), []
    for s, d in zip(seeds, dev_seeds, strict=True):
        threshold = alarm_threshold([x[first:] for x in d], dev, rate)
        now = [held(x[first:], frames) for x in s]
        starts = sum(int((np.diff(np.r_[False, x[:c.start] > threshold].astype(int)) == 1).sum()) for x, c in zip(now, clips))
        rows.append(Alarms(now, clips, threshold)() | {"per_minute": starts * 60 * FPS / sum(c.start for c in clips)})
    return {k: np.mean([r[k] for r in rows]) for k in rows[0]}


def alarm_tables(methods, on_dev, clips, dev, earlier):
    """Text of the secondary metrics; `earlier`: titles of the methods tested before, whose rows come from the saved scores."""
    a, names = read("final_twins")["alarms"], ("recall", "precision", "false_alarms", "per_minute", "detected", "delay")
    c = a["consecutive"]
    rules = [(f"threshold of {r}%", r, 1) for r in (a["main"], *a["more"])] + [(f"{c['frames']} frames in a row above the threshold of {c['rate']}%", c["rate"], c["frames"])]
    scores, dev_scores, used = prepare(methods, on_dev, clips, dev, FIRST)
    text = []
    for name, rate, frames in rules:
        text += ["", f"### Alarms with the {name}" if frames == 1 else f"### Alarms after {name}", "",
                 "| method | recall | precision | false alarms, % of normal frames | alarms per minute of normal driving | clips with an alarm in the "
                 "anomaly, % | delay, frames |", "|---|" + "---:|" * len(names)]
        for k in scores:
            r = alarm_row(scores[k], dev_scores[k], used, dev, FIRST, rate, frames)
            text.append(f"| {k}{' *' if k in earlier else ''} | " + " | ".join(f"{r[m]:.1f}" if np.isfinite(r[m]) else "-" for m in names) + " |")
    return text


def conclusions(whole, split, pairs, published, minmax_of):
    """The verdicts by the rules fixed before the run; on the development split they are only indicative."""
    def d(pair):
        return [s["diff"][f"{pair[0]} - {pair[1]}"][MAIN] for s in whole]
    main, control = d(pairs["main"][0]), d(pairs["encoder"][0])
    first, second = verdict(main[0]), verdict(control[0])
    text = ["" if split == "test" else "Development split: only indicative, the settings were chosen on these clips.", "",
            f"- **Latent against pixel target, over V-JEPA 2, all frames: {first}** ({cell(main[0], sign='+')}): {WORDING.get((first, second), UNKNOWN)}."]
    if verdict(main[1]) != first:
        text.append(f"- The common frames do not agree: {verdict(main[1])} ({cell(main[1], sign='+')}).")
    for pair in pairs["same score"]:
        v = d(pair)[0]
        if v[0] * main[0][0] < 0:
            text.append(f"- With the same score the sign is another one: {pair[0]} - {pair[1]}, {cell(v, sign='+')}.")
    for pair in pairs["prediction"]:
        v = d(pair)
        text.append(f"- {pair[0]}: the prediction {'helps' if all(x[1] > 0 for x in v) else 'is not shown to help'} beyond the average of the context "
                    f"(all frames {cell(v[0], sign='+')}, common frames {cell(v[1], sign='+')}).")
    for t in (*pairs["main"][0], *pairs["encoder"][0]):
        above = d((t, "anomaly_frequency"))[0][1] > 0
        text.append(f"- {t}: AUC after min-max per clip {minmax_of[t][0]:.1f}, {'above' if minmax_of[t][0] > published['auc_minmax'] else 'not above'} "
                    f"{published['auc_minmax']} of {published['method']}; auc_onset {'above' if above else 'not shown to be above'} the anomaly frequency at frame t.")
    return text


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--paths", default="configs/paths.yaml")
    p.add_argument("--out", default=None, help="default: results/dota/final_twins_<split>")
    a = p.parse_args()
    paths = yaml.safe_load(Path(a.paths).read_text())
    fit, dev = split_dev([c for c in load_split(paths["annotations"], "train") if is_consistent(c)])
    clips = load_split(paths["annotations"], "val") if a.split == "test" else dev
    methods, on_dev = load_twins(a.split, clips, dev, paths["scores"])
    old, old_dev, roles = load_all(a.split, clips, dev, fit, paths["scores"])
    pairs = comparisons()
    used = [b for _, b in pairs["earlier"]]
    # the average over V-JEPA 2 was already tested: the same method, so it must give the same value
    twice = ("vjepa2 latent average", EARLIER["vjepa2_average"])
    for k in dict.fromkeys((*used, twice[1])):
        methods[k], on_dev[k] = old[k], old_dev[k]
    every = [x for group in pairs.values() for x in group] + [twice]

    jobs = [(methods, on_dev, clips, dev, s, f, every, a.bootstrap, "name") for s in SUBSETS for f in (0, FIRST)]
    jobs += [(methods, on_dev, clips, dev, "all", f, every, a.bootstrap, "source") for f in (0, FIRST)]
    with Pool(a.workers) as pool:
        done = pool.map(analyse, jobs, chunksize=1)
    results, by_source = {s: done[2 * i:2 * i + 2] for i, s in enumerate(SUBSETS)}, done[-2:]
    whole, use = results["all"], with_objects(paths["annotations"], clips)
    filled = prepare(methods, on_dev, clips, dev, 0)[0]
    literature = {k: minmax(s, clips, use) for k, s in filled.items()}
    twins = [*pairs["main"][0], *pairs["encoder"][0]]
    shown = [k for k in methods if k != twice[1]]

    def seed_values(t):
        return [Evaluator(s, [c.labels for c in clips])()[MAIN] for s in filled[t]]
    published = read("final_twins")["published"]
    text = [f"# Latent and pixel twins, DoTA {a.split}", "",
            f"{len(clips)} clips, 95% intervals from a bootstrap over clips (n = {a.bootstrap}). Seeds: mean of the metrics. Metric of the "
            f"comparisons: {MAIN}, paired. All frames: those without a score take the first valid score of the clip. Common frames: from frame "
            f"{FIRST} on. The settings, weights, comparisons and rules are those of configs/final_twins.yaml. Commit {GIT_HASH}.", "",
            "## Conclusions, by the rules fixed before the test run", *conclusions(whole, a.split, pairs, published, literature)]
    for name, group, judged in (
            ("Latent minus pixel", pairs["main"] + pairs["encoder"], True), ("Prediction: twin minus the average of the context", pairs["prediction"], True),
            ("Latent minus pixel without a prediction", pairs["references"], False), ("Latent minus pixel at the same score", pairs["same score"], False),
            ("Against the earlier methods", pairs["earlier"], False), ("Against the other controls", pairs["controls"], False)):
        text += ["", f"## {name}", "", *differences(group, whole, judged=judged)]
    text += ["", "## Seeds, all frames", "", "| twin | seed 0 | seed 1 | seed 2 |", "|---|---:|---:|---:|"]
    seeds = {t: seed_values(t) for t in twins}
    text += [f"| {t} | " + " | ".join(f"{v:.1f}" for v in seeds[t]) + " |" for t in twins]
    text += [f"| {x} - {y} | " + " | ".join(f"{u - v:+.1f}" for u, v in zip(seeds[x], seeds[y])) + " |" for x, y in pairs["main"] + pairs["encoder"]]
    text += ["", "## Bootstrap over the source videos, without a role in the verdict", "",
             *differences(pairs["main"] + pairs["encoder"] + pairs["prediction"], by_source)]
    for name, metrics in (("AUC", AUC), ("Other metrics, threshold of 10%", OTHER)):
        for part, r in zip(("all frames", f"common frames, from frame {FIRST} on"), whole):
            text += ["", f"## {name}: {part}", "", f"{r['clips']} clips, {r['frames']} frames, {r['anomalous']:.1f}% anomalous.", "",
                     metric_table({k: r["rows"][k] for k in shown}, metrics)]
    text += ["", "## Alarms on the common frames, without a role in the choices or in the verdict", "",
             "The thresholds are exceeded by the given share of the development frames before the anomaly. A run of alarm frames is one alarm; the alarms per "
             "minute count those that start before the anomaly. * tested before the twins: computed from the saved scores and added after that test run. "
             "Without intervals."]
    main_old = {k: v for k, v in old.items() if roles.get(k) in ("main", "control") or k == "anomaly_frequency"}
    text += alarm_tables({k: methods[k] for k in twins} | main_old, {k: on_dev[k] for k in twins} | {k: old_dev[k] for k in main_old}, clips, dev, main_old)
    parts = [r for s in ("ego", "non_ego") for r in results[s]]
    text += ["", "## Ego and non-ego, only for information", "", f"{parts[0]['clips']} ego and {parts[2]['clips']} non-ego clips.", "",
             "| method | ego, all frames | ego, common frames | non_ego, all frames | non_ego, common frames |", "|---|" + "---:|" * 4,
             *(f"| {k} | " + " | ".join(cell(r["rows"][k][MAIN]) for r in parts) + " |" for k in (*twins, *dict.fromkeys(used))),
             *(f"| {x} - {y} | " + " | ".join(cell(r["diff"][f"{x} - {y}"][MAIN], sign="+") for r in parts) + " |"
               for x, y in pairs["main"] + pairs["encoder"] + pairs["prediction"])]
    count = {}
    for c in clips:
        count[c.category] = count.get(c.category, 0) + 1
    large = sorted((k for k, n in count.items() if n >= FEW), key=lambda k: -count[k])
    groups = {f"{k} ({count[k]})": [i for i, c in enumerate(clips) if c.category == k] for k in large}
    rest = [i for i, c in enumerate(clips) if c.category not in large]
    groups |= {f"other ({len(rest)})": rest} if rest else {}
    text += ["", "## Categories, only for information", "", f"{MAIN} on all frames, without an interval. Categories with fewer than {FEW} clips are together.", "",
             "| method | " + " | ".join(groups) + " |", "|---|" + "---:|" * len(groups)]
    text += [f"| {k} | " + " | ".join(f"{np.mean([Evaluator([s[i] for i in v], [clips[i].labels for i in v])()[MAIN] for s in filled[k]]):.1f}"
                                      for v in groups.values()) + " |" for k in (*twins, *dict.fromkeys(used))]
    text += ["", "## AUC after min-max per clip, for the literature", "", f"All frames; {sum(use)} clips have objects and a known category.", "",
             "| method | all clips | clips with objects |", "|---|---:|---:|", *(f"| {k} | {x:.1f} | {y:.1f} |" for k, (x, y) in literature.items() if k in shown)]
    gap = [s["rows"][twice[0]][MAIN][0] - s["rows"][twice[1]][MAIN][0] for s in whole]
    text += ["", "## Check", "", f"The average of the context over V-JEPA 2 is also one of the earlier methods. Difference between the two computations, {MAIN}: "
             f"{gap[0]:+.3f} on all frames, {gap[1]:+.3f} on the common frames."]
    out = a.out or f"results/dota/final_twins_{a.split}"
    Path(out + ".md").write_text("\n".join(text) + "\n")
    Path(out + ".json").write_text(json.dumps({"git": GIT_HASH, "split": a.split, "results": results, "by_source": by_source, "seeds": seeds,
                                               "literature": literature}, indent=1, default=float))
    print("\n".join(text))


if __name__ == "__main__":
    main()
