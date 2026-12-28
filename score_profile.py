"""Usage: python score_profile.py [--out results/dota/profile_dev]

Scores of the final methods around the start and the end of the anomaly, on the development split: mean profiles, the
parts of the standard AUC, and a null test with the labels of other clips. Only reads saved scores; chooses nothing.
The figures are drawn from the .json file by profile_figure.py."""
import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

from evaluate import SUBSETS
from tad.data.dota import is_consistent, load_split, split_dev
from tad.eval.metrics import Evaluator, WeightedAUC, fill_missing, interval, normal_level
from tad.eval.position import position_baselines
from tad.scores import GIT_HASH, load_scores

FIRST = 30                                       # from here on every method has its own score
SPAN = {"start": (-20, 30), "end": (-10, 40)}    # frames around the boundary, 10 per second, both included
REFERENCE = (-20, -10)                           # level before the rise, in the same clip
RUN, LEAST = 5, 5                                # frames above zero to count as a rise; normal frames of a clip
# frames after the end of the anomaly: windows of 16 frames touch it at both steps, only at step 2, at none
AFTER = {"last 1 s inside": (-10, -1), "0-1.5 s after": (0, 15), "1.6-3.0 s after": (16, 30), "3.1-4.0 s after": (31, 40)}
PARTS = {"before": None, "0-1.5 s after": (0, 15), "1.6-3.0 s after": (16, 30), "later than 3.0 s": (31, 10 ** 9)}
AUC = ("auc", "auc_minmax", "auc_clip", "auc_position", "auc_onset")
STEP1 = "V-JEPA 2 surprise, step 1"
MAIN, CLASSIC = "V-JEPA 2 surprise", "HOF + GMM"


def scale(scores, clips, first=FIRST):
    """(mean, standard deviation) of the frames before the anomaly, one scale for all clips."""
    normal = np.concatenate([s[first:c.start] for s, c in zip(scores, clips, strict=True)])
    return normal.mean(), normal.std()


def standardise(scores, clips, first=FIRST):
    mean, std = scale(scores, clips, first)
    return [(s - mean) / std for s in scores]


def aligned(scores, at, span):
    """(clips, moments): the scores around frame `at` of every clip; NaN outside the clip or without a score."""
    moments = np.arange(span[0], span[1] + 1)
    rows = np.full((len(scores), len(moments)), np.nan)
    for r, s, a in zip(rows, scores, at, strict=True):
        ok = (moments + a >= 0) & (moments + a < len(s))
        r[ok] = s[moments[ok] + a]
    return rows


def average(rows, weights):
    """Mean over the clips, without NaN, for every row of weights."""
    ok = ~np.isnan(rows)
    count = weights @ ok.astype(float)
    return np.divide(weights @ np.where(ok, rows, 0), count, out=np.full(count.shape, np.nan), where=count > 0)


def summary(rows, boot):
    """Mean, 95% interval and number of clips of every column."""
    samples = average(rows, boot)
    low, high = np.nanpercentile(samples, [2.5, 97.5], axis=0)
    return {"mean": average(rows, np.ones((1, len(rows))))[0], "low": low, "high": high, "clips": (~np.isnan(rows)).sum(0)}


def rise(rows, boot, span=SPAN["start"]):
    """When the score leaves its level before the anomaly, on clips with a score at every moment; in seconds."""
    moments = np.arange(span[0], span[1] + 1)
    change = rows - rows[:, (moments >= REFERENCE[0]) & (moments < REFERENCE[1])].mean(1, keepdims=True)
    later = moments >= REFERENCE[1]
    change, moments = change[:, later], moments[later] / 10
    s = summary(change, boot)
    above = np.convolve(s["low"] > 0, np.ones(RUN), "valid") == RUN
    samples = average(change, boot)

    def half(curves):
        return moments[(curves >= curves.max(1, keepdims=True) / 2).argmax(1)]
    k = int(s["mean"].argmax())
    zero = int(np.flatnonzero(moments == 0)[0])
    return {"clips": len(rows), "begins": moments[above.argmax()] if above.any() else np.nan,
            "peak": [moments[k], *interval(moments[samples.argmax(1)])], "height": [s[v][k] for v in ("mean", "low", "high")],
            "half": [half(s["mean"][None])[0], *interval(half(samples))],
            "at_start": [s[v][zero] for v in ("mean", "low", "high")]}


def after_end(scores, clips, first=FIRST):
    """(clips, parts of AFTER): mean score minus the mean of the clip before the anomaly."""
    out = np.full((len(clips), len(AFTER)), np.nan)
    for r, s, c in zip(out, scores, clips, strict=True):
        if c.start - first < LEAST:
            continue
        for j, (a, b) in enumerate(AFTER.values()):
            t = np.arange(max(c.end + a, c.start), min(c.end + b + 1, len(s)))
            if len(t):
                r[j] = s[t].mean() - s[first:c.start].mean()
    return out


class Parts:
    """The standard AUC as a sum over groups of normal frames: share of the pairs times the AUC against the group."""

    def __init__(self, scores, clips, first=0):
        s = np.concatenate([x[first:] for x in scores])
        t = np.concatenate([np.arange(first, c.num_frames) - c.end for c in clips])
        y = np.concatenate([c.labels[first:] for c in clips])
        before = np.concatenate([np.arange(first, c.num_frames) < c.start for c in clips])
        clip = np.repeat(np.arange(len(clips)), [c.num_frames - first for c in clips])
        self.groups = {}
        for name, part in PARTS.items():
            use = (y == 1) | (before if part is None else (t >= part[0]) & (t <= part[1]))
            self.groups[name] = (WeightedAUC(s[use], y[use]), clip[use])

    def __call__(self, weights):
        """{part: (AUC, pairs)}, also for all frames after the anomaly, for the whole and without the first 3 s after."""
        value = {k: auc(weights[clip]) for k, (auc, clip) in self.groups.items()}

        def join(names):
            pairs = sum(value[n][1] for n in names)
            return sum(value[n][0] * value[n][1] for n in names if value[n][1]) / pairs if pairs else np.nan, pairs
        names = list(PARTS)
        return value | {"after": join(names[1:]), "all": join(names), "without the first 3 s after": join([names[0], names[3]])}


def donors(sources, rng):
    """A random permutation in which no clip receives the labels of a clip from its own source video."""
    sources = np.asarray(sources)
    order = rng.permutation(len(sources))
    for _ in range(1000):
        bad = np.flatnonzero(sources[order] == sources)
        if not len(bad):
            return order
        for i in bad:
            j = rng.integers(len(order))
            order[i], order[j] = order[j], order[i]
    raise ValueError("too many clips from one source video")


def moved_labels(labels, length):
    """The labels of another clip at the same relative position."""
    return labels[((np.arange(length) + 0.5) * len(labels) / length).astype(int)]


def null_round(job):
    """{method: [AUCs]} for one permutation; seed None keeps the true labels."""
    methods, clips, first, seed = job
    order = np.arange(len(clips)) if seed is None else donors([c.source for c in clips], np.random.default_rng(seed))
    labels = [moved_labels(clips[j].labels, c.num_frames) for c, j in zip(clips, order)]
    out = {}
    for k, seeds in methods.items():
        rows = [Evaluator([np.where(np.arange(len(s)) < first, np.nan, s) for s in scores], labels)() for scores in seeds]
        out[k] = [np.mean([r[m] for r in rows]) for m in AUC]
    return out


def load_test(clips):
    """The same methods from the files of the single test run."""
    names = {CLASSIC: ["hof_gmm_regions"], "ConvAE": [f"convae_seed{i}" for i in range(3)], "Future frame": [f"future_frame_seed{i}" for i in range(3)],
             MAIN: ["vjepa2_surprise"], "V-JEPA 2 context average": ["vjepa2_average"], "VideoMAE surprise": ["videomae_surprise"],
             STEP1: ["vjepa2_surprise_step1"]}
    return {k: [load_scores(f"scores/final_test/{n}.npz", clips) for n in v] for k, v in names.items()}


def load_methods(clips):
    """{method: scores of every seed} with the configurations fixed before."""
    paths, classic, convae, future = (yaml.safe_load(Path(f"configs/{n}.yaml").read_text())
                                      for n in ("paths", "final_classic", "final_convae", "final_anopred"))
    root = Path(paths["scores"])

    def trained(cfg):
        return [load_scores(root / Path(r["config"]).stem / f"step{cfg['step']:06d}_{cfg['score']}.npz", clips)
                for r in cfg["seeds"].values()]
    with open("results/dota/frozen_dev_chosen.csv") as f:
        chosen = {r["descriptor"]: r["chosen"] for r in csv.DictReader(f) if r["model"] == "surprise"}
    v = chosen["vjepa2"]
    files = {MAIN: root / "frozen_dev" / f"{v}.npz",
             "V-JEPA 2 context average": root / "frozen_dev_controls" / f"{v.replace('_surprise_', '_average_')}.npz",
             "VideoMAE surprise": root / "frozen_dev" / f"{chosen['videomae']}.npz",
             STEP1: root / "frozen_dev" / f"{v.replace('_step2_', '_step1_')}.npz"}
    return ({CLASSIC: [load_scores(classic["methods"]["hof_gmm_regions"]["scores"].format(split="dev"), clips)],
             "ConvAE": trained(convae), "Future frame": trained(future)} | {k: [load_scores(p, clips)] for k, p in files.items()})


def analyse(methods, clips, boot, scales=None):
    """Profiles, rise, level after the end and parts of the AUC for one group of clips.

    scales: {method: (mean, standard deviation, normal level) of every seed}, from the development split; by default the
    clips give their own scale. The level is the score of a clip without any."""
    scaled = {k: [standardise(s, clips) if scales is None else [(x - v[0]) / v[1] for x in s]
                  for s, v in zip(seeds, scales[k] if scales else seeds)] for k, seeds in methods.items()}
    n, out = np.array([c.num_frames for c in clips]), {"clips": len(clips), "profile": {}}
    for name, span in SPAN.items():
        at = np.array([getattr(c, name) for c in clips])
        same = (at + span[0] >= FIRST) & (at + span[1] < n)
        labelled = aligned([c.labels.astype(float) for c in clips], at, span)
        out["profile"][name] = {"moments": np.arange(span[0], span[1] + 1) / 10, "methods": {},
                                "labelled": {"own": 100 * np.nanmean(labelled, 0), "same": 100 * labelled[same].mean(0)}}
        for k, seeds in scaled.items():
            rows = np.mean([aligned(s, at, span) for s in seeds], axis=0)
            if np.isnan(rows[same]).any():
                raise ValueError(f"{k} has no score on some frames after {FIRST}")
            out["profile"][name]["methods"][k] = {"own": summary(rows, boot), "same": summary(rows[same], boot[:, same])}
            if name == "start":
                out.setdefault("rise", {})[k] = rise(rows[same], boot[:, same])
    level = {k: np.mean([after_end(s, clips) for s in seeds], axis=0) for k, seeds in scaled.items()}
    level[f"{MAIN}, step 2 - step 1"] = level[MAIN] - level[STEP1]
    out["after"] = {k: summary(v, boot) for k, v in level.items()}
    out["parts"] = {}
    for first in (0, FIRST):
        value, samples, use = {}, {}, [i for i, c in enumerate(clips) if c.num_frames > first]
        kept, weights = [clips[i] for i in use], boot[:, use]
        for k, seeds in methods.items():
            level = [v[2] for v in scales[k]] if scales else [None] * len(seeds)
            parts = [Parts(fill_missing([s[i] for i in use], e), kept, first) for s, e in zip(seeds, level, strict=True)]
            runs = [[p(w) for p in parts] for w in (np.ones(len(kept)), *weights)]
            table = {g: np.array([np.mean([p[g][0] for p in r]) for r in runs]) for g in runs[0][0]}
            value[k], samples[k] = {g: v[0] for g, v in table.items()}, {g: v[1:] for g, v in table.items()}
            pairs = {g: runs[0][0][g][1] for g in PARTS}
        pct = {g: 100 * v / sum(pairs.values()) for g, v in pairs.items()}
        out["parts"][first] = {
            "pairs": pct,
            "auc": {k: {g: [v[g], *interval(samples[k][g][np.isfinite(samples[k][g])])] for g in v} for k, v in value.items()},
            "difference": {f"{a} - {b}": {g: [value[a][g] - value[b][g], *interval((samples[a][g] - samples[b][g])[np.isfinite(samples[a][g])])]
                                          for g in value[a]}
                           for a, b in ((MAIN, CLASSIC), (STEP1, CLASSIC), (MAIN, STEP1), ("V-JEPA 2 context average", CLASSIC))}}
    return out


def cell(v, digits=1, sign=""):
    return f"{v[0]:{sign}.{digits}f} [{v[1]:{sign}.{digits}f}, {v[2]:{sign}.{digits}f}]"


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1), *("| " + " | ".join(r) + " |" for r in rows), ""]


def report(results, rounds, samples, split="dev"):
    whole = results["all"]
    text = [f"# Scores around the anomaly, {'development' if split == 'dev' else split} split", "",
            f"{whole['clips']} clips, 95% intervals from a bootstrap over clips (n = {samples}). Scores in standard deviations of the "
            f"frames before the anomaly{'' if split == 'dev' else ' of the development split'}, from frame {FIRST} on; one scale for all clips. The annotations have the start of the "
            "anomaly (inevitable) and its end (objects gone or at rest), not the impact. Seeds: mean of the standardised scores.", ""]
    for subset, r in results.items():
        text += [f"## {subset}: {r['clips']} clips" + ("" if subset == "all" else ", only for information"), ""]
        for name in SPAN:
            p = r["profile"][name]
            picks = [i for i, t in enumerate(p["moments"]) if float(t).is_integer()]
            for kind, title in (("own", "all clips with their own score at the moment"), ("same", "the same clips at every moment")):
                text += [f"### Around the {name}: {title}", ""]
                text += table(["method", *(f"{p['moments'][i]:+.0f} s" for i in picks)],
                              [["frames labelled anomalous (%)", *(f"{p['labelled'][kind][i]:.0f}" for i in picks)]]
                              + [[k, *(f"{cell([v[kind][x][i] for x in ('mean', 'low', 'high')], 2)}, n = {v[kind]['clips'][i]}" for i in picks)]
                                 for k, v in p["methods"].items()])
        text += ["### When the score rises", "",
                 "Same clips as above. Change from the mean of the clip between -2 and -1 s. Begins: the first moment after which the "
                 f"interval stays above zero for {RUN} frames. Seconds from the start of the anomaly.", ""]
        text += table(["method", "clips", "begins", "half of the peak", "peak", "height of the peak", "change at the start"],
                      [[k, str(v["clips"]), "never" if np.isnan(v["begins"]) else f"{v['begins']:+.1f}", cell(v["half"], 1, "+"),
                        cell(v["peak"], 1, "+"), cell(v["height"], 2, "+"), cell(v["at_start"], 2, "+")] for k, v in r["rise"].items()])
        text += ["### Level after the end", "",
                 f"Mean score minus the mean of the same clip before the anomaly; clips with at least {LEAST} normal frames from frame "
                 f"{FIRST} on. A window touches the anomaly until 1.5 s after the end at step 1 and until 3.0 s at step 2.", ""]
        text += table(["method", *AFTER], [[k, *(f"{cell([v[x][j] for x in ('mean', 'low', 'high')], 2, '+')}, n = {v['clips'][j]}"
                                                for j in range(len(AFTER)))] for k, v in r["after"].items()])
        for first, p in r["parts"].items():
            text += [f"### Parts of the standard AUC, {'frames from ' + str(first) + ' on' if first else 'all frames'}", "",
                     "AUC of the anomalous frames against one group of normal frames. The standard AUC is the mean of the groups, weighted by "
                     "the pairs.", ""]
            columns = [*PARTS, "after", "all", "without the first 3 s after"]
            text += table(["method", *columns], [["pairs (%)", *(f"{p['pairs'][g]:.1f}" if g in PARTS else "" for g in columns)]]
                          + [[k, *(cell(v[g]) for g in columns)] for k, v in p["auc"].items()]
                          + [[k, *(cell(v[g], 1, "+") for g in columns)] for k, v in p["difference"].items()])
        for first, p in r.get("null", {}).items():
            text += [f"### Null test, {'frames from ' + str(first) + ' on' if first else 'all frames'}", "",
                     f"True value; mean and 2.5-97.5 percentiles over {rounds} permutations with the labels of a clip from another source "
                     "video, at the same relative position.", ""]
            text += table(["method", *AUC], [[k, *(f"{t:.1f}; {cell(z)}" for t, z in zip(v["true"], v["null"]))] for k, v in p.items()])
    return "\n".join(text)


def plain(x):
    """numpy values to JSON; NaN becomes null."""
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [plain(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), 5) if np.isfinite(x) else None
    return x.item() if isinstance(x, np.generic) else x


def job(args):
    subset, *rest = args
    return subset, analyse(*rest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["dev", "test"], default="dev", help="test: from the saved scores, without the null test")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--rounds", type=int, default=100, help="permutations of the null test")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default=None, help="default: results/dota/profile_<split>")
    a = p.parse_args()
    root = yaml.safe_load(Path("configs/paths.yaml").read_text())["annotations"]
    fit, dev = split_dev([c for c in load_split(root, "train") if is_consistent(c)])
    a.out = a.out or f"results/dota/profile_{a.split}"
    methods, position, scales = load_methods(dev), {k: [s] for k, s in position_baselines(dev, fit).items()}, None
    if a.split == "test":
        scales = {k: [(*scale(s, dev), normal_level(fill_missing(s), dev)) for s in seeds] for k, seeds in methods.items()}
        dev = load_split(root, "val")  # from here on, the clips of the figure
        methods = load_test(dev)
    boot = np.random.default_rng(0).multinomial(len(dev), np.full(len(dev), 1 / len(dev)), a.bootstrap).astype(float)
    groups = {k: [i for i, c in enumerate(dev) if f(c)] for k, f in SUBSETS.items()}

    def pick(m, keep):
        return {k: [[s[i] for i in keep] for s in seeds] for k, seeds in m.items()}
    with Pool(a.workers) as pool:
        results = dict(pool.map(job, [(k, pick(methods, v), [dev[i] for i in v], boot[:, v], scales) for k, v in groups.items()], chunksize=1))
        for k, keep in groups.items() if a.split == "dev" else ():
            results[k]["null"] = {}
            filled = {n: [fill_missing(s) for s in seeds] for n, seeds in pick(position | methods, keep).items()}
            for first in (0, FIRST):
                runs = pool.map(null_round, [(filled, [dev[i] for i in keep], first, s) for s in (None, *range(a.rounds))])
                null = {n: np.array([r[n] for r in runs[1:]]) for n in filled}
                results[k]["null"][first] = {n: {"true": runs[0][n], "null": [[v.mean(), *interval(v)] for v in null[n].T]} for n in filled}
    text = report(results, a.rounds, a.bootstrap, a.split)
    print(text)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".md").write_text(text)
    Path(a.out + ".json").write_text(json.dumps(plain({"git": GIT_HASH, "first": FIRST, "bootstrap": a.bootstrap, "rounds": a.rounds, "results": results})))


if __name__ == "__main__":
    main()
