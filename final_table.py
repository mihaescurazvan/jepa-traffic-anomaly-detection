"""Usage: python final_table.py [--split dev] [--against results/dota/frozen_dev.md results/dota/final_dev.md]

Tables of all final methods, with the comparisons and the rules fixed in configs/final_test.yaml before the test run.
The test split needs all score files of final_scores.py; alarm thresholds come from the development split. The
development tables use the scores the methods were chosen on; --against compares them with the tables written before."""
import argparse
import json
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

from epochs_table import with_objects
from evaluate import SUBSETS
from final_scores import final_methods, info, read
from frozen_table import AUC, FEW, OTHER, Report, bounds, cell, metric_table
from tad.data.dota import is_consistent, load_split, split_dev
from tad.eval.metrics import Evaluator, bootstrap, fill_missing, normal_level
from tad.eval.position import position_baselines
from tad.scores import GIT_HASH, load_scores

MAIN, FIRST = "auc_onset", 30  # frames from FIRST on have a score in every method
TITLES = {"flow_prediction": "flow prediction", "color_chi2": "color histogram", "hof_gmm_regions": "HOF + GMM",
          "hog_hof_mbh_knn": "HOG + HOF + MBH, kNN", "bayesian_surprise": "Bayesian surprise", "sparse_combinations": "sparse combinations",
          "convae": "ConvAE, 3 seeds", "convae_step20000": "ConvAE, step 20,000", "future_frame": "future frame, 3 seeds",
          "future_frame_step120000": "future frame, step 120,000", "vjepa2_surprise": "vjepa2 surprise", "vjepa2_copy": "vjepa2 copy",
          "vjepa2_average": "vjepa2 average", "vjepa2_untrained": "vjepa2 untrained", "vjepa2_knn": "vjepa2 kNN",
          "vjepa2_surprise_step1": "vjepa2 surprise, step 1", "videomae_surprise": "videomae surprise", "videomae_copy": "videomae copy",
          "videomae_average": "videomae average", "videomae_untrained": "videomae untrained", "videomae_knn": "videomae kNN"}
CHECK = "anopred_full"        # only for the comparison with the literature
# names of the same methods in the tables written before
OLD = {"flow_prediction_mean": "flow prediction", "color_chi2_grid_mean": "color histogram", "hof_none_gmm_K5_mean_s1": "HOF + GMM",
       "all_none_knn_k1_mean_s1": "HOG + HOF + MBH, kNN", "channels_raw_surprise_z0.7_mean_s5": "Bayesian surprise",
       "grad3d_raw_scl_l0.2_mean_s1": "sparse combinations", "convae_3_seeds": "ConvAE, 3 seeds", "future_frame_3_seeds": "future frame, 3 seeds"}
NEAR = 0.1001                 # the old tables were rounded twice


def load_all(split, clips, dev, fit, scores):
    """{title: seeds}, the same on dev, both with the missing first scores as NaN; {title: role}."""
    files, roles = {}, {}
    for name, m in final_methods().items():
        title = TITLES.get(m["method"], m["method"])
        files.setdefault(title, []).append((f"{scores}/final_test/{name}.npz", m["dev"]))
        roles[title] = m["role"]
    if split == "test":
        wanted = [f for v in files.values() for f, _ in v]
        missing = [f for f in wanted if not Path(f).exists()]
        if missing:
            raise SystemExit(f"{len(missing)} of {len(wanted)} score files of the test split are missing, e.g. {missing[0]}: no table")
        wrong = [f for f in wanted if info(f).get("split") != "test"]
        if wrong:
            raise SystemExit(f"{wrong[0]} is not from the test run")
    on_dev = {k: [s] for k, s in position_baselines(dev, fit).items()} | {k: [load_scores(d, dev) for _, d in v] for k, v in files.items()}
    if split == "dev":
        return on_dev, on_dev, roles
    methods = {k: [s] for k, s in position_baselines(clips, fit + dev).items()} | {k: [load_scores(f, clips) for f, _ in v] for k, v in files.items()}
    return methods, on_dev, roles


def prepare(methods, on_dev, clips, dev, first):
    """(scores, scores on dev, clips) on one set of frames: all of them or those from `first` on.

    A missing score is completed as in the protocol: the last score before it, or the first one of the clip. A clip
    without any score gets the median score of the normal development frames. Shorter clips have no common frame."""
    dev_filled = {k: [fill_missing(s) for s in seeds] for k, seeds in on_dev.items()}
    use = [i for i, c in enumerate(clips) if c.num_frames > first]
    filled = {k: [fill_missing(s, normal_level(d, dev)) for s, d in zip(seeds, dev_filled[k], strict=True)] for k, seeds in methods.items()}
    return {k: [[s[i] for i in use] for s in seeds] for k, seeds in filled.items()}, dev_filled, [clips[i] for i in use]


def completed(methods, clips, first=FIRST):
    """{method: common frames without their own score}, e.g. where the camera motion could not be estimated."""
    count = {k: sum(int(np.isnan(s[first:]).sum()) for s in seeds[0]) for k, seeds in methods.items()}
    return {k: n for k, n in count.items() if n}


def analyse(job):
    """Values, intervals and paired differences for one group of clips and one set of frames."""
    methods, on_dev, clips, dev, subset, first, pairs, samples, unit = job
    scores, dev_scores, clips = prepare(methods, on_dev, clips, dev, first)
    keep = [i for i, c in enumerate(clips) if SUBSETS[subset](c)]
    group = [clips[i] for i in keep]
    reports = {k: Report([[s[i] for i in keep] for s in seeds], group, first, Report(dev_scores[k], dev, first).thresholds)
               for k, seeds in scores.items()}
    boot = dict(zip(reports, bootstrap(list(reports.values()), [getattr(c, unit) for c in group], samples)))
    value = {k: r() for k, r in reports.items()}
    frames, normal = np.concatenate([c.labels[first:] for c in group]), [max(c.start - first, 0) for c in group]
    return {"clips": len(group), "frames": len(frames), "anomalous": 100 * frames.mean(), "before": sum(normal),
            "with_before": sum(n > 0 for n in normal),
            "rows": {k: {m: [value[k][m], *bounds(boot[k][m])] for m in (*AUC, *OTHER)} for k in reports},
            "diff": {f"{a} - {b}": {m: [value[a][m] - value[b][m], *bounds(boot[a][m] - boot[b][m])] for m in AUC} for a, b in pairs}}


def verdict(v):
    """The whole 95% interval on one side of zero, or nothing can be said."""
    return "better" if v[1] > 0 else "worse" if v[2] < 0 else "cannot say"


def comparisons():
    """(the four main ones, the informative ones, those of the secondary variant) as pairs of titles."""
    c = read("final_test")["main_comparisons"]
    assert c["metric"] == MAIN
    surprise, against = TITLES[c["method"]], [TITLES.get(b, b) for b in c["against"]]
    main = [(surprise, b) for b in against]
    more = [(surprise, b) for b in ("vjepa2 copy", "vjepa2 untrained", "vjepa2 kNN", "ConvAE, 3 seeds")]
    more += [("videomae surprise", b) for b in ("anomaly_frequency", "HOF + GMM", "future frame, 3 seeds", "videomae average",
                                                "videomae copy", "videomae untrained", "videomae kNN", "ConvAE, 3 seeds")]
    more += [(surprise, "videomae surprise"), ("vjepa2 kNN", "videomae kNN")]
    first = TITLES["vjepa2_surprise_step1"]
    return main, more, [(first, surprise), *((first, b) for b in against)]


def minmax(seeds, clips, use):
    """Mean over the seeds of the AUC after min-max per clip, on all clips and on those with objects."""
    def auc(keep):
        return np.mean([Evaluator([s[i] for i in keep], [clips[i].labels for i in keep])()["auc_minmax"] for s in seeds])
    return auc(range(len(clips))), auc([i for i, u in enumerate(use) if u])


def differences(pairs, sets, judged=False):
    lines = ["| difference | all frames | common frames |" + (" verdict, all frames |" if judged else ""), "|---|---:|---:|" + "---|" * judged]
    for a, b in pairs:
        d = [s["diff"][f"{a} - {b}"][MAIN] for s in sets]
        lines.append(f"| {a} - {b} | " + " | ".join(cell(v, sign="+") for v in d) + " |" + (f" {verdict(d[0])} |" if judged else ""))
    return lines


def write(split, clips, gaps, results, by_source, roles, literature, categories, samples):
    main, more, secondary = comparisons()
    whole = results["all"]
    appendix = [k for k in whole[0]["rows"] if roles.get(k) in ("appendix", "secondary") and k != TITLES["vjepa2_surprise_step1"]]
    text = [f"# All final methods, DoTA {split}", "",
            f"{len(clips)} clips, 95% intervals from a bootstrap over clips (n = {samples}). Seeds: mean of the metrics. "
            + ("The configurations were chosen on the same clips, so the values are optimistic. " if split == "dev" else
               "Everything was fixed on the training and development clips before this run. ")
            + "All frames: those without a score take the first valid score of the clip. "
            f"Common frames: from frame {FIRST} on, where every method has its own score"
            + ("" if not gaps else "; exceptions, which take the last score before them: "
               + ", ".join(f"{k}, {n} frames" for k, n in gaps.items())) + ".", "", "## Main comparisons", "",
            f"Metric: {MAIN}, paired. Better or worse: the whole interval is on one side of zero. Four separate comparisons, without a "
            "correction for their number.", "", *differences(main, whole, judged=True)]
    d = [s["diff"][f"{main[-1][0]} - {main[-1][1]}"][MAIN] for s in whole]
    text += ["", "Rule for the predictor: the interval above zero on both sets of frames. **"
             + ("The predictor brings a signal beyond the average of the context." if all(v[1] > 0 for v in d) else
                "The predictor brings no signal beyond the average of the context.") + "**", "",
             "### Bootstrap over the source videos", "", "The same differences, without a role in the verdict.", "", *differences(main, by_source)]
    text += ["", "## AUC"]
    names = ["all frames", f"common frames, from frame {FIRST} on"]
    for title, r in zip(names, whole):
        text += ["", f"### {title[0].upper() + title[1:]}", "", f"{r['clips']} clips, {r['frames']} frames, {r['anomalous']:.1f}% anomalous; "
                 f"{r['before']} frames before the anomaly, from {r['with_before']} clips.", "",
                 metric_table({k: v for k, v in r["rows"].items() if k not in appendix}, AUC)]
    text += ["", "## Other metrics", "", "One threshold per method, exceeded by 10% of the development frames before the anomaly in the same "
             "set of frames. On the common frames, the delay is counted from the first common frame if the anomaly starts before it."]
    for title, r in zip(names, whole):
        text += ["", f"### {title[0].upper() + title[1:]}", "", metric_table({k: v for k, v in r["rows"].items() if k not in appendix}, OTHER)]
    text += ["", f"## Other differences, {MAIN}, only for information", "", *differences(more, whole), "", "## Secondary variant: V-JEPA 2 at step 1", "",
             "Declared before the test run, without a role in the main conclusion.", "", *differences(secondary, whole)]
    parts = [r for s in ("ego", "non_ego") for r in results[s]]
    text += ["", "## Ego and non-ego, only for information", "", f"{parts[0]['clips']} ego and {parts[2]['clips']} non-ego clips. Metric: {MAIN}.", "",
             "| method | ego, all frames | ego, common frames | non_ego, all frames | non_ego, common frames |", "|---|" + "---:|" * 4,
             *(f"| {k} | " + " | ".join(cell(r["rows"][k][MAIN]) for r in parts) + " |" for k in whole[0]["rows"] if k not in appendix),
             *(f"| {a} - {b} | " + " | ".join(cell(r["diff"][f"{a} - {b}"][MAIN], sign="+") for r in parts) + " |" for a, b in main)]
    sizes, values = categories
    text += ["", "## Categories, only for information", "", f"{MAIN} on all frames, without an interval. Categories with fewer than {FEW} clips are "
             "together.", "", "| method | " + " | ".join(f"{k} ({n})" for k, n in sizes.items()) + " |", "|---|" + "---:|" * len(sizes),
             *(f"| {k} | " + " | ".join(f"{x:.1f}" for x in v) + " |" for k, v in values.items() if k not in appendix)]
    use, table = literature
    text += ["", "## Comparison with the literature", "", f"AUC after min-max per clip, all frames; {sum(use)} clips have objects and a known "
             f"category. {CHECK} (all losses, -PSNR, seed 0) only checks the implementation against the published 67.5.", "",
             "| method | all clips | clips with objects |", "|---|---:|---:|", *(f"| {k} | {x:.1f} | {y:.1f} |" for k, (x, y) in table.items())]
    text += ["", "## Appendix: sparse combinations and the last training step"]
    for title, r in zip(names, whole):
        text += ["", f"### {title[0].upper() + title[1:]}", "", metric_table({k: r["rows"][k] for k in appendix}, AUC)]
    return "\n".join(text) + "\n"


def numbers(path):
    """{(section, columns, method): first number of every cell} of the tables of a .md file; sections by set of frames."""
    out, section, head = {}, "all", None
    for line in Path(path).read_text().splitlines():
        if line.startswith("#"):
            section, head = "common" if "ommon frames" in line else "source" if "source videos" in line else "all", None
        elif line.startswith("|---"):
            continue
        elif line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if head is None:
                head = cells
            else:
                for column, c in zip(head[1:], cells[1:]):
                    v = [float(x) for x in re.findall(r"[-+]?\d+\.\d+", c)]
                    if v:
                        out[section, cells[0], column] = v
        else:
            head = None
    return out


def compare_tables(new, paths):
    """Every cell of the older tables that has the same method, metric and set of frames; intervals included."""
    mine, lines, ok = numbers(new), [], True
    for p in paths:
        old = {(s, OLD.get(m, m), c): v for (s, m, c), v in numbers(p).items()}
        same = [k for k in old if k in mine and len(old[k]) == len(mine[k])]
        if not same:
            raise ValueError(f"{p} has no cell of this table")
        worst = max(same, key=lambda k: max(abs(x - y) for x, y in zip(old[k], mine[k])))
        gap = max(abs(x - y) for x, y in zip(old[worst], mine[worst]))
        ok &= gap <= NEAR
        lines.append(f"- {p}: {len(same)} cells of {len({k[1] for k in same})} rows, largest difference {gap:.2f} ({', '.join(worst)}); "
                     f"rows not in this table: {', '.join(sorted({k[1] for k in old} - {k[1] for k in mine})) or 'none'}")
    return lines, ok


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--against", nargs="*", default=[], help="tables written before, with --split dev")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", default=None, help="default: results/dota/final_<split>_all")
    a = p.parse_args()
    paths = yaml.safe_load(Path("configs/paths.yaml").read_text())
    fit, dev = split_dev([c for c in load_split(paths["annotations"], "train") if is_consistent(c)])
    clips = load_split(paths["annotations"], "val") if a.split == "test" else dev
    methods, on_dev, roles = load_all(a.split, clips, dev, fit, paths["scores"])
    use = with_objects(paths["annotations"], clips)
    filled = prepare(methods, on_dev, clips, dev, 0)[0]
    literature = use, {k: minmax(s, clips, use) for k, s in filled.items()}
    for m in (methods, on_dev, filled):
        m.pop(CHECK, None)

    pairs = list(dict.fromkeys(x for group in comparisons() for x in group))
    jobs = [(methods, on_dev, clips, dev, s, f, pairs, a.bootstrap, "name") for s in SUBSETS for f in (0, FIRST)]
    jobs += [(methods, on_dev, clips, dev, "all", f, pairs, a.bootstrap, "source") for f in (0, FIRST)]
    with Pool(a.workers) as pool:
        done = pool.map(analyse, jobs, chunksize=1)
    results = {s: done[2 * i:2 * i + 2] for i, s in enumerate(SUBSETS)}
    count = {}
    for c in clips:
        count[c.category] = count.get(c.category, 0) + 1
    large = sorted((k for k, n in count.items() if n >= FEW), key=lambda k: -count[k])
    groups = {k: [i for i, c in enumerate(clips) if c.category == k] for k in large}
    groups["other categories"] = [i for i, c in enumerate(clips) if c.category not in large]
    groups = {k: v for k, v in groups.items() if v}
    values = {k: [np.mean([Evaluator([s[i] for i in v], [clips[i].labels for i in v])()[MAIN] for s in seeds]) for v in groups.values()]
              for k, seeds in filled.items()}
    out = a.out or f"results/dota/final_{a.split}_all"
    text = write(a.split, clips, completed(methods, clips), results, done[-2:], roles, literature, ({k: len(v) for k, v in groups.items()}, values), a.bootstrap)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out + ".md").write_text(text)
    Path(out + ".json").write_text(json.dumps({"git": GIT_HASH, "split": a.split, "results": results, "by_source": done[-2:],
                                               "literature": literature[1]}, indent=1, default=float))
    print(text)
    if a.against:
        lines, ok = compare_tables(out + ".md", a.against)
        print("\n".join(lines))
        if not ok:
            raise SystemExit("the tables differ from those written before")


if __name__ == "__main__":
    main()
