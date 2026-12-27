"""Usage: python choose.py --scores 'scores/normality_dev/*.npz' [--out results/dota/normality_dev]

Chooses one configuration per descriptor and model on the development split, by the onset AUC."""
import argparse
import csv
import glob
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

from tad.data.dota import is_consistent, load_split, sample_clips, split_dev
from tad.eval.metrics import Evaluator, fill_missing, interval
from tad.scores import load_scores

CRITERION = "auc_onset"
# from the simplest value to the most complex one; a tie goes to the simpler configuration
ORDER = [["none", "l2hys", "raw", "aligned", "step1", "step2"],
         ["diagonal", "full", "q10", "q50", "k1", "k5", "K5", "K64", "nu0.1", "nu0.01", "l0.2", "l0.04", "z0.7", "z0.95",
          "tmean", "tlast"],
         ["mean", "max", "top3", "top5pc"], ["s1", "s5"]]


def parse(name):
    """(descriptor, model), rank of simplicity."""
    head, norm, model, setting, pool, smooth = name.rsplit("_", 5)
    return (head, model), tuple(o.index(v) for o, v in zip(ORDER, (norm, setting, pool, smooth)))


def evaluate(job):
    path, clips, samples = job
    ev = Evaluator(fill_missing(load_scores(path, clips)), [c.labels for c in clips])
    return Path(path).stem, ev(), np.array([ev.stratified(ev.onset, w[ev.clip]) for w in samples])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--clips", type=int, default=None, help="only a fixed random sample of the clips, for a trial")
    ap.add_argument("--bootstrap", type=int, default=500)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--out", default="results/dota/normality_dev")
    a = ap.parse_args()
    root = yaml.safe_load(Path(a.paths).read_text())["annotations"]
    clips = sample_clips(split_dev([c for c in load_split(root, "train") if is_consistent(c)])[1], a.clips)
    rng, n = np.random.default_rng(0), len(clips)
    samples = [np.bincount(rng.integers(0, n, n), minlength=n).astype(float) for _ in range(a.bootstrap)]
    with Pool(a.workers) as pool:
        rows = pool.map(evaluate, [(p, clips, samples) for p in sorted(glob.glob(a.scores))], chunksize=4)

    groups = {}
    for name, m, boot in rows:
        key, rank = parse(name)
        groups.setdefault(key, []).append((name, rank, m, boot))
    chosen = []
    for key, g in groups.items():
        best = max(g, key=lambda r: r[2][CRITERION])
        # not clearly worse than the best one: the paired interval of the difference contains zero
        tied = [r for r in g if r is best or interval(best[3] - r[3])[0] <= 0]
        pick = min(tied, key=lambda r: r[1])
        low, high = interval(pick[3])
        chosen.append({"descriptor": key[0], "model": key[1], "chosen": pick[0], **{k: round(float(v), 2) for k, v in
                       pick[2].items()}, "onset_low": round(low, 2), "onset_high": round(high, 2),
                       "best": best[0], "best_onset": round(float(best[2][CRITERION]), 2),
                       "tied": len(tied), "configurations": len(g)})
    chosen.sort(key=lambda r: -r[CRITERION])

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    for path, table in ((a.out + "_chosen.csv", chosen),
                        (a.out + "_grid.csv", [{"config": r[0], **{k: round(float(v), 2) for k, v in r[1].items()}}
                                               for r in rows])):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, table[0])
            w.writeheader()
            w.writerows(table)
    text = (f"DoTA dev: {n} clips, criterion {CRITERION}, bootstrap over clips (n = {a.bootstrap}). The values of the "
            "chosen configurations are optimistic, because they were chosen on the same clips.\n\n"
            "| descriptor | model | chosen | AUC | AUC position | AUC onset | highest in the group | tied |\n"
            "|---|---|---|---:|---:|---:|---:|---:|\n")
    for r in chosen:
        text += (f"| {r['descriptor']} | {r['model']} | {r['chosen'].split('_' + r['model'])[0].split('_')[-1]}, "
                 f"{', '.join(r['chosen'].rsplit('_', 3)[1:])} | {r['auc']:.1f} | {r['auc_position']:.1f} | "
                 f"{r['auc_onset']:.1f} [{r['onset_low']:.1f}, {r['onset_high']:.1f}] | {r['best_onset']:.1f} | "
                 f"{r['tied']}/{r['configurations']} |\n")
    Path(a.out + "_chosen.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
