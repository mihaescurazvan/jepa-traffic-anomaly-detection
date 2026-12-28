"""Usage: python normality_scores.py [--split dev] [--only hog_l2hys_knn_k1 ...]
       python normality_scores.py --folder <folder of clips> [--train-folder <folder of normal clips>]

Fits the models of normal driving on HOG, HOF and MBH of the training clips and scores the frames of a split."""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

# one thread per process; must be set before numpy is loaded
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from tad.classic.descriptors import COMBINED, REGIONS, SIZES, describe, l2_hys, pixels  # noqa: E402
from tad.classic.normality import MODELS, score_settings  # noqa: E402
from tad.data.dota import is_consistent, load_split, split_dev  # noqa: E402
from tad.data.frames import clip_folder, folder_clips, load_frames  # noqa: E402
from tad.scores import save_scores  # noqa: E402

R = REGIONS[0] * REGIONS[1]
DESCRIPTORS = [*SIZES, "all"]
NORMS = ["none", "l2hys"]
POOLS = ["mean", "max", "top3"]
SMOOTH = {"s1": 1, "s5": 5}


def describe_clip(job):
    """Descriptors of the chosen frames (each with the frame before it)."""
    cv2.setNumThreads(1)
    folder, num_frames, picks, raw = job
    frames = load_frames(folder, num_frames)
    d = [{"pixels": pixels(frames[t - 1], frames[t])} if raw else describe(frames[t - 1], frames[t]) for t in picks]
    return {k: np.stack([x[k] for x in d]).astype(np.float32) for k in d[0]}


def extract(clips, frames_root, picks, cache, workers, raw=False):
    """{descriptor: (frames, regions, d)}, frames of all clips one after another; kept on disk."""
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        start = time.time()
        jobs = [(clip_folder(frames_root, c.name), c.num_frames, p, raw) for c, p in zip(clips, picks) if len(p)]
        with Pool(workers) as pool:
            rows = list(pool.imap(describe_clip, jobs, chunksize=4))
        tmp = cache.with_suffix(".tmp.npz")
        np.savez(tmp, **{k: np.concatenate([r[k] for r in rows]) for k in rows[0]})
        tmp.rename(cache)
        print(f"{cache.name}: {sum(map(len, picks))} frames in {time.time() - start:.0f} s", flush=True)
    return cache


def training_picks(clips, per_clip, seed=0, first=1):
    """The same number of random normal frames from every clip (all of them in the shortest clips)."""
    rng = np.random.default_rng(seed)
    return [np.sort(rng.permutation(np.arange(first, max(c.start, first)))[:per_clip]) for c in clips]


def prepare(path, descriptor, norm, eps=None):
    """(frames, regions, d) after block normalisation; eps comes from the training data."""
    parts, eps = [], eps or {}
    with np.load(path) as f:
        for name in COMBINED if descriptor == "all" else (descriptor,):
            x = f[name]
            blocks = [x] if name != "mbh" else [x[..., :36], x[..., 36:]]  # the two flow components separately
            for i, b in enumerate(blocks):
                if norm == "l2hys":
                    key = f"{name}{i}"
                    eps.setdefault(key, 0.1 * float(np.nanmedian(np.linalg.norm(b, axis=-1))))
                    b = l2_hys(b, eps[key])
                parts.append(b)
    return np.concatenate(parts, -1), eps


def pool_regions(s, how):
    """(frames, regions) to one score per frame, over the valid regions; NaN if fewer than half are valid."""
    out = np.full(len(s), np.nan)
    ok = np.isfinite(s).mean(1) >= 0.5
    v = s[ok]
    if how == "mean":
        out[ok] = np.nanmean(v, 1)
    else:
        k = {"max": 1, "top3": 3}[how]
        out[ok] = np.sort(np.where(np.isfinite(v), v, -np.inf), 1)[:, -k:].mean(1)
    return out


def smooth(s, n):
    """Mean of the last n frames that have a score."""
    if n == 1:
        return s
    out = np.full_like(s, np.nan)
    for t in range(len(s)):
        w = s[max(t - n + 1, 0):t + 1]
        if np.isfinite(w).any():
            out[t] = np.nanmean(w)
    return out


def run(job):
    """All configurations of one descriptor, normalisation and model."""
    descriptor, norm, model, settings, train, target, clips, out, sample, seed, zones = job
    start = time.time()
    x, eps = prepare(train, descriptor, norm)
    region = np.tile(np.arange(R), len(x))
    x = x.reshape(-1, x.shape[-1])
    keep = np.flatnonzero(np.isfinite(x).all(1))
    if not zones:
        keep = keep[np.random.default_rng(seed).permutation(len(keep))[:sample]]
    x, region = x[keep], region[keep]
    mean, std = x.mean(0, dtype=float).astype(np.float32), x.std(0, dtype=float).astype(np.float32) + 1e-6
    x = (x - mean) / std
    y, _ = prepare(target, descriptor, norm, eps)
    frames = len(y)
    y = y.reshape(-1, y.shape[-1])
    ok = np.isfinite(y).all(1)
    y = (y[ok] - mean) / std
    if zones:  # one model per region, as in the method of Yuan et al.
        where, parts = np.tile(np.arange(R), frames)[ok], {k: np.empty(len(y)) for k in settings}
        for r in range(R):
            for k, v in score_settings(model, settings, x[region == r], y[where == r], seed):
                parts[k][where == r] = v
        results = parts.items()
    else:
        results = score_settings(model, settings, x, y, seed)
    for setting, values in results:
        s = np.full(frames * R, np.nan)
        s[ok] = values
        s = s.reshape(frames, R)
        for how in POOLS:
            pooled = pool_regions(s, how)
            for sm, n in SMOOTH.items():
                scores, at = {}, 0
                for c in clips:
                    scores[c.name] = smooth(np.r_[np.nan, pooled[at:at + c.num_frames - 1]], n)
                    at += c.num_frames - 1
                name = f"{descriptor}_{norm}_{model}_{setting}_{how}_{sm}"
                save_scores(out / f"{name}.npz", scores, {"config": name, "seed": seed, "zones": zones,
                                                              "train_vectors": len(x)})
    return f"{descriptor} {norm} {model}: {time.time() - start:.0f} s"


def add_folder_arguments(ap):
    ap.add_argument("--folder", default=None, help="score any folder of images, or of one subfolder per clip")
    ap.add_argument("--train-folder", default=None, help="normal clips; default: the training clips of DoTA")


def data(a, paths):
    """(training clips, their root, name), (clips to score, their root, name)."""
    if a.folder and a.train_folder:
        dota = None
    else:
        dota = [c for c in load_split(paths["annotations"], "train") if is_consistent(c)]
    if a.train_folder:
        root, clips = folder_clips(a.train_folder)
        train = clips, root, "_".join(Path(a.train_folder).resolve().parts[-2:])
    else:
        # the frames from the anomaly on are not read, and need not be on the disk
        train = [replace(c, num_frames=c.start) for c in split_dev(dota)[0]], paths["frames"], "fit"
    if a.folder:
        root, clips = folder_clips(a.folder)
        return train, (clips, root, "_".join(Path(a.folder).resolve().parts[-2:]))
    return train, (split_dev(dota)[1] if a.split == "dev" else load_split(paths["annotations"], "val"),
                   paths["frames"], a.split)


def main():
    ap = argparse.ArgumentParser()
    add_folder_arguments(ap)
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--test-run", action="store_true", help="set by final_scores.py for the single run on the test split")
    ap.add_argument("--only", nargs="*", default=None, help="configurations <descriptor>_<norm>_<model>_<setting>")
    ap.add_argument("--per-clip", type=int, default=None,
                    help="normal frames per training clip; default: 10, or about 30,000 frames in total if there are few clips")
    ap.add_argument("--sample", type=int, default=100_000, help="training vectors per model")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--zones", action="store_true", help="a separate model for every region")
    ap.add_argument("--pixels", action="store_true", help="kNN on reduced gray frames; added after the test run, so not for the test split")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--cache", default="runs/descriptors")
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--out", default=None, help="default: <scores>/normality_<split>")
    a = ap.parse_args()
    if a.split == "test" and not a.test_run:
        ap.error("the test split is run once, by final_scores.py")
    if a.split == "test" and a.pixels:
        ap.error("the reduced pixels were added after the test run")
    paths = yaml.safe_load(Path(a.paths).read_text())
    cache = Path(a.cache)
    (fit, fit_root, fit_name), (clips, root, name) = data(a, paths)
    per_clip = a.per_clip or max(10, 30_000 // len(fit))
    raw = "_pixels" * a.pixels
    train = extract(fit, fit_root, training_picks(fit, per_clip, a.seed), cache / f"{fit_name}_{per_clip}_{a.seed}{raw}.npz",
                    a.workers, a.pixels)
    target = extract(clips, root, [np.arange(1, c.num_frames) for c in clips], cache / f"{name}{raw}.npz", a.workers, a.pixels)

    out = Path(a.out or Path(paths["scores"]) / f"{'pixels' if a.pixels else 'normality'}_{name}{'_zones' * a.zones}{f'_seed{a.seed}' * (a.seed > 0)}")
    jobs = []
    for d in ["pixels"] if a.pixels else DESCRIPTORS:
        for norm in NORMS:
            for m, settings in ({"knn": MODELS["knn"]} if a.pixels else MODELS).items():
                # finished configurations are skipped, so an interrupted run continues
                keep = [s for s in settings if (a.only is None or f"{d}_{norm}_{m}_{s}" in a.only)
                        and not (out / f"{d}_{norm}_{m}_{s}_{POOLS[-1]}_{list(SMOOTH)[-1]}.npz").exists()]
                if keep:
                    jobs.append((d, norm, m, keep, train, target, clips, out, a.sample, a.seed, a.zones))
    # unlike Pool, the executor reports a worker that was killed, e.g. for lack of memory
    with ProcessPoolExecutor(a.workers, max_tasks_per_child=1) as pool:
        for i, f in enumerate(as_completed([pool.submit(run, j) for j in jobs]), 1):
            print(f"{i}/{len(jobs)} {f.result()}", flush=True)


if __name__ == "__main__":
    main()
