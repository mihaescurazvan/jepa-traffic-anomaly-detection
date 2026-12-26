"""Usage: python literature_scores.py [--split dev] [--method scl surprise] [--per-cell]
       python literature_scores.py --folder <folder of clips> [--train-folder <folder of normal clips>]

Sparse combinations (Lu et al., 2013) and Bayesian surprise (Itti and Baldi, 2005), adapted to dashcam videos."""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import Pool
from pathlib import Path

from normality_scores import add_folder_arguments, data, smooth, training_picks  # first: it sets one thread per process

import cv2
import numpy as np
import yaml

from tad.classic.combinations import COUNTS, LENGTH, WEIGHTS, Combinations, align, cube_gradients
from tad.classic.motion import camera_motion
from tad.classic.surprise import CELLS, CHANNELS, cell_source, channels, surprise
from tad.data.frames import clip_folder, load_frames
from tad.scores import save_scores

MODES = ["raw", "aligned"]
LIMITS = {"l0.2": 0.2, "l0.04": 0.04}
DECAYS = {"z0.7": 0.7, "z0.95": 0.95}
POOLS, SMOOTH = ["mean", "max", "top5pc"], {"s1": 1, "s5": 5}
DIM, BURN_IN = 100, 5
SCALE_OF = np.repeat(np.arange(len(COUNTS)), COUNTS)
PCA = None  # {(mode, scale): (mean, basis)}, set in every worker


def pool_cells(s, how, weights):
    """(frames, cells) to one score per frame, over the valid cells; NaN if fewer than half are valid."""
    out = np.full(len(s), np.nan)
    ok = np.isfinite(s).mean(1) >= 0.5
    v = s[ok]
    if how == "mean":
        w = np.where(np.isfinite(v), weights, 0)
        out[ok] = (np.nan_to_num(v) * w).sum(1) / w.sum(1)
    else:
        k = 1 if how == "max" else round(0.05 * s.shape[1])
        out[ok] = np.sort(np.where(np.isfinite(v), v, -np.inf), 1)[:, -k:].mean(1)
    return out


def write(cells, weights, clips, first, name, out, info):
    """Score files of all ways to pool and smooth; `cells` holds the frames from `first` on of all clips."""
    for how in POOLS:
        pooled, at = pool_cells(cells, how, weights), 0
        rows = {}
        for c in clips:
            rows[c.name] = np.r_[np.full(first, np.nan), pooled[at:at + c.num_frames - first]]
            at += c.num_frames - first
        for sm, n in SMOOTH.items():
            save_scores(out / f"{name}_{how}_{sm}.npz", {k: smooth(v, n) for k, v in rows.items()},
                        {"config": f"{name}_{how}_{sm}", **info})


def clip_features(job):
    """Cubes and channels of the chosen frames. `sample`: raw cube gradients of a few random cells, for the PCA."""
    cv2.setNumThreads(1)
    folder, num_frames, picks, runs, sample = job
    frames = load_frames(folder, num_frames)
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    pairs = {}

    def motion(t):  # from frame t - 1 to frame t
        if t not in pairs:
            pairs[t] = camera_motion(gray[t - 1], gray[t])[0]
        return pairs[t]

    out = {}
    for mode in MODES:
        cubes, norms = [], []
        for t in picks:
            window, inside = gray[t - LENGTH + 1:t + 1], None
            if mode == "aligned":
                window, inside = align(window, [motion(k) for k in range(t - LENGTH + 2, t + 1)])
            if window is None:
                g = [np.full((n, 1500), np.nan, np.float32) for n in COUNTS]
            else:
                g = cube_gradients(window, inside)
            if sample is not None:
                rng = np.random.default_rng(sample + int(t))
                g = [v[rng.permutation(len(v))[:8]] for v in g]
                cubes.append(np.stack(g).astype(np.float32))
                continue
            x = np.concatenate([(v - PCA[mode, i][0]) @ PCA[mode, i][1] for i, v in enumerate(g)])
            n = np.linalg.norm(x, axis=1)
            cubes.append((x / np.maximum(n, 1e-6)[:, None]).astype(np.float16))
            norms.append(n.astype(np.float32))
        out[f"cubes_{mode}"] = np.stack(cubes) if cubes else np.empty((0,))
        if sample is None:
            out[f"norm_{mode}"] = np.stack(norms) if norms else np.empty((0,))
            h = [motion(t) if mode == "aligned" else None for t in runs]
            out[f"channels_{mode}"] = np.stack([
                channels(frames[t - 1], frames[t], k) if mode == "raw" or k is not None
                else np.full((CELLS[0] * CELLS[1], len(CHANNELS)), np.nan) for t, k in zip(runs, h)]).astype(np.float32)
    if sample is None:
        shape = gray[0].shape
        out["sources"] = np.stack([np.full((CELLS[0] * CELLS[1], 2), np.nan) if motion(t) is None
                                   else cell_source(motion(t), shape) for t in runs]).astype(np.float32)
    return out


def set_pca(p):
    global PCA
    PCA = p


def extract(folder, clips, root, picks, runs, workers, pca):
    """Writes one array per feature, frames of all clips one after another."""
    if (folder / "done").exists():
        return
    start = time.time()
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(clip_folder(root, c.name), c.num_frames, p, r, None) for c, p, r in zip(clips, picks, runs)]
    rows = {}
    with Pool(workers, set_pca, (pca,)) as pool:
        for d in pool.imap(clip_features, jobs, chunksize=4):
            for k, v in d.items():
                if v.size:
                    rows.setdefault(k, []).append(v)
    for k in list(rows):
        np.save(folder / f"{k}.npy", np.concatenate(rows.pop(k)))
    (folder / "done").touch()
    print(f"{folder}: {time.time() - start:.0f} s", flush=True)


def fit_pca(clips, root, picks, workers, path):
    """PCA to 100 dimensions for every mode and scale, from random cubes of one or more normal frames per clip."""
    each = max(1, 3000 // len(clips))
    if not path.exists():
        jobs = [(clip_folder(root, c.name), c.num_frames, p[:each], [], i * 1000)
                for i, (c, p) in enumerate(zip(clips, picks)) if len(p)]
        with Pool(workers) as pool:
            rows = pool.map(clip_features, jobs, chunksize=4)
        out = {}
        for mode in MODES:
            x = np.concatenate([r[f"cubes_{mode}"] for r in rows])
            for i in range(len(COUNTS)):
                v = x[:, i].reshape(-1, 1500)
                v = v[np.isfinite(v).all(1)].astype(float)
                values, vectors = np.linalg.eigh(np.cov(v, rowvar=False))
                out[f"{mode}_{i}_mean"] = v.mean(0).astype(np.float32)
                out[f"{mode}_{i}_basis"] = vectors[:, -DIM:].astype(np.float32)
                print(f"PCA {mode}, scale {i}: {100 * values[-DIM:].sum() / values.sum():.1f}% of the variance, "
                      f"{len(v)} cubes", flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **out)
    with np.load(path) as f:
        return {(m, i): (f[f"{m}_{i}_mean"], f[f"{m}_{i}_basis"]) for m in MODES for i in range(len(COUNTS))}


def unit(cubes, norm, eps):
    """Cubes of norm 1; almost empty ones stay close to zero instead of becoming amplified noise."""
    return cubes.astype(np.float32) * (norm / np.sqrt(norm ** 2 + eps ** 2))[..., None]


def run_scl(job):
    mode, setting, train, target, source, clips, out, sample, seed, per_cell, most = job
    start = time.time()
    cubes, norm = np.load(train / f"cubes_{mode}.npy", mmap_mode="r"), np.load(train / f"norm_{mode}.npy")
    y_cubes, y_norm = np.load(target / f"cubes_{mode}.npy", mmap_mode="r"), np.load(target / f"norm_{mode}.npy")
    scores, info = np.full(y_norm.shape, np.nan, np.float32), []
    groups = [[c] for c in range(len(SCALE_OF))] if per_cell else [np.flatnonzero(SCALE_OF == i) for i in range(3)]
    for cells in groups:
        eps = 0.1 * float(np.nanmedian(norm[:, cells]))
        at = np.stack(np.meshgrid(np.arange(len(norm)), cells, indexing="ij"), -1).reshape(-1, 2)
        at = at[np.isfinite(norm[at[:, 0], at[:, 1]])]
        at = at[np.random.default_rng(seed).permutation(len(at))[:2 * sample]]
        x = unit(cubes[:, cells][at[:, 0], np.searchsorted(cells, at[:, 1])], norm[at[:, 0], at[:, 1]], eps)
        half = min(sample, len(x) // 2) if not per_cell else len(x) * 4 // 5
        m = Combinations(LIMITS[setting], most=most, min_clips=min(10, max(len(np.unique(source)) // 5, 1))).fit(
            x[:half], source[at[:half, 0]], seed)
        held_out = m.score(x[half:])  # normal cubes that were not used for learning give the scale of the errors
        info.append((len(m.bases), m.covered, float((held_out < LIMITS[setting]).mean())))
        for i in range(0, len(y_norm), 2000):
            n = y_norm[i:i + 2000][:, cells]
            ok = np.isfinite(n)
            e = np.full(n.shape, np.nan, np.float32)
            e[ok] = (m.score(unit(y_cubes[i:i + 2000][:, cells][ok], n[ok], eps)) - held_out.mean()) / held_out.std()
            scores[i:i + 2000, cells] = e
    k, covered, new = np.array(info).T
    name = f"grad3d_{mode}_scl_{setting}"
    write(scores, WEIGHTS, clips, LENGTH - 1, name, out, {"seed": seed, "per_cell": per_cell, "most": most})
    return (f"{name}: {k.min():.0f}-{k.max():.0f} subspaces, {100 * covered.mean():.1f}% of the training cubes and "
            f"{100 * new.mean():.1f}% of the held-out normal cubes covered, {time.time() - start:.0f} s")


def run_surprise(job):
    mode, setting, train, target, clips, out, controls = job
    start = time.time()
    x = np.load(train / f"channels_{mode}.npy")
    rate = np.nanmean(x, 0, dtype=float)
    # the Poisson model needs a variance equal to the mean: the scale of a channel makes this true for the changes
    # between consecutive normal frames
    lengths = np.load(train / "runs.npy")
    same = np.ones(len(x) - 1, bool)
    same[np.cumsum(lengths[lengths > 0])[:-1] - 1] = False
    variance = np.nanmean((x[1:][same] - x[:-1][same]) ** 2, (0, 1), dtype=float) / 2
    scale = np.nanmean(rate, 0) / np.maximum(variance, 1e-9)  # zero for the colours of a gray video
    y = np.load(target / f"channels_{mode}.npy", mmap_mode="r")
    sources = np.load(target / "sources.npy", mmap_mode="r") if mode == "aligned" else None
    rows, at = {"bayes": [], "shannon": [], "error": []}, 0
    for c in clips:
        n = c.num_frames - 1
        s = surprise(y[at:at + n].astype(float) * scale, rate * scale, DECAYS[setting],
                     None if sources is None else sources[at:at + n])
        for k, v in s.items():
            v[:BURN_IN] = np.nan
            rows[k].append(v.astype(np.float32))
        at += n
    name = f"channels_{mode}_{{}}_{setting}"
    one = np.ones(CELLS[0] * CELLS[1])
    write(np.concatenate(rows["bayes"]), one, clips, 1, name.format("surprise"), out, {})
    for k in ("shannon", "error"):
        write(np.concatenate(rows[k]), one, clips, 1, name.format(k), controls, {})
    return (f"{name.format('surprise')}: {time.time() - start:.0f} s, scales "
            + " ".join(f"{c}={v:.2g}" for c, v in zip(CHANNELS, scale)))


def main():
    ap = argparse.ArgumentParser()
    add_folder_arguments(ap)
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--method", nargs="+", choices=["scl", "surprise"], default=["scl", "surprise"])
    ap.add_argument("--only", nargs="*", default=None, help="configurations such as raw_l0.2 or aligned_z0.7")
    ap.add_argument("--per-cell", action="store_true", help="separate combinations for every cell, as in the paper")
    ap.add_argument("--most", type=int, default=200, help="maximum number of combinations; 1 is a plain PCA residual")
    ap.add_argument("--per-clip", type=int, default=None,
                    help="normal frames per training clip; default: 10, or about 30,000 frames in total if there are few clips")
    ap.add_argument("--sample", type=int, default=100_000, help="training cubes per scale")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache", default="runs/literature")
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--out", default=None, help="default: <scores>/literature_<split>")
    a = ap.parse_args()
    paths = yaml.safe_load(Path(a.paths).read_text())
    cache = Path(a.cache)
    (fit, fit_root, fit_name), (clips, root, name) = data(a, paths)

    picks = training_picks(fit, a.per_clip or max(10, 30_000 // len(fit)), a.seed, first=LENGTH - 1)
    rng, runs = np.random.default_rng(a.seed), []
    for c in fit:  # 8 consecutive normal frames per clip, or more if there are few clips, for the channels
        n = min(max(8, 20_000 // len(fit)), max(c.start - 1, 0))
        first = 1 + int(rng.integers(0, max(c.start - n, 1)))
        runs.append(np.arange(first, first + n))
    pca = fit_pca(fit, fit_root, picks, a.workers, cache / f"pca_{fit_name}_{a.seed}.npz")
    use = [i for i, r in enumerate(runs) if len(r)]
    train, target = cache / f"{fit_name}_{a.seed}", cache / f"{name}_{a.seed}"
    extract(train, [fit[i] for i in use], fit_root, [picks[i] for i in use], [runs[i] for i in use], a.workers, pca)
    np.save(train / "runs.npy", np.array([len(runs[i]) for i in use]))
    extract(target, clips, root, [np.arange(LENGTH - 1, c.num_frames) for c in clips],
            [np.arange(1, c.num_frames) for c in clips], a.workers, pca)

    scores = Path(paths["scores"])
    controls = scores / f"literature_{name}_controls"
    suffix = "_per_cell" * a.per_cell + (f"_most{a.most}" if a.most != 200 else "") + (f"_seed{a.seed}" if a.seed else "")
    out = Path(a.out or scores / f"literature_{name}{suffix}")
    source = np.concatenate([np.full(len(picks[i]), i) for i in use])
    wanted = lambda m, s: a.only is None or f"{m}_{s}" in a.only  # noqa: E731
    with ProcessPoolExecutor(min(a.workers, 5), max_tasks_per_child=1) as pool:
        jobs = []
        if "scl" in a.method:
            jobs += [pool.submit(run_scl, (m, s, train, target, source, clips, out, a.sample, a.seed, a.per_cell, a.most))
                     for m in MODES for s in LIMITS if wanted(m, s)]
        if "surprise" in a.method:
            jobs += [pool.submit(run_surprise, (m, s, train, target, clips, out, controls))
                     for m in MODES for s in DECAYS if wanted(m, s)]
        for f in as_completed(jobs):
            print(f.result(), flush=True)
    if "scl" in a.method:  # control: how strong the gradients are, without any model
        for m in MODES:
            write(np.load(target / f"norm_{m}.npy"), WEIGHTS, clips, LENGTH - 1, f"grad3d_{m}_energy_none", controls, {})


if __name__ == "__main__":
    main()
