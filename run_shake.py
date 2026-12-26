"""Usage: python run_shake.py [--only ped1_control ...] [--workers 5]

Scores the simulated clips with the methods of configs/final_classic.yaml, one condition after another; it can be resumed."""
import argparse
import shutil
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

from literature_scores import run_surprise  # first: it sets one thread per process

import cv2
import numpy as np

from prepare_shake import REPEATS, conditions
from shake_table import DIAGNOSTICS, METHODS
from tad.classic.surprise import channels
from tad.data.frames import clip_folder, folder_clips, load_frames


def clip_channels(job):
    cv2.setNumThreads(1)
    folder, num_frames, picks = job
    frames = load_frames(folder, num_frames)
    return np.stack([channels(frames[t - 1], frames[t], None) for t in picks]).astype(np.float32)


def bayesian_surprise(train_folder, folder, out, cache, workers, seed=0):
    """The same scores as literature_scores.py --method surprise --only raw_z0.7, without the cubes of the other method."""
    fit_root, fit = folder_clips(train_folder)
    root, clips = folder_clips(folder)
    rng, runs = np.random.default_rng(seed), []
    for c in fit:
        n = min(max(8, 20_000 // len(fit)), max(c.start - 1, 0))
        first = 1 + int(rng.integers(0, max(c.start - n, 1)))
        runs.append(np.arange(first, first + n))
    for name, r, some, picks in (("train", fit_root, fit, runs),
                                 ("test", root, clips, [np.arange(1, c.num_frames) for c in clips])):
        (cache / name).mkdir(parents=True, exist_ok=True)
        with Pool(workers) as pool:
            x = pool.map(clip_channels, [(clip_folder(r, c.name), c.num_frames, p) for c, p in zip(some, picks)], 1)
        np.save(cache / name / "channels_raw.npy", np.concatenate(x))
    np.save(cache / "train/runs.npy", np.array([len(r) for r in runs]))
    print(run_surprise(("raw", "z0.7", cache / "train", cache / "test", clips, out, cache / "controls")))


def score(condition, a):
    folder, cache = Path(a.data) / condition, Path("runs/shake") / condition
    test, train, scores = str(folder / "test"), str(folder / "train"), Path(a.scores)
    shutil.rmtree(cache, ignore_errors=True)
    common = ["--folder", test, "--workers", str(a.workers)]
    normality = ["normality_scores.py", *common, "--train-folder", train, "--cache", str(cache)]
    for command in (
            ["classic_scores.py", *common, "--out", str(scores / f"classic_{condition}")],
            [*normality, "--only", "hof_none_gmm_K5", "--zones", "--out", str(scores / f"normality_{condition}_zones")],
            [*normality, "--only", "all_none_knn_k1", "--out", str(scores / f"normality_{condition}")]):
        start = time.time()
        subprocess.run([sys.executable, *command], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"  {command[0]}: {time.time() - start:.0f} s", flush=True)
    start = time.time()
    bayesian_surprise(train, test, scores / f"literature_{condition}", cache, a.workers)
    print(f"  Bayesian surprise: {time.time() - start:.0f} s", flush=True)
    shutil.rmtree(cache)  # the descriptors of one condition take much space


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ucsd_shake")
    ap.add_argument("--scores", default="scores/shake")
    ap.add_argument("--only", nargs="*", default=None, help="conditions such as ped1_high_r0")
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    todo = a.only or [f"{scene}_{suffix}" for scene, n in REPEATS.items() for suffix, _, _ in conditions(n)]
    for i, condition in enumerate(todo, 1):
        if all((Path(a.scores) / f"{p.format(condition)}.npz").exists() for p in (METHODS | DIAGNOSTICS).values()):
            continue
        start = time.time()
        print(f"{i}/{len(todo)} {condition}", flush=True)
        score(condition, a)
        print(f"  total: {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
