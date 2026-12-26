"""Usage: python prepare_shake.py [--out data/ucsd_shake] [--example Test014]

Writes UCSD Ped1 and Ped2 as seen by a moving camera: a still window (control) and three speeds measured on DoTA."""
import argparse
import json
import shutil
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import yaml

from tad.classic.motion import camera_displacement, camera_motion
from tad.data import shake
from tad.data.dota import is_consistent, load_split, split_dev
from tad.data.frames import image_files, load_frames

REPEATS = {"ped1": 10, "ped2": 3}  # random paths per speed; Ped2 has only 12 test clips
WHOLE = [("control", None, 0)] + [(f"high_r{r}", "high", r) for r in range(3)]  # check without interpolation, Ped1


def measure(job):
    """(T - 1, 3) for the normal frames of a clip: mean dx, dy and mean displacement, in % of the width."""
    cv2.setNumThreads(1)
    name, folder, num_frames = job
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in load_frames(folder, num_frames)]
    out = np.full((len(gray) - 1, 3), np.nan)
    for t in range(1, len(gray)):
        h, _ = camera_motion(gray[t - 1], gray[t])
        if h is not None:
            d = camera_displacement(h, gray[t].shape) * 100 / gray[t].shape[1]
            out[t - 1] = *d.reshape(-1, 2).mean(0), np.linalg.norm(d, axis=-1).mean()
    return name, out


def dota_motions(paths, cache, workers):
    """{clip: motion} of the normal frames of the training clips without the development split."""
    if not cache.exists():
        clips = split_dev([c for c in load_split(paths["annotations"], "train") if is_consistent(c)])[0]
        jobs = [(c.name, Path(paths["frames"]) / c.name / "images", c.start) for c in clips if c.start >= 2]
        with Pool(workers) as pool:
            motions = dict(pool.imap_unordered(measure, jobs, chunksize=4))
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **motions)
    with np.load(cache) as f:
        return {k: f[k] for k in f.files}


def conditions(repeats):
    """[(folder suffix, level or None, repetition)]"""
    return [("control", None, 0)] + [(f"{level}_r{r}", level, r) for level in shake.LEVELS for r in range(repeats)]


def path_of(clip, level, repeat, num_frames, shape, groups):
    if level is None:
        return shake.still_path(num_frames, shape)
    return shake.window_path(shake.velocity(groups[level], num_frames, f"{clip}/{level}/{repeat}"), shape)


def write_clip(job):
    cv2.setNumThreads(1)
    source, out, path = job
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    for f, corner in zip(image_files(source), path, strict=True):
        if not cv2.imwrite(str(out / f"{f.stem}.png"), shake.crop(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE), corner)):
            raise OSError(f"cannot write {out / f.stem}.png")


def visible_share(masks, path):
    """Share of the anomalous pixels that stay in the window, for the frames with an anomaly."""
    return [shake.crop(m.astype(np.float32), p, cv2.INTER_LINEAR).sum() / m.sum()
            for m, p in zip(masks, path, strict=True) if m.any()]


def example(clip, groups, out, frames=(20, 60, 100, 140, 180)):
    """Video and picture of one test clip of Ped1 in the four variants, first repetition."""
    images = [cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) for f in image_files(Path("data/ucsd/ped1/test") / clip)]
    rows = {}
    for title, level in (("control", None), *((s, s) for s in shake.LEVELS)):
        path = path_of(f"ped1/test/{clip}", level, 0, len(images), images[0].shape, groups)
        views = [cv2.resize(shake.crop(i, p), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                 for i, p in zip(images, path)]
        rows[title] = [cv2.putText(v, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 255, 2) for v in views]
    v = list(rows.values())
    grid = [np.vstack([np.hstack([v[0][t], v[1][t]]), np.hstack([v[2][t], v[3][t]])]) for t in range(len(images))]
    video = cv2.VideoWriter(str(out / f"{clip}.mp4"), cv2.VideoWriter_fourcc(*"avc1"), 10, grid[0].shape[::-1], False)
    for g in grid:
        video.write(g)
    video.release()
    cv2.imwrite(str(out / f"{clip}.png"), np.vstack([np.hstack([r[t] for t in frames]) for r in v]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/ucsd")
    ap.add_argument("--masks", default="data/ucsd/x/UCSD_Anomaly_Dataset.v1p2", help="extracted archive, for the masks")
    ap.add_argument("--out", default="data/ucsd_shake")
    ap.add_argument("--whole-pixels", action="store_true", help="only the check without interpolation (ped1_whole_*)")
    ap.add_argument("--example", default=None, help="only a video of this test clip of Ped1")
    ap.add_argument("--report", default="results/any_video/shake_visible.md")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--paths", default="configs/paths.yaml")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    motions = dota_motions(yaml.safe_load(Path(a.paths).read_text()), Path("runs/camera_motion_fit.npz"), a.workers)
    groups = shake.thirds(motions)
    speeds = ", ".join(f"{k} {v[0]:.3f}" for k, v in groups.items())
    print(f"median displacement per frame, % of the width: {speeds}")
    if a.example:
        return example(a.example, groups, out)

    if a.whole_pixels:
        jobs = []
        for suffix, level, repeat in WHOLE:
            for part in ("train", "test"):
                for d in sorted((Path(a.root) / "ped1" / part).iterdir()):
                    files = image_files(d)
                    shape = cv2.imread(str(files[0]), cv2.IMREAD_GRAYSCALE).shape
                    path = path_of(f"ped1/{part}/{d.name}", level, repeat, len(files), shape, groups)
                    jobs.append((d, out / f"ped1_whole_{suffix}" / part / d.name, shake.whole_pixels(path)))
        with Pool(a.workers) as pool:
            pool.map(write_clip, jobs, chunksize=4)
        return print(f"{len(jobs)} clips without interpolation")

    jobs, rows = [], []
    for scene, repeats in REPEATS.items():
        masks = {d.name[:-3]: [cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) > 0 for f in image_files(d)]
                 for d in sorted((Path(a.masks) / f"UCSD{scene}" / "Test").glob("Test*_gt"))}
        for suffix, level, repeat in conditions(repeats):
            shares, speed = [], []
            for part in ("train", "test"):
                for d in sorted((Path(a.root) / scene / part).iterdir()):
                    files = image_files(d)
                    shape = cv2.imread(str(files[0]), cv2.IMREAD_GRAYSCALE).shape
                    path = path_of(f"{scene}/{part}/{d.name}", level, repeat, len(files), shape, groups)
                    jobs.append((d, out / f"{scene}_{suffix}" / part / d.name, path))
                    speed.append(np.median(np.linalg.norm(np.diff(path, axis=0), axis=1)) * 100 / shape[1])
                    if part == "test" and d.name in masks:
                        shares += visible_share(masks[d.name], path)
            s = np.array(shares)
            rows.append(f"| {scene} | {suffix} | {np.median(speed):.3f} | {len(s)} | {(s < 0.01).sum()} "
                        f"({100 * (s < 0.01).mean():.1f}%) | {(s < 0.5).sum()} ({100 * (s < 0.5).mean():.1f}%) |")
    with Pool(a.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(write_clip, jobs, chunksize=4), 1):
            if i % 200 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} clips", flush=True)
    (out / "speeds.json").write_text(json.dumps({k: v[0] for k, v in groups.items()}))
    Path(a.report).write_text(
        f"Anomalies that leave the moving window ({100 * shake.WINDOW:.0f}% of the frame), over the test clips with pixel "
        f"masks: 10 of 36 on Ped1, all 12 on Ped2. Speeds measured on DoTA, % of the width per frame: {speeds}.\n\n"
        "| scene | condition | median speed | frames with an anomaly | none of it visible | less than half visible |\n"
        "|---|---|---:|---:|---:|---:|\n" + "\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
