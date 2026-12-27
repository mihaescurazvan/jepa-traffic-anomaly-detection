"""Usage: python classic_scores.py [--split dev] [--clips 100]   or   python classic_scores.py --folder <folder>

Scores without training: frame difference, colour change, optical flow, residual flow, global motion, flow prediction."""
import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import yaml

from tad.classic.color import color_signals
from tad.classic.motion import motion_signals
from tad.classic.regions import over_regions
from tad.data.dota import is_consistent, load_split, sample_clips, split_dev
from tad.data.frames import clip_folder, folder_clips, load_frames
from tad.scores import save_scores


def frame_scores(frames):
    """{score name: (T,)}; signals on regions give their mean and their maximum."""
    out = {}
    for name, s in (motion_signals(frames) | color_signals(frames)).items():
        if s.shape[1] == 1:
            out[name] = s[:, 0]
        else:
            out |= {f"{name}_{how}": over_regions(s, how) for how in ("mean", "max")}
    return out


def score_clip(job):
    cv2.setNumThreads(1)
    name, folder, num_frames = job
    return name, frame_scores(load_frames(folder, num_frames))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--test-run", action="store_true", help="set by final_scores.py for the single run on the test split")
    ap.add_argument("--clips", type=int, default=None, help="only a fixed random sample of the clips")
    ap.add_argument("--folder", default=None, help="any folder of images, or one subfolder of images per clip")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--out", default=None, help="default: <scores>/classic_<split>")
    a = ap.parse_args()
    if a.split == "test" and not a.test_run:
        ap.error("the test split is run once, by final_scores.py")

    paths = yaml.safe_load(Path(a.paths).read_text())
    if a.folder:
        root, clips = folder_clips(a.folder)
        jobs = [(c.name, clip_folder(root, c.name), c.num_frames) for c in clips]
    else:
        clips = load_split(paths["annotations"], "val" if a.split == "test" else "train")
        if a.split == "dev":
            clips = split_dev([c for c in clips if is_consistent(c)])[1]
        jobs = [(c.name, Path(paths["frames"]) / c.name / "images", c.num_frames) for c in sample_clips(clips, a.clips)]
    out = Path(a.out or Path(paths["scores"]) / f"classic_{Path(a.folder).name if a.folder else a.split}")

    start = time.time()
    with Pool(min(a.workers, len(jobs))) as pool:
        scores = dict(pool.imap_unordered(score_clip, jobs))
    frames = sum(len(s["flow_mean"]) for s in scores.values())
    print(f"{len(scores)} clips, {frames} frames, {time.time() - start:.0f} s")
    for name in next(iter(scores.values())):
        save_scores(out / f"{name}.npz", {c: s[name] for c, s in scores.items()}, {"signal": name, "clips": a.clips})
    failed = np.concatenate([np.isnan(s["global_motion"][1:]) for s in scores.values()])
    print(f"frames without a homography: {100 * failed.mean():.1f}%; scores in {out}")


if __name__ == "__main__":
    main()
