"""Usage: python frozen_scores.py --config configs/vjepa2.yaml [--steps 1 2] [--clips 12] [--check runs/vjepa2_checks.npz]

Prediction error, controls and nearest neighbours of a frozen model on the development split. The errors of every region
and later tubelet are kept in runs/frozen_dev; a stopped run continues from the last finished part."""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from tad.config import load_config
from tad.data.color import ColorBank
from tad.data.dota import is_consistent, load_split, sample_clips, split_dev
from tad.future import frame_scores, normalise, window_index
from tad.models.frozen import load_frozen
from tad.neighbours import bank_picks, nearest, region_vectors
from tad.reconstruction import POOLS, SMOOTH, region_means, smooth
from tad.scores import GIT_HASH, save_scores
from train import pick_device

SEEDS = range(5)            # untrained predictors
NEIGHBOURS = {"k1": 1, "k5": 5}
TUBELETS = {"tmean": lambda e: e.mean(1), "tlast": lambda e: e[:, -1]}
PART = 512                  # windows in a file


def save_part(path, arrays):
    """A job stopped while writing leaves no incomplete part."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def in_parts(folder, name, n, size, compute):
    """Concatenated results of compute(first, last) over n rows; every finished part is kept on disk."""
    parts = []
    for first in range(0, n, size):
        path = folder / f"{name}_{first:06d}.npz"
        if not path.exists():
            save_part(path, compute(first, min(first + size, n)))
        with np.load(path) as f:
            parts.append({k: f[k] for k in f})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


@torch.no_grad()
def build_bank(model, frames, index, picks, batch, device):
    """Normalised feature vectors of the picked (window, region) pairs."""
    windows, at = np.unique(picks[:, 0], return_inverse=True)
    out = []
    for i in range(0, len(windows), batch):
        x = frames[torch.as_tensor(index[windows[i:i + batch]], device=frames.device)].to(device)
        v = F.normalize(region_vectors(model.encode_whole(normalise(x)), x.shape[1] // 2), dim=-1)
        use = (at >= i) & (at < i + batch)
        out.append(v[torch.as_tensor(at[use] - i), torch.as_tensor(picks[use, 1])].cpu().numpy())
    return {"vectors": np.concatenate(out)}


@torch.no_grad()
def measure(model, frames, index, bank, n_ctx, batch, device):
    """{name: (windows, later tubelets, 1 + regions)} of the errors; knn: (windows, regions, 5) distances.

    Without a bank there are no distances."""
    parts = []
    for i in range(0, len(index), batch):
        x = normalise(frames[torch.as_tensor(index[i:i + batch], device=frames.device)].to(device))
        whole = model.encode_whole(x)
        part = {k: region_means(v) for k, v in model.errors(x, n_ctx, whole).items()}
        if bank is not None:
            part["knn"] = nearest(region_vectors(whole, x.shape[2] // 2), bank)
        parts.append({k: v.float().cpu().numpy() for k, v in part.items()})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def variants(data, index, lengths, offset):
    """Yields (method, setting, regions, smoothing, one array of scores per clip)."""
    for name, values in data.items():
        if name == "knn":
            maps = {s: values[..., :k].mean(-1) for s, k in NEIGHBOURS.items()}
            maps = {s: np.c_[v.mean(1), v] for s, v in maps.items()}
        else:
            maps = {s: f(values) for s, f in TUBELETS.items()}
        for setting, v in maps.items():
            order = np.sort(v[:, 1:], 1)
            for pool in POOLS:
                s = {"mean": v[:, 0], "max": order[:, -1], "top3": order[:, -3:].mean(1)}[pool]
                clips = frame_scores(index, s, lengths, offset)
                for name_s, n in SMOOTH.items():
                    yield name, setting, pool, name_s, [smooth(c, n) for c in clips]


def check(data, index, bank, path, step, limit=1e-4):
    """The errors must be those of the acceptance checks on the same windows."""
    with np.load(path) as f:
        names, saved_clip = list(f["names"]), f[f"step {step}, clip"]
        saved = {k: f[f"step {step}, real, {k}"] for k in data if f"step {step}, real, {k}" in f}
    # the checks used at most 4 windows of a clip, evenly spaced over its normal frames
    worst, n = 0, 0
    ends = {int(e): i for i, e in enumerate(index[:, -1])}
    for clip, length, at in zip(bank.clips, [c.start for c in bank.clips], bank.offset):
        rows = np.flatnonzero(saved_clip == names.index(clip.name)) if clip.name in names else []
        if len(rows):
            mine = window_index([length], [at], index.shape[1], step)
            mine = mine[np.unique(np.linspace(0, len(mine) - 1, 4).round().astype(int))]
            where = [ends[int(e)] for e in mine[:, -1]]
            for k, v in saved.items():
                worst = max(worst, np.abs(data[k][where, :, 0] - v[rows]).max())
            n += len(rows)
    print(f"step {step}: {n} windows, {len(saved)} errors ({', '.join(saved)}), largest difference to {path}: {worst:.2g}",
          flush=True)
    return n > 0 and worst < limit


def check_causal(model, frames, bank, cfg, step, batch, device, times=4):
    """Changes frame t+1 of a clip: no score until t may change, of any method and variant."""
    n = len(frames)
    index = window_index([n], [0], cfg["length"], step)

    def scores(x):
        return {v[:4]: v[4][0] for v in variants(measure(model, x, index, bank, cfg["n_ctx"], batch, device), index, [n], [0])}
    before, worst, still = scores(frames), 0, []
    for t1 in np.random.default_rng(0).choice(index[1:, -1], min(times, len(index) - 1), replace=False):
        x = frames.clone()
        x[t1] = 255 - x[t1]
        after = scores(x)
        for k in before:
            worst = max(worst, np.nanmax(np.abs(after[k][:t1] - before[k][:t1])))
            if after[k][t1] == before[k][t1] and k[2] == "mean":
                still.append(k)
    print(f"step {step}: {len(before)} variants, largest change of a score until t: {worst:.2g}; "
          f"variants that ignore frame t+1: {sorted(set(still)) or 'none'}", flush=True)
    return worst == 0 and not still


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--steps", type=int, nargs="+", default=[1, 2])
    p.add_argument("--clips", type=int, help="only a fixed random sample of the clips, for a trial")
    p.add_argument("--check", nargs="?", const="", help="test that the scores are causal and, with the errors of the acceptance "
                                                       "checks, compare them; stop at the first failure")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--runs", default="runs/frozen_dev")
    p.add_argument("--scores", default="scores/frozen_dev")
    a = p.parse_args()
    cfg, device = load_config(a.config), pick_device()
    paths = yaml.safe_load(Path("configs/paths.yaml").read_text())
    fit, dev = (sample_clips(s, a.clips) for s in split_dev([c for c in load_split(paths["annotations"], "train")
                                                             if is_consistent(c)]))
    folder, name = Path(a.runs) / cfg["model"], cfg["model"]
    start = time.time()

    def log(text):
        print(f"{(time.time() - start) / 60:6.1f} min  {text}", flush=True)
    normal = ColorBank(fit, paths["frames"], cfg["size"], normal_only=True, device=device)
    target = ColorBank(dev, paths["frames"], cfg["size"], normal_only=False, device=device)
    log(f"{len(normal.frames)} normal training frames, {len(target.frames)} development frames")
    model = load_frozen(cfg).to(device)
    model.add_untrained(SEEDS)
    model.to(device)
    for step in a.steps:
        span = (cfg["length"] - 1) * step
        long = normal.lengths > span
        train = window_index(normal.lengths[long], normal.offset[long], cfg["length"], step)
        picks = bank_picks(normal.lengths[long], normal.offset[long], train)
        windows = np.unique(picks[:, 0])

        def bank_part(first, last):
            use = (picks[:, 0] >= windows[first]) & (picks[:, 0] <= windows[last - 1])
            return build_bank(model, normal.frames, train, picks[use], a.batch, device)
        vectors = in_parts(folder, f"step{step}_bank", len(windows), PART, bank_part)["vectors"]
        bank = torch.from_numpy(vectors).to(device)
        log(f"step {step}: bank of {len(bank)} vectors from {len(windows)} windows")
        index = window_index(target.lengths, target.offset, cfg["length"], step)
        if a.check is not None:
            at = target.offset[0]
            if not check_causal(model, target.frames[at:at + 50], bank, cfg, step, a.batch, device):
                sys.exit("FAILED: a score is not causal")
        data = in_parts(folder, f"step{step}_errors", len(index), PART, lambda first, last: measure(
            model, target.frames, index[first:last], bank, cfg["n_ctx"], a.batch, device))
        log(f"step {step}: {len(index)} windows")
        if a.check and not check(data, index, target, a.check, step):
            sys.exit("FAILED: the errors are not those of the acceptance checks")
        for method, setting, pool, sm, scores in variants(data, index, target.lengths, target.offset):
            # the controls are not configurations to choose from
            where = Path(a.scores if method in ("surprise", "knn") else a.scores + "_controls")
            save_scores(where / f"{name}_step{step}_{method}_{setting}_{pool}_{sm}.npz",
                        {c.name: s for c, s in zip(target.clips, scores)},
                        {"config": a.config, "git": GIT_HASH, "step": step, "method": method, "setting": setting})
        log(f"step {step}: scores written")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
