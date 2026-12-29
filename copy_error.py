"""Usage: python copy_error.py [--steps 1 2 5 10]

Error of a copied earlier frame on the normal frames of the development clips, for several distances between frames."""
import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from tad.data.color import ColorBank
from tad.data.dota import is_consistent, load_split, normal_windows, split_dev
from tad.data.windows import training_index

SIZE, PATCH, LENGTH = 224, 14, 4        # LENGTH: three frames of context and the next one


def patches(frames, patch=PATCH):
    """(B, 3, H, W) uint8 -> (B, patches, pixels of a patch, 3), normalised for every patch and channel."""
    b, c, h, w = frames.shape
    x = (frames.float() / 255).view(b, c, h // patch, patch, w // patch, patch).permute(0, 2, 4, 3, 5, 1).flatten(3, 4).flatten(1, 2)
    return (x - x.mean(-2, keepdim=True)) / (x.var(-2, keepdim=True).sqrt() + 1e-6)


def errors(bank, index, batch=128):
    """(windows, 3): squared error of the last context frame and of the mean of the context, absolute error of the first."""
    out = []
    for i in range(0, len(index), batch):
        x = [patches(bank.frames[torch.as_tensor(index[i:i + batch, k])]) for k in range(index.shape[1])]
        copy, average = x[-2] - x[-1], torch.stack(x[:-1]).mean(0) - x[-1]
        out.append(torch.stack([copy.square().mean((1, 2, 3)), average.square().mean((1, 2, 3)), copy.abs().mean((1, 2, 3))], 1))
    return torch.cat(out).numpy()


def over_clips(values, clip, n=1000):
    """Mean over the windows of a clip, then over the clips, with a 95% bootstrap interval over the clips."""
    v = np.array([values[clip == c].mean() for c in np.unique(clip)])
    draws = v[np.random.default_rng(0).integers(0, len(v), (n, len(v)))].mean(1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return f"{v.mean():.2f} [{low:.2f}, {high:.2f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, nargs="+", default=[1, 2, 5, 10])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--out", default="results/dota/copy_error_dev.md")
    a = ap.parse_args()
    paths = yaml.safe_load(Path(a.paths).read_text())
    fit, dev = split_dev([c for c in load_split(paths["annotations"], "train") if is_consistent(c)])
    bank = ColorBank(dev, paths["frames"], SIZE, normal_only=True, workers=a.workers)
    index = {s: training_index(bank, LENGTH, [s]) for s in a.steps}
    found = {s: errors(bank, i) for s, i in index.items()}
    shared = set.intersection(*(set(i[:, -1]) for i in index.values()))

    normal, frames = sum(c.start for c in dev), sum(c.start for c in fit)
    lines = [f"Normal frames of the DoTA development split, {SIZE} x {SIZE} pixels, windows of {LENGTH} frames. Pixels normalised for every "
             f"{PATCH} x {PATCH} patch and channel, mean squared error; 1.00 is the error of a constant prediction, the mean of the patch, "
             "and 2.00 that of two unrelated patches. Mean over the windows of a clip, then over the clips, with 95% bootstrap intervals "
             "over the clips (n = 1000).", "", "## Windows and clips", "",
             f"| step | seconds predicted | fit windows | fit clips, of {len(fit)} | dev normal windows | dev clips, of {len(dev)} "
             "| dev normal frames without a score |", "|---:|---:|---:|---:|---:|---:|---:|"]
    for s in a.steps:
        n, d = ([len(normal_windows(c, LENGTH, step=s)) for c in part] for part in (fit, dev))
        lines.append(f"| {s} | {s / 10:.1f} | {sum(n):,} | {np.count_nonzero(n):,} | {sum(d):,} | {np.count_nonzero(d)} "
                     f"| {100 * (1 - sum(d) / normal):.1f}% |")
    for title, keep in (("All windows", None), ("The same predicted frames for every step", shared)):
        rows = {s: np.ones(len(i), bool) if keep is None else np.isin(i[:, -1], list(keep)) for s, i in index.items()}
        first = index[a.steps[0]][rows[a.steps[0]]]
        note = "" if keep is None else f" ({len(first):,} frames, {len(np.unique(bank.clip_of(first)))} clips)"
        lines += ["", f"## {title}{note}", "", "| step | copy of the last frame | mean of the context | copy, absolute error "
                  "| windows where the copy is worse than the constant |", "|---:|---:|---:|---:|---:|"]
        for s in a.steps:
            e, clip = found[s][rows[s]], bank.clip_of(index[s][rows[s]])
            lines.append(f"| {s} | " + " | ".join(over_clips(e[:, k], clip) for k in range(3)) + f" | {100 * (e[:, 0] > 1).mean():.0f}% |")
    Path(a.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
