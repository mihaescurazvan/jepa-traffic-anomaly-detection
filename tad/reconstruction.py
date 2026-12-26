"""From the pixel errors of overlapping windows to one score per frame."""
import numpy as np
import torch

from tad.classic.descriptors import REGIONS

POOLS = ("mean", "max", "top3")
SMOOTH = {"s1": 1, "s5": 5}
VARIANTS = [f"{p}_{s}" for p in POOLS for s in SMOOTH]  # causal
MAIN = "mean_s1"                                       # chooses the training step
SECONDARY = ("noncausal", "official")                  # mean over all windows; separate windows of the DoTA code


def region_means(error):
    """(B, T, H, W) -> (B, T, 1 + regions): mean of the frame, then of every region of the grid."""
    def average(n, parts):
        row = torch.arange(n, device=error.device) * parts // n
        w = (row == torch.arange(parts, device=error.device)[:, None]).float()
        return w / w.sum(1, keepdim=True)
    h, w = error.shape[-2:]
    regions = average(h, REGIONS[0]) @ error @ average(w, REGIONS[1]).T
    return torch.cat([error.mean((2, 3))[..., None], regions.flatten(2)], -1)


def window_errors(model, bank, index, squared_error, batch=64):
    """(windows, length, 1 + regions) errors of the windows given by their positions in the bank."""
    model.eval()
    return np.concatenate([region_means(squared_error(model, bank.batch(index[i:i + batch]))).cpu().numpy()
                           for i in range(0, len(index), batch)])


def causal_errors(index, errors):
    """(frames, 1 + regions): error of the last frame of the window that ends at the frame.

    NaN for the first frames of a clip, which have no complete window."""
    out = np.full((index.max() + 1, errors.shape[-1]), np.nan)
    out[index[:, -1]] = errors[:, -1]
    return out


def mean_errors(index, errors, use=None):
    """(frames, 1 + regions): mean over all windows that contain the frame. Not causal: they hold later frames."""
    use = np.ones(index.shape, bool) if use is None else use
    n = index.max() + 1
    count = np.bincount(index[use], minlength=n)
    if not count.all():
        raise ValueError("a frame is in no window")
    total = np.zeros((n, errors.shape[-1]))
    np.add.at(total, index[use], errors[use])
    return total / count[:, None]


def smooth(s, n):
    """Mean of the last n frames that have a score."""
    ok = np.isfinite(s)
    total, count = (np.cumsum(np.r_[np.zeros(n), x]) for x in (np.where(ok, s, 0), ok))
    count = count[n:] - count[:-n]
    return np.where(count > 0, (total[n:] - total[:-n]) / np.maximum(count, 1), np.nan)


def clip_scores(bank, errors, variant):
    """{clip: score per frame} for one way to pool the regions and to smooth over time."""
    pool, sm = variant.split("_")
    regions = np.sort(errors[:, 1:], 1)
    s = {"mean": errors[:, 0], "max": regions[:, -1], "top3": regions[:, -3:].mean(1)}[pool]
    return {c.name: smooth(s[at:at + n], SMOOTH[sm]) for c, n, at in zip(bank.clips, bank.lengths, bank.offset)}
