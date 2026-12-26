"""Bayesian surprise (Itti and Baldi, 2005) on simple channels: how much a frame changes the beliefs about each cell."""
import cv2
import numpy as np
from scipy.special import digamma, gammaln

from tad.classic.descriptors import cell_index, gradient
from tad.classic.motion import optical_flow, pixel_grid, residual_flow

CELLS = (16, 28)  # about 16x16 pixels
CHANNELS = ["intensity", "red", "green", "blue", "yellow", "edge_0", "edge_45", "edge_90", "edge_135", "change",
            "right", "down", "left", "up"]


def cell_means(values, index, n):
    """(n, channels) from (channels, H, W); a cell with less than 10% valid pixels is NaN."""
    out, total = np.empty((n, len(values))), np.bincount(index, minlength=n)
    for i, v in enumerate(values):
        v = v.ravel()
        ok = np.isfinite(v)
        count = np.bincount(index[ok], minlength=n)
        out[:, i] = np.where(count >= 0.1 * total, np.bincount(index[ok], v[ok], n) / np.maximum(count, 1), np.nan)
    return out


def channels(previous, current, h=None):
    """(cells, 14) nonnegative features. With a homography, change and motion are measured after alignment."""
    b, g, r = np.moveaxis(current.astype(np.float32), -1, 0)
    a, c = (cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in (previous, current))
    rg, by = r - g, b - (r + g) / 2
    dx, dy = gradient(c)
    d = np.sqrt(0.5)
    edges = [np.abs(dx), np.abs(d * (dx + dy)), np.abs(dy), np.abs(d * (dy - dx))]
    if h is None:
        change, flow = np.abs(c.astype(np.float32) - a), optical_flow(a, c)
    else:
        moved = cv2.warpPerspective(a, h, a.shape[::-1], borderMode=cv2.BORDER_REPLICATE)
        inside = cv2.warpPerspective(np.full_like(a, 255), h, a.shape[::-1])
        change = np.where(inside == 255, np.abs(c.astype(np.float32) - moved), np.nan)
        flow = residual_flow(a, c, h)
    u, v = flow[..., 0], flow[..., 1]
    maps = [c.astype(np.float32), np.maximum(rg, 0), np.maximum(-rg, 0), np.maximum(by, 0), np.maximum(-by, 0), *edges,
            change, np.maximum(u, 0), np.maximum(v, 0), np.maximum(-u, 0), np.maximum(-v, 0)]
    return cell_means(maps, cell_index(c.shape, CELLS).ravel(), CELLS[0] * CELLS[1])


def cell_source(h, shape):
    """Where the content of each cell was in the previous frame (cells, 2), in units of cells: x, y."""
    size = np.array([shape[1] / CELLS[1], shape[0] / CELLS[0]], np.float32)
    center = (pixel_grid(CELLS) + 0.5) * size - 0.5
    source = cv2.perspectiveTransform(center.reshape(1, -1, 2), np.linalg.inv(h))[0]
    return (source + 0.5) / size - 0.5


def gamma_kl(a1, b1, a0, b0):
    """KL divergence between Gamma(a1, b1) and Gamma(a0, b0), shape and rate, in nats."""
    return (a1 - a0) * digamma(a1) - gammaln(a1) + gammaln(a0) + a0 * np.log(b1 / b0) + a1 * (b0 - b1) / b1


def surprise(x, rate, decay, sources=None):
    """{score: (T, cells)} of a clip, summed over the channels. x: (T, cells, channels), scaled to counts.

    Every cell and channel is a Poisson process with a Gamma belief about its rate. Old evidence fades by `decay`.
    The beliefs start at the first frame of the clip, and at `rate`, the mean of normal driving, where it has no
    value: starting everywhere at `rate` makes the beginning of every clip surprising. With `sources` (T, cells, 2)
    the beliefs move with the scene; cells that enter the image take over the beliefs of the nearest cell.
    shannon and error use the same beliefs, for comparison."""
    strength = 1 / (1 - decay)
    a, b = np.where(np.isfinite(x[0]), x[0], rate) * strength + 1e-3, np.full_like(rate, strength)
    out = {k: np.full(x.shape[:2], np.nan) for k in ("bayes", "shannon", "error")}
    for t, now in enumerate(x):
        if sources is not None and np.isfinite(sources[t]).all():
            m = sources[t].reshape(*CELLS, 2).astype(np.float32)
            beliefs = np.concatenate([a, b], 1).reshape(*CELLS, -1).astype(np.float32)
            moved = np.concatenate([cv2.remap(beliefs[..., i:i + 4], m, None, cv2.INTER_LINEAR,
                                              borderMode=cv2.BORDER_REPLICATE)
                                    .reshape(*CELLS, -1) for i in range(0, beliefs.shape[-1], 4)], -1)
            moved = moved.reshape(len(a), -1).astype(float)
            a, b = moved[:, :a.shape[1]], moved[:, a.shape[1]:]
        ok = np.isfinite(now).all(1)
        # never less certain about an empty channel than the Jeffreys prior of a Poisson rate, Gamma(1/2, 0); otherwise
        # a trace of a colour that was absent gives an unbounded surprise
        a0, b0, v = np.maximum(decay * a[ok], 0.5), decay * b[ok], now[ok]
        a1, b1 = a0 + v, b0 + 1
        out["bayes"][t, ok] = gamma_kl(a1, b1, a0, b0).sum(1)
        out["shannon"][t, ok] = -(gammaln(a0 + v) - gammaln(a0) - gammaln(v + 1) + a0 * np.log(b0 / b1)
                                  - v * np.log(b1)).sum(1)
        out["error"][t, ok] = ((v - a0 / b0) ** 2).sum(1)
        a[ok], b[ok] = a1, b1
    return out
