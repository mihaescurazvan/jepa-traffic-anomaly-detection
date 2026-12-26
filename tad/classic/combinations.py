"""Sparse combination learning (Lu, Shi and Jia, 2013) on 3D gradients, adapted to a moving camera."""
import cv2
import numpy as np
from sklearn.cluster import KMeans

# rows, columns of the resized frames: for 16:9 videos, and as in the paper
SCALES = {"wide": ((20, 40), (40, 70), (90, 160)), "paper": ((20, 20), (30, 40), (120, 160))}
CELL, LENGTH = 10, 5  # a cube has 10x10 pixels in 5 frames
STATIC = 1.0  # cubes with a smaller mean change (gray levels per frame) are background and never abnormal


def cube_counts(scales):
    """Cubes per scale: 8, 28 and 144, or 4, 12 and 192."""
    return [h // CELL * (w // CELL) for h, w in SCALES[scales]]


def cube_weights(scales):
    """The weights 2^(n-i) of the frame score in the paper."""
    return np.repeat([4.0, 2.0, 1.0], cube_counts(scales))


def align(frames, homographies):
    """The frames in the coordinates of the last one, and the pixels that all of them cover.

    homographies[k] maps frame k to frame k + 1; None means that it could not be estimated."""
    if any(h is None for h in homographies):
        return None, None
    size, out = frames[-1].shape[::-1], [frames[-1]]
    inside, total = np.ones(frames[-1].shape, np.float32), np.eye(3)
    for f, h in zip(frames[-2::-1], homographies[::-1]):
        total = total @ h
        out.append(cv2.warpPerspective(f, total, size, borderMode=cv2.BORDER_REPLICATE))
        inside = np.minimum(inside, cv2.warpPerspective(np.ones(f.shape, np.float32), total, size))
    return out[::-1], inside


def cube_gradients(frames, inside=None, scales="wide", kind="3d"):
    """(features, motion), one array per scale. 3d: x, y and t gradients (1500 values), as in the paper of Lu et al.;
    temporal: size of the t gradient (500 values), the length given by Ionescu et al. (2017) for the same method.
    motion is the mean size of the t gradient. Cubes with uncovered pixels are NaN."""
    out, motion = [], []
    for h, w in SCALES[scales]:
        v = np.stack([cv2.resize(f.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) for f in frames])
        gt, gy, gx = np.gradient(v)
        g = np.stack([gx, gy, gt])  # (3, T, h, w)
        g = g.reshape(3, LENGTH, h // CELL, CELL, w // CELL, CELL).transpose(2, 4, 0, 1, 3, 5)
        g = g.reshape(h // CELL * (w // CELL), -1)
        temporal = np.abs(g[:, 1000:])
        size = temporal.mean(1)
        g = g if kind == "3d" else temporal
        if inside is not None:
            m = cv2.resize(inside, (w, h), interpolation=cv2.INTER_AREA)
            m = m.reshape(h // CELL, CELL, w // CELL, CELL).min((1, 3)).ravel()
            g[m < 0.99], size[m < 0.99] = np.nan, np.nan
        out.append(g)
        motion.append(size)
    return out, motion


def projection_error(x, basis):
    """Squared distance to a subspace with an orthonormal basis."""
    return np.maximum((x ** 2).sum(1) - ((x @ basis) ** 2).sum(1), 0)


def subspace(x, s):
    """The s-dimensional subspace with the smallest total error: closed form of the paper's gradient steps."""
    return np.linalg.eigh(x.T @ x)[1][:, -s:]


class Combinations:
    """Normal data as a union of subspaces. Each pass fits one of them to as many uncovered samples as possible.

    x has rows of norm at most 1 and `limit` is the allowed squared error. A subspace must cover samples of several
    source clips; learning stops when `coverage` of the samples or `most` subspaces are reached."""

    def __init__(self, limit, s=10, most=200, coverage=0.99, min_clips=10):
        self.limit, self.s, self.most, self.coverage, self.min_clips = limit, s, most, coverage, min_clips

    def fit(self, x, clip, seed=0):
        rng, n = np.random.default_rng(seed), len(x)
        everything, self.bases, self.covered, failed = x, [], 0, 0
        while n - self.covered > (1 - self.coverage) * n and len(self.bases) < self.most and failed < 3:
            start = x[rng.permutation(len(x))[:5000]]
            if len(start) < self.s:
                break
            centers = KMeans(self.s, n_init=1, random_state=int(rng.integers(2 ** 31))).fit(start).cluster_centers_
            q = np.linalg.qr(centers.T)[0]
            g = projection_error(x, q) < self.limit
            if g.sum() < self.s:  # no sample is close enough yet: start from the nearest ones
                g = np.zeros(len(x), bool)
                g[np.argsort(projection_error(x, q))[:max(self.s, len(x) // 100)]] = True
            for _ in range(50):
                q = subspace(x[g], self.s)
                new = projection_error(x, q) < self.limit
                if (new == g).all() or not new.any():
                    break
                g = new
            g = projection_error(x, q) < self.limit
            if len(np.unique(clip[g])) < self.min_clips:
                failed += 1
                continue
            failed = 0
            self.bases.append(q)
            self.covered += int(g.sum())
            x, clip = x[~g], clip[~g]
        self.covered /= n
        if not self.bases:  # the limit is too strict for these data: one subspace for all samples
            self.bases = [subspace(everything, self.s)]
        return self

    def score(self, x):
        """Squared distance to the nearest subspace."""
        k = len(self.bases)
        energy = ((x @ np.concatenate(self.bases, axis=1)) ** 2).reshape(len(x), k, self.s).sum(2)
        return np.maximum((x ** 2).sum(1) - energy.max(1), 0)
