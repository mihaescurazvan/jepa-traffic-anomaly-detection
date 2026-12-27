"""Cosine distance to the nearest normal windows, for each region, on the features of a frozen encoder."""
import numpy as np
import torch
import torch.nn.functional as F

from tad.classic.descriptors import REGIONS
from tad.reconstruction import region_means

R = REGIONS[0] * REGIONS[1]


def region_vectors(tokens, tubelets):
    """(B, N, D) tokens of whole windows -> (B, regions, D): mean over the time and over the tokens of a region."""
    b, n, d = tokens.shape
    side = round((n // tubelets) ** 0.5)
    maps = tokens.view(b, tubelets, side, side, d).mean(1)
    return region_means(maps.permute(0, 3, 1, 2))[..., 1:].transpose(1, 2)


def bank_picks(lengths, offset, index, per_clip=10, vectors=100_000, seed=0):
    """(window, region) of the bank: at most per_clip random windows of every clip, then a random sample of regions."""
    rng = np.random.default_rng(seed)
    clip = np.searchsorted(offset, index[:, 0], side="right") - 1
    windows = np.concatenate([rng.permutation(np.flatnonzero(clip == c))[:per_clip] for c in np.unique(clip)])
    chosen = np.sort(rng.permutation(len(windows) * R)[:vectors])
    return np.stack([np.sort(windows)[chosen // R], chosen % R], 1)


def nearest(vectors, bank, k=5):
    """(B, regions, D), (M, D) with norm 1 -> (B, regions, k) cosine distances to the nearest vectors, sorted."""
    similarity = F.normalize(vectors.flatten(0, 1), dim=-1) @ bank.T
    return (1 - similarity.topk(k, dim=-1).values).view(*vectors.shape[:2], k)
