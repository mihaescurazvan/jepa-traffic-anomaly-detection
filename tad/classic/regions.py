"""Statistics on a fixed grid of image regions."""
import numpy as np

GRID = (4, 4)  # rows, columns


def cells(image, grid=GRID):
    """The regions of an image, row by row."""
    return [c for row in np.array_split(image, grid[0]) for c in np.array_split(row, grid[1], axis=1)]


def region_mean(values, grid=GRID):
    """Mean per region; NaN pixels are ignored, a region with less than 10% valid pixels is NaN."""
    return np.array([np.nanmean(c) if np.isfinite(c).mean() >= 0.1 else np.nan for c in cells(values, grid)])


def region_p95(values, grid=GRID):
    return np.array([np.nanpercentile(c, 95) if np.isfinite(c).mean() >= 0.1 else np.nan for c in cells(values, grid)])


def over_regions(scores, how):
    """(T, regions) to one score per frame; a frame without any valid region stays NaN."""
    out = np.full(len(scores), np.nan)
    ok = np.isfinite(scores).any(axis=1)
    out[ok] = {"mean": np.nanmean, "max": np.nanmax}[how](scores[ok], axis=1)
    return out
