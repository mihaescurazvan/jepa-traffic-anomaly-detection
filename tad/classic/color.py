"""Change of the colour distribution between consecutive frames."""
import cv2
import numpy as np

from tad.classic.regions import GRID, cells

BINS = (8, 4, 4)  # hue, saturation, value


def histogram(hsv):
    h = cv2.calcHist([np.ascontiguousarray(hsv)], [0, 1, 2], None, BINS, [0, 180, 0, 256, 0, 256]).ravel()
    return h / h.sum()


def chi2(p, q):
    """Symmetric chi-square distance along the last axis, between 0 and 1."""
    return 0.5 * ((p - q) ** 2 / np.maximum(p + q, 1e-12)).sum(-1)


def bhattacharyya(p, q):
    """Hellinger form of the Bhattacharyya distance (as in OpenCV), between 0 and 1."""
    return np.sqrt(np.maximum(1 - np.sqrt(p * q).sum(-1), 0))


def deviation(change, history=5):
    """Change at t minus the mean change of the previous frames; NaN until the history is complete."""
    out = np.full_like(change, np.nan)
    for t in range(history + 1, len(change)):
        out[t] = change[t] - change[t - history:t].mean(axis=0)
    return out


def color_signals(frames, grid=GRID, history=5):
    """{name: (T, regions)}: change, and its deviation (_dev); the frame signals use one histogram for the whole image."""
    hsv = [cv2.cvtColor(f, cv2.COLOR_BGR2HSV) for f in frames]
    whole = np.stack([histogram(f)[None] for f in hsv])
    local = np.stack([[histogram(c) for c in cells(f, grid)] for f in hsv])
    out = {}
    for name, distance in (("chi2", chi2), ("bhatt", bhattacharyya)):
        for part, h in (("frame", whole), ("grid", local)):
            change = np.full(h.shape[:2], np.nan)
            change[1:] = distance(h[1:], h[:-1])
            out[f"color_{name}_{part}"] = change
            out[f"color_{name}_{part}_dev"] = deviation(change, history)
    return out
