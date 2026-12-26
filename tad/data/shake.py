"""Simulated camera motion: a window that moves inside the frames of a fixed camera, with motions measured on DoTA."""
import hashlib

import cv2
import numpy as np

LEVELS = ("low", "medium", "high")
WINDOW = 0.8     # side of the window, share of the frame
MIN_RUN = 10     # shortest run of measured frames that is used
CONTROL = 0.25   # pixels; the still window is also between pixels, so it is interpolated like the moving ones


def runs(motion):
    """Longest run of frames with a measured motion; motion: (T, 3) with dx, dy and the mean displacement."""
    ok = np.r_[False, np.isfinite(motion).all(1), False]
    edges = np.flatnonzero(ok[1:] != ok[:-1]).reshape(-1, 2)
    if not len(edges):
        return motion[:0]
    a, b = edges[np.argmax(edges[:, 1] - edges[:, 0])]
    return motion[a:b]


def thirds(motions):
    """{level: (speed, [(T, 2)], largest step)}: clips in three groups by their median displacement.

    The displacement is the mean over the pixels, in % of the width, so it also counts rotation and forward motion.
    The speed is the median of the group, the largest step its 99.9th percentile over the frames."""
    kept = [r for r in (runs(motions[k]) for k in sorted(motions)) if len(r) >= MIN_RUN]
    speed = np.array([np.median(r[:, 2]) for r in kept])
    groups = np.array_split(np.argsort(speed, kind="stable"), len(LEVELS))
    return {level: (float(np.median(speed[g])), [kept[i][:, :2] for i in g],
                    float(np.percentile(np.concatenate([kept[i][:, 2] for i in g]), 99.9)))
            for level, g in zip(LEVELS, groups)}


def velocity(group, num_frames, key):
    """(num_frames - 1, 2) steps in % of the width: random runs of one group, joined and scaled to its speed.

    `key` names the clip and the repetition; the labels are not an argument, so the motion cannot depend on them."""
    target, pool, largest = group
    rng = np.random.default_rng(int(hashlib.md5(key.encode()).hexdigest()[:16], 16))
    parts, n = [], 0
    while n < num_frames - 1:
        parts.append(pool[rng.integers(len(pool))])
        n += len(parts[-1])
    v = np.concatenate(parts)[:num_frames - 1]
    v = v * target / np.median(np.linalg.norm(v, axis=1))
    return v * np.minimum(1, largest / np.maximum(np.linalg.norm(v, axis=1), 1e-9))[:, None]


def reflect(x, limit):
    """Path folded back at -limit and +limit; every step keeps its length, unless it crosses the limit."""
    return limit - np.abs((x + limit) % (4 * limit) - 2 * limit)


def window_path(steps, shape):
    """Top left corner (x, y) of the window in every frame, in pixels; it starts in the centre."""
    h, w = shape
    limit = np.array([w - round(WINDOW * w), h - round(WINDOW * h)]) / 2 - 0.5
    path = np.r_[np.zeros((1, 2)), np.cumsum(steps * w / 100, axis=0)]
    return limit + 0.5 + reflect(path, limit)


def still_path(num_frames, shape):
    h, w = shape
    corner = np.array([w - round(WINDOW * w), h - round(WINDOW * h)]) // 2 + CONTROL
    return np.repeat(corner[None], num_frames, 0)


def whole_pixels(path):
    """The same path without fractions of a pixel: crop then copies the image and nothing is interpolated."""
    return np.round(path)


def crop(image, corner, interpolation=cv2.INTER_LANCZOS4):
    """The window with the given top left corner, moved by fractions of a pixel."""
    h, w = image.shape[:2]
    m = np.float64([[1, 0, corner[0]], [0, 1, corner[1]]])
    return cv2.warpAffine(image, m, (round(WINDOW * w), round(WINDOW * h)), flags=interpolation | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REFLECT_101)
