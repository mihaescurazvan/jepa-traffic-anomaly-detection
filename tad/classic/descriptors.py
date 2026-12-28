"""HOG, HOF and MBH on a fixed grid: one vector per region of 2x2 cells."""
import cv2
import numpy as np

from tad.classic.motion import camera_motion, optical_flow, residual_flow

CELLS = (8, 16)  # rows, columns
REGIONS = (CELLS[0] // 2, CELLS[1] // 2)
BINS = 9
SIZES = {"hog": 36, "hof": 36, "hof_res": 36, "mbh": 72}  # 2x2 cells x 9 orientations, twice for MBH
COMBINED = ("hog", "hof_res", "mbh")
PIXELS = 6  # side of a region in the reduced frame, for the comparison with raw pixels


def gradient(channel):
    """Centred [-1, 0, 1] derivatives without smoothing."""
    kernel = np.array([[-1, 0, 1]], np.float32)
    f = channel.astype(np.float32)
    return (cv2.filter2D(f, -1, kernel, borderType=cv2.BORDER_REPLICATE),
            cv2.filter2D(f, -1, kernel.T, borderType=cv2.BORDER_REPLICATE))


def cell_index(shape, cells=CELLS):
    """Cell number of every pixel, row by row."""
    r = np.arange(shape[0]) * cells[0] // shape[0]
    c = np.arange(shape[1]) * cells[1] // shape[1]
    return r[:, None] * cells[1] + c[None]


def orientation_histograms(dx, dy, signed):
    """(cells, bins): mean magnitude per pixel, with linear votes between neighbouring orientations.

    NaN pixels do not vote; a cell with less than 10% valid pixels is NaN."""
    period = 2 * np.pi if signed else np.pi
    valid = np.isfinite(dx) & np.isfinite(dy)
    cell = cell_index(dx.shape)[valid]
    x, y = dx[valid], dy[valid]
    magnitude = np.hypot(x, y)
    position = (np.arctan2(y, x) % period) / period * BINS
    low = np.floor(position).astype(int)
    share = position - low
    n = CELLS[0] * CELLS[1]
    h = (np.bincount(cell * BINS + low % BINS, magnitude * (1 - share), n * BINS)
         + np.bincount(cell * BINS + (low + 1) % BINS, magnitude * share, n * BINS)).reshape(n, BINS)
    pixels, total = np.bincount(cell, minlength=n), np.bincount(cell_index(dx.shape).ravel(), minlength=n)
    h /= np.maximum(pixels, 1)[:, None]
    h[pixels < 0.1 * total] = np.nan
    return h


def to_regions(h):
    """(cells, d) to (regions, 4 d): the four cells of a region side by side."""
    d = h.shape[1]
    h = h.reshape(REGIONS[0], 2, REGIONS[1], 2, d).transpose(0, 2, 1, 3, 4)
    return h.reshape(REGIONS[0] * REGIONS[1], 4 * d)


def hog(image):
    """The gradient of a pixel comes from the colour channel where it is largest."""
    g = np.stack([gradient(image[..., c]) for c in range(3)])  # (3, 2, H, W)
    best = (g ** 2).sum(1).argmax(0)
    dx, dy = np.take_along_axis(g, best[None, None], 0)[0]
    return to_regions(orientation_histograms(dx, dy, signed=False))


def hof(flow):
    return to_regions(orientation_histograms(flow[..., 0], flow[..., 1], signed=True))


def mbh(flow):
    return np.concatenate([to_regions(orientation_histograms(*gradient(flow[..., k]), signed=False))
                           for k in range(2)], axis=1)


def describe(previous, current):
    """{name: (regions, d)} of the current frame, without block normalisation. hof_res is NaN without a homography."""
    a, b = (cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in (previous, current))
    flow = optical_flow(a, b)
    h, _ = camera_motion(a, b)
    n = REGIONS[0] * REGIONS[1]
    return {"hog": hog(current), "hof": hof(flow), "mbh": mbh(flow),
            "hof_res": np.full((n, SIZES["hof_res"]), np.nan) if h is None else hof(residual_flow(a, b, h))}


def pixels(previous, current):
    """(regions, 72): 6x6 gray pixels per region of both frames, after a reduction to 24x48."""
    small = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (REGIONS[1] * PIXELS, REGIONS[0] * PIXELS), interpolation=cv2.INTER_AREA)
             for f in (previous, current)]
    blocks = np.stack(small).reshape(2, REGIONS[0], PIXELS, REGIONS[1], PIXELS)
    return blocks.transpose(1, 3, 0, 2, 4).reshape(REGIONS[0] * REGIONS[1], -1).astype(float)


def l2_hys(v, eps, clip=0.2):
    """L2 norm, clipping, L2 norm again. eps keeps almost empty regions close to zero instead of amplifying noise."""
    v = v / np.sqrt((v ** 2).sum(-1, keepdims=True) + eps ** 2)
    v = np.minimum(v, clip)
    return v / np.sqrt((v ** 2).sum(-1, keepdims=True) + 1e-6)
