"""Motion scores without training. The score of frame t uses only the frames up to t."""
import cv2
import numpy as np

from tad.classic.regions import GRID, region_mean, region_p95

FLOW = dict(pyr_scale=0.5, levels=5, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
MIN_INLIERS = 20


def optical_flow(a, b):
    """Dense Farneback flow: the pixel x of a moves to x + flow(x) in b."""
    return cv2.calcOpticalFlowFarneback(a, b, None, **FLOW)


def pixel_grid(shape):
    return np.stack(np.meshgrid(np.arange(shape[1]), np.arange(shape[0])), -1).astype(np.float32)


def camera_motion(a, b, threshold=2.0):
    """(homography from a to b, share of inliers), from tracked corners and RANSAC; (None, share) if unreliable."""
    p = cv2.goodFeaturesToTrack(a, maxCorners=600, qualityLevel=0.01, minDistance=8)
    if p is None or len(p) < MIN_INLIERS:
        return None, 0.0
    lk = dict(winSize=(21, 21), maxLevel=4)
    q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, **lk)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **lk)
    # a point is kept only if tracking it back returns to the start
    good = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.linalg.norm((back - p).reshape(-1, 2), axis=1) < 1)
    if good.sum() < MIN_INLIERS:
        return None, 0.0
    h, inliers = cv2.findHomography(p[good], q[good], cv2.RANSAC, threshold)
    share = 0.0 if h is None else float(inliers.mean())
    if h is None or inliers.sum() < MIN_INLIERS:
        return None, share
    return h, share


def camera_displacement(h, shape):
    """How far the homography moves each pixel (H, W, 2)."""
    x = pixel_grid(shape)
    return cv2.perspectiveTransform(x.reshape(1, -1, 2), h).reshape(x.shape) - x


def residual_flow(a, b, h):
    """Flow left after b is aligned with a, as in improved trajectories; NaN where b does not cover a."""
    size = a.shape[::-1]
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    aligned = cv2.warpPerspective(b, h, size, flags=flags, borderMode=cv2.BORDER_REPLICATE)
    inside = cv2.warpPerspective(np.full_like(b, 255), h, size, flags=flags)
    # the border is widened by the window of the flow
    inside = cv2.erode(inside, np.ones((15, 15), np.uint8), borderType=cv2.BORDER_REPLICATE)
    flow = optical_flow(a, aligned)
    flow[inside < 255] = np.nan
    return flow


def predict_with_flow(before, last):
    """Next frame if every pixel keeps its motion: x shows what was at x + flow(last -> before) in the last frame."""
    m = pixel_grid(last.shape) + optical_flow(last, before)
    return cv2.remap(last, m, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def motion_signals(frames, grid=GRID):
    """{name: (T, regions)}; global_motion has one value per frame, inliers is a diagnostic and not a score."""
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    n, r = len(gray), grid[0] * grid[1]
    out = {k: np.full((n, r), np.nan) for k in ("frame_diff", "flow", "flow_p95", "residual", "residual_p95",
                                                "flow_prediction")}
    out |= {k: np.full((n, 1), np.nan) for k in ("global_motion", "inliers")}
    for t in range(1, n):
        a, b = gray[t - 1], gray[t]
        out["frame_diff"][t] = region_mean(cv2.absdiff(a, b).astype(float), grid)
        size = np.linalg.norm(optical_flow(a, b), axis=-1)
        out["flow"][t], out["flow_p95"][t] = region_mean(size, grid), region_p95(size, grid)
        h, out["inliers"][t] = camera_motion(a, b)
        # without a reliable homography the frame has no score; a zero would mean "no motion"
        if h is not None:
            out["global_motion"][t] = np.linalg.norm(camera_displacement(h, a.shape), axis=-1).mean()
            size = np.linalg.norm(residual_flow(a, b, h), axis=-1)
            out["residual"][t], out["residual_p95"][t] = region_mean(size, grid), region_p95(size, grid)
        if t >= 2:
            error = cv2.absdiff(predict_with_flow(gray[t - 2], a), b)
            out["flow_prediction"][t] = region_mean(error.astype(float), grid)
    return out
