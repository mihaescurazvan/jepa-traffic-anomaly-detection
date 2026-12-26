"""Scores that never look at the image. They measure how much of a result the position in the clip explains."""
import numpy as np


def random_score(clips, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.random(c.num_frames) for c in clips]


def frame_index(clips):
    return [np.arange(c.num_frames, dtype=float) for c in clips]


def middle(clips):
    return [-np.abs(np.arange(c.num_frames) / c.num_frames - 0.5) for c in clips]


def anomaly_frequency(clips, train, smooth=5):
    """How often frame t is anomalous in the training clips, smoothed over a few frames."""
    longest = max(c.num_frames for c in [*clips, *train])
    positive, total = np.zeros(longest), np.zeros(longest)
    for c in train:
        total[:c.num_frames] += 1
        positive[c.start:c.end] += 1
    f = np.convolve(positive / np.maximum(total, 1), np.ones(smooth) / smooth, "same")
    return [f[:c.num_frames] for c in clips]


def position_baselines(clips, train, seed=0):
    return {"random": random_score(clips, seed), "frame_index": frame_index(clips),
            "anomaly_frequency": anomaly_frequency(clips, train), "middle": middle(clips)}
