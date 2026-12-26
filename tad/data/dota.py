"""Index of the DoTA clips: labels, splits and normal frames."""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Clip:
    name: str
    num_frames: int
    start: int      # first anomalous frame
    end: int        # first frame after the anomaly
    category: str
    ego: bool       # the ego vehicle is involved
    source: str     # source video, shared by several clips

    @property
    def labels(self):
        t = np.arange(self.num_frames)
        return ((t >= self.start) & (t < self.end)).astype(np.int8)


def load_split(root, split):
    """Clips of the official split ('train' or 'val'), sorted by name."""
    meta = json.loads((Path(root) / f"metadata_{split}.json").read_text())
    clips = []
    for name, m in sorted(meta.items()):
        category = m["anomaly_class"]
        clips.append(Clip(name, m["num_frames"], m["anomaly_start"], m["anomaly_end"],
                          category.split(":")[-1].strip(), category.startswith("ego"), name.rsplit("_", 1)[0]))
    return clips


def is_consistent(clip):
    return 0 <= clip.start < clip.end <= clip.num_frames


def split_dev(train, fraction=0.1, seed=0):
    """Split the training clips into (fit, dev) by source video, so that no video is in both."""
    order = sorted({c.source for c in train}, key=lambda s: hashlib.md5(f"{seed}:{s}".encode()).hexdigest())
    counts = {}
    for c in train:
        counts[c.source] = counts.get(c.source, 0) + 1
    dev, n = set(), 0
    for source in order:
        # a source is skipped if it would make the dev set much larger than requested
        if n + counts[source] <= fraction * len(train):
            dev.add(source)
            n += counts[source]
    return [c for c in train if c.source not in dev], [c for c in train if c.source in dev]


def sample_clips(clips, n=None, seed=0):
    """n clips in a fixed random order, the same for every method; all clips without n."""
    if not n:
        return clips
    keep = sorted(clips, key=lambda c: hashlib.md5(f"{seed}:{c.name}".encode()).hexdigest())[:n]
    return sorted(keep, key=lambda c: c.name)


def normal_windows(clip, length, stride=1, step=1):
    """First frames of the windows that end before the anomaly: the only training data allowed."""
    span = (length - 1) * step + 1
    return range(0, max(clip.start - span + 1, 0), stride)
