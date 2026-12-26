"""Common format of the scores: one .npz per experiment, one array of num_frames values per clip."""
import json
import subprocess
from pathlib import Path

import numpy as np


def git_hash():
    out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                         cwd=Path(__file__).parent)
    return out.stdout.strip() or "unknown"


def save_scores(path, scores, info=None):
    """scores: {clip name: array}; info: how the scores were made (config, checkpoint, seed)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, __info__=json.dumps({"git": git_hash(), **(info or {})}),
                        **{k: np.asarray(v, np.float32) for k, v in scores.items()})


def load_scores(path, clips):
    """Arrays in the order of `clips`; a missing clip or a wrong length is an error."""
    with np.load(path) as f:
        missing = [c.name for c in clips if c.name not in f]
        if missing:
            raise ValueError(f"{path}: {len(missing)} clips have no scores, e.g. {missing[0]}")
        scores = [f[c.name].astype(float) for c in clips]
    for s, c in zip(scores, clips):
        if len(s) != c.num_frames:
            raise ValueError(f"{path}: {c.name} has {len(s)} scores for {c.num_frames} frames")
    return scores
