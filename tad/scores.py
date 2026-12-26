"""Common format of the scores: one .npz per experiment, one array of num_frames values per clip."""
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def git_hash(root=ROOT):
    """Current commit, with -dirty for uncommitted changes. A copy without the repository has only the file .git_hash."""
    if (root / ".git_hash").exists():
        return (root / ".git_hash").read_text().strip()
    try:
        out = subprocess.run(["git", "describe", "--always", "--dirty", "--exclude=*"], capture_output=True, text=True,
                             cwd=root)
    except FileNotFoundError:
        return "unknown"
    return out.stdout.strip() or "unknown"


# read at import: a later change of the files must not change the hash of a running script
GIT_HASH = git_hash()


def save_scores(path, scores, info=None):
    """scores: {clip name: array}; info: how the scores were made (config, checkpoint, seed)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, __info__=json.dumps({"git": GIT_HASH, **(info or {})}),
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
