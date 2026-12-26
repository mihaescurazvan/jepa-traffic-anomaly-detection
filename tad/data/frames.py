"""Frames of a clip, from any folder of images."""
from pathlib import Path

import cv2
import numpy as np

SUFFIXES = {".jpg", ".jpeg", ".png"}


def load_frames(folder, num_frames=None):
    """BGR frames (T, H, W, 3) in the order of the file names; only the first num_frames, if given.

    Some training clips of DoTA have images after the last annotated frame."""
    files = sorted(f for f in Path(folder).iterdir() if f.suffix.lower() in SUFFIXES)[:num_frames]
    if not files or (num_frames and len(files) < num_frames):
        raise ValueError(f"{folder}: {len(files)} images, expected {num_frames or 'at least 1'}")
    frames = [cv2.imread(str(f)) for f in files]
    if any(f is None for f in frames):
        raise ValueError(f"{folder}: unreadable image")
    return np.stack(frames)
