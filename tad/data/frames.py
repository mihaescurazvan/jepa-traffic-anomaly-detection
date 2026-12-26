"""Frames of a clip, from any folder of images."""
from pathlib import Path

import cv2
import numpy as np

from tad.data.dota import Clip

SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def image_files(folder):
    return sorted(f for f in Path(folder).iterdir() if f.suffix.lower() in SUFFIXES and not f.name.startswith("."))


def clip_folder(root, name):
    """<root>/<name>/images as in DoTA, or <root>/<name>."""
    folder = Path(root) / name
    return folder / "images" if (folder / "images").is_dir() else folder


def folder_clips(path):
    """(root, clips) of a folder of images, or of a folder with one subfolder of images per clip.

    Nothing is known about the content, so the whole clip counts as normal; it is used only as such for training."""
    path = Path(path).resolve()
    if image_files(path):
        root, names = path.parent, [path.name]
    else:
        root = path
        names = [d.name for d in sorted(path.iterdir()) if d.is_dir() and image_files(clip_folder(path, d.name))]
    if not names:
        raise ValueError(f"{path}: no images")
    sizes = [len(image_files(clip_folder(root, n))) for n in names]
    return root, [Clip(n, k, k, k, "", False, n) for n, k in zip(names, sizes)]


def load_frames(folder, num_frames=None):
    """BGR frames (T, H, W, 3) in the order of the file names; only the first num_frames, if given.

    Some training clips of DoTA have images after the last annotated frame."""
    files = image_files(folder)[:num_frames]
    if not files or (num_frames and len(files) < num_frames):
        raise ValueError(f"{folder}: {len(files)} images, expected {num_frames or 'at least 1'}")
    frames = [cv2.imread(str(f)) for f in files]
    if any(f is None for f in frames):
        raise ValueError(f"{folder}: unreadable image")
    return np.stack(frames)
