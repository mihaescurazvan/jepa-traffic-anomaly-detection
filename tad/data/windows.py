"""Windows of gray frames, cut from one array that holds the frames of all clips."""
from multiprocessing import Pool

import cv2
import numpy as np
import torch

from tad.data.dota import normal_windows
from tad.data.frames import clip_folder, image_files


def load_gray(job):
    """The first n frames, whole, resized to size x size: (n, size, size), uint8."""
    folder, n, size = job
    cv2.setNumThreads(1)
    files = image_files(folder)[:n]
    if len(files) < n:
        raise ValueError(f"{folder}: {len(files)} images, expected {n}")
    out = np.empty((n, size, size), np.uint8)
    for i, f in enumerate(files):
        img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"{f}: unreadable image")
        out[i] = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return out


class FrameBank:
    """Frames of the clips, one clip after another; clip i starts at offset[i].

    With normal_only, the frames from the anomaly on are not even read."""

    def __init__(self, clips, root, size, normal_only, device="cpu", workers=8):
        self.clips = [c for c in clips if not normal_only or c.start > 0]
        self.lengths = np.array([c.start if normal_only else c.num_frames for c in self.clips])
        self.offset = np.r_[0, np.cumsum(self.lengths)[:-1]]
        frames = np.empty((self.lengths.sum(), size, size), np.uint8)
        jobs = [(clip_folder(root, c.name), n, size) for c, n in zip(self.clips, self.lengths)]
        with Pool(workers) as pool:
            for at, x in zip(self.offset, pool.imap(load_gray, jobs, chunksize=4)):
                frames[at:at + len(x)] = x
        self.frames = torch.from_numpy(frames).to(device)

    def batch(self, index):
        """index: (windows, length) positions in the bank. Values in [0, 1]."""
        return self.frames[torch.as_tensor(index, device=self.frames.device)].float() / 255


def training_index(bank, length, steps):
    """(windows, length) positions of all windows that end before the anomaly, for every step between frames."""
    rows = [at + first + step * np.arange(length) for step in steps
            for c, at in zip(bank.clips, bank.offset) for first in normal_windows(c, length, step=step)]
    return np.stack(rows)


def sliding_index(bank, length):
    """(positions, normal): the windows of consecutive frames of every clip; normal if they end before the anomaly."""
    if bank.lengths.min() < length:
        raise ValueError(f"a clip is shorter than {length} frames")
    rows = [(at + first + np.arange(length), first + length <= c.start)
            for c, n, at in zip(bank.clips, bank.lengths, bank.offset) for first in range(n - length + 1)]
    return np.stack([r[0] for r in rows]), np.array([r[1] for r in rows])


def chunk_index(bank, length):
    """(positions, real): separate windows, as in the official test; the last frame is repeated to fill the last one."""
    rows, real = [], []
    for n, at in zip(bank.lengths, bank.offset):
        for first in range(0, n, length):
            t = first + np.arange(length)
            rows.append(at + np.minimum(t, n - 1))
            real.append(t < n)
    return np.stack(rows), np.stack(real)
