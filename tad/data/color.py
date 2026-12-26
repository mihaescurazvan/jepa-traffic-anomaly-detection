"""Colour frames of all clips in one array on the device, with the indexing of tad/data/windows.py."""
from multiprocessing import Pool

import cv2
import numpy as np
import torch

from tad.data.frames import clip_folder, image_files


def load_rgb(job):
    """The first n frames, whole, resized to size x size: (n, 3, size, size), uint8, RGB."""
    folder, n, size = job
    cv2.setNumThreads(1)
    files = image_files(folder)[:n]
    if len(files) < n:
        raise ValueError(f"{folder}: {len(files)} images, expected {n}")
    out = np.empty((n, 3, size, size), np.uint8)
    for i, f in enumerate(files):
        img = cv2.imread(str(f))
        if img is None:
            raise ValueError(f"{f}: unreadable image")
        out[i] = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)[..., ::-1].transpose(2, 0, 1)
    return out


class ColorBank:
    """Frames of the clips, one clip after another; clip i starts at offset[i].

    With normal_only, the frames from the anomaly on are not even read. The frames go to the device clip by clip,
    because the 22 GB of the training clips do not fit in the memory of a job."""

    def __init__(self, clips, root, size, normal_only, device="cpu", workers=8):
        self.clips = [c for c in clips if not normal_only or c.start > 0]
        self.lengths = np.array([c.start if normal_only else c.num_frames for c in self.clips])
        self.offset = np.r_[0, np.cumsum(self.lengths)[:-1]]
        self.frames = torch.empty((int(self.lengths.sum()), 3, size, size), dtype=torch.uint8, device=device)
        jobs = [(clip_folder(root, c.name), n, size) for c, n in zip(self.clips, self.lengths)]
        with Pool(workers) as pool:
            for at, x in zip(self.offset, pool.imap(load_rgb, jobs, chunksize=2)):
                self.frames[at:at + len(x)] = torch.from_numpy(x).to(device)

    def batch(self, index):
        """index: (windows, length) positions in the bank -> (windows, length, 3, H, W), values in [-1, 1]."""
        return self.frames[torch.as_tensor(index, device=self.frames.device)].float() / 127.5 - 1

    def clip_of(self, index):
        """Clip number of every window."""
        return np.searchsorted(self.offset, index[:, 0], side="right") - 1
