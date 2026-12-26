"""Usage: python prepare_frames.py --zip data/dota/dota.zip [--size 256] [--quality 95] [--report results/dota/frame_count.md]

Resizes the DoTA frames from the archive, whole and without distortion, and compares their number with the annotations."""
import argparse
import collections
import shutil
import zipfile
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import yaml

from tad.data.dota import load_split


def resize_short(img, size):
    """Shorter side equal to size, same aspect ratio, no crop; smaller images are not enlarged."""
    h, w = img.shape[:2]
    s = size / min(h, w)
    return img if s >= 1 else cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def list_frames(archive):
    """{clip: sorted entries} of the files .../<clip>/images/<frame>.jpg."""
    clips = collections.defaultdict(list)
    for n in archive.namelist():
        p = n.split("/")
        if n.endswith(".jpg") and len(p) >= 3 and p[-2] == "images":
            clips[p[-3]].append(n)
    return {c: sorted(f) for c, f in clips.items()}


def init(path):
    global ARCHIVE
    cv2.setNumThreads(1)
    ARCHIVE = zipfile.ZipFile(path)


def convert(job):
    clip, files, out, size, quality = job
    final, tmp = out / clip / "images", out / clip / "images.tmp"
    shapes, unreadable = set(), []
    if final.exists():
        return clip, shapes, unreadable
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for f in files:
        img = cv2.imdecode(np.frombuffer(ARCHIVE.read(f), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            unreadable.append(f)
            continue
        shapes.add(img.shape[:2])
        if not cv2.imwrite(str(tmp / Path(f).name), resize_short(img, size), [cv2.IMWRITE_JPEG_QUALITY, quality]):
            raise OSError(f"cannot write {tmp / Path(f).name}")
    # an unreadable frame leaves the clip unfinished, so that the next run tries it again
    if not unreadable:
        tmp.rename(final)
    return clip, shapes, unreadable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None, help="default: the frames folder of the paths file")
    ap.add_argument("--report", default=None, help="Markdown table of the clips with a wrong number of frames")
    ap.add_argument("--paths", default="configs/paths.yaml")
    a = ap.parse_args()

    paths = yaml.safe_load(Path(a.paths).read_text())
    out = Path(a.out or paths["frames"])
    clips = {c.name: (s, c) for s in ("train", "val") for c in load_split(paths["annotations"], s)}
    with zipfile.ZipFile(a.zip) as z:
        found = list_frames(z)

    rows = []
    for name, (split, c) in clips.items():
        files = found.get(name, [])
        gaps = [Path(f).stem for f in files] != [f"{i:06d}" for i in range(len(files))]
        if len(files) != c.num_frames or gaps:
            rows.append(f"| {name} | {split} | {c.num_frames} | {len(files)} | {len(files) - c.num_frames:+d} | "
                        f"{c.start} | {c.end} | {'yes' if gaps else 'no'} |")
    text = (f"{len(found.keys() & clips.keys())} of {len(clips)} annotated clips in the archive, "
            f"{len(found.keys() - clips.keys())} folders without annotation (ignored), {len(rows)} exceptions\n\n"
            "| clip | split | num_frames | images | difference | anomaly_start | anomaly_end | gaps in numbering |\n"
            "|---|---|---:|---:|---:|---:|---:|---|\n" + "\n".join(rows) + "\n")
    print(text.split("\n")[0])
    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(text)

    jobs = [(n, found[n], out, a.size, a.quality) for n in sorted(found.keys() & clips.keys())]
    shapes, unreadable = collections.Counter(), []
    with Pool(a.workers, init, (a.zip,)) as pool:
        for i, (_, s, u) in enumerate(pool.imap_unordered(convert, jobs), 1):
            shapes.update(s)
            unreadable += u
            if i % 200 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} clips", flush=True)
    print("clips per original resolution (h, w):", dict(shapes))
    print("unreadable frames:", unreadable or "none")


if __name__ == "__main__":
    main()
