"""Usage: python prepare_bdd100k.py [--first 20] [--connections 4] [--workers 4]

Downloads the videos of configs/bdd100k_subset.csv, each one alone, from the official archive, and writes 10 s of each as
frames, like prepare_frames.py for DoTA: whole image, short side 256, JPEG 95, 10 fps by the time stamps of the video.
A segment with a pause in the recording gets another start in the same video. A spare video replaces a broken, vertical or
short one, one without 10 s free of pauses, or one of EXCLUDED, never a failed connection. Can be stopped and started again."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import struct
import sys
import threading
import time
import urllib.request
import zlib
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from pathlib import Path

import cv2
import numpy as np

from prepare_frames import resize_short

URL, TOTAL = "http://128.32.162.150/bdd100k/bdd100k_videos.zip", 1969155915058
OUT = Path("data/bdd100k")
FPS, SECONDS, SIZE, QUALITY, LIMIT = 10, 10, 256, 95, 10e9
GAP, AFTER = 0.1, 1  # seconds: a pause in the recording, and the distance of a new start from the pause before it
# found by eye, before any training; the spare videos follow this order
EXCLUDED = {name: reason for reason, names in (
    ("no road visible in the segment", """
    664386e2-f441ef8e 9137ed28-2af46bbc 16e75055-a50394ca 5ac6f621-c38e1d55 6cef631b-0cc9b0e8
    """),
    ("camera moved or covered, or road blocked", """
    ab7217b3-e81cedf1 ab4796d2-3f8d222b af7625dd-05ce622c 57e550c0-c37d3c88 336ced6c-5ca73aaa
    9692dec3-ddb45506 21ac5d8b-05597698 478fb6de-e29aadee a33f0d40-35a07962 70879a7c-3d611348
    45339f41-f7ea03a5 82f70eba-55fe4210
    """),
    ("no 10 s without a pause", "a296eb41-69170cf7"),  # found by choose_start; here only to keep its place in the order
    ("camera points up, road hardly visible", "52090143-05ff31f4 903bc127-c5b3065d"),
) for name in names.split()}
COUNT = threading.Lock()
received = 0


class Rejected(Exception):
    """The video itself cannot be used: a reason for a spare one."""


def request(first, last):
    r = urllib.request.urlopen(urllib.request.Request(URL, headers={"Range": f"bytes={first}-{last}"}), timeout=60)
    if r.status != 206 or r.headers["Content-Range"] != f"bytes {first}-{last}/{TOTAL}":
        raise OSError(f"no partial content: {r.status} {r.headers.get('Content-Range')}")
    return r


def fetch(row):
    """One attempt; continues the .part file."""
    global received
    final = OUT / "videos" / f"{row['video']}.mov"
    part = final.with_suffix(".mov.part")
    offset, size, video = int(row["offset"]), int(row["bytes"]), int(row["video_bytes"])
    head = size - video
    have = part.stat().st_size if part.exists() else 0
    if have == 0:
        with request(offset, offset + head - 1) as r:
            h = r.read()
        v = struct.unpack("<4s5H3L2H", h[:30])
        if v[0] != b"PK\x03\x04" or 30 + v[9] + v[10] != head or not h[30:30 + v[9]].decode().endswith(f"/train/{row['video']}.mov"):
            raise OSError("unexpected local header")
    if have < video:
        with request(offset + head + have, offset + size - 1) as r, open(part, "ab") as f:
            while block := r.read(1 << 20):
                f.write(block)
                with COUNT:
                    received += len(block)
    if part.stat().st_size != video:
        raise OSError(f"{part.stat().st_size} of {video} bytes")
    crc = 0
    with open(part, "rb") as f:
        while block := f.read(1 << 22):
            crc = zlib.crc32(block, crc)
    if f"{crc:08x}" != row["crc32"]:
        n = len(list(part.parent.glob(final.name + ".badcrc*")))
        part.rename(part.with_name(f"{final.name}.badcrc{n}"))
        raise Rejected(f"CRC {crc:08x}, expected {row['crc32']}")
    part.rename(final)


def download(row):
    if (OUT / "videos" / f"{row['video']}.mov").exists():
        return
    crc_errors = 0
    for attempt in range(12):
        try:
            return fetch(row)
        except Rejected:
            crc_errors += 1
            if crc_errors == 2:
                raise
        except OSError as e:
            print(f"{row['video']}: attempt {attempt + 1}: {e}", flush=True)
            time.sleep(min(5 * 2 ** attempt, 300))
    raise ConnectionError(f"{row['video']}: no connection")


def choose_start(row, t, duration):
    """Start of the segment and, if a pause ruled out the first one, that start, the pause and the number of the draw."""
    k = np.flatnonzero(np.diff(t) >= GAP - 1e-9)
    before, after = t[k], t[k + 1]

    def paused(start):
        return (after > start) & (before < start + SECONDS)
    first = start = float(row["start_fraction"]) * (duration - SECONDS)
    if not paused(first).any():
        return first, {}
    info = {"first_start": first, "pause": float((after - before)[paused(first)].max())}
    for draw in range(1, 1000):
        digits = hashlib.md5(f"0:start:{row['video']}:{draw}".encode()).hexdigest()[:13]
        start = int(digits, 16) / 16 ** 13 * (duration - SECONDS)
        if not (paused(start) | (after <= start) & (start < after + AFTER)).any():
            return start, info | {"draw": draw}
    raise Rejected(f"no {SECONDS} s without a pause")


def extract(row):
    """Frames of the segment, and what the video says about itself."""
    cv2.setNumThreads(1)
    name = row["video"]
    if name in EXCLUDED:
        raise Rejected(EXCLUDED[name])
    cap = cv2.VideoCapture(str(OUT / "videos" / f"{name}.mov"), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise Rejected("cannot be opened")
    info = {"rotation": cap.get(cv2.CAP_PROP_ORIENTATION_META), "container_fps": cap.get(cv2.CAP_PROP_FPS),
            "container_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}
    ok, img = cap.read()
    if not ok:
        raise Rejected("no frame can be decoded")
    h, w = img.shape[:2]
    info |= {"height": h, "width": w}
    if h >= w:
        raise Rejected(f"vertical: {w}x{h}")
    ms = [cap.get(cv2.CAP_PROP_POS_MSEC)]
    while cap.grab():
        ms.append(cap.get(cv2.CAP_PROP_POS_MSEC))
    cap.release()
    t = (np.array(ms) - ms[0]) / 1000
    # several of the first frames can have the same time; after the first second the time has to increase
    if len(t) < 60 or (np.diff(t[30:]) <= 0).any() or t[:30].max() >= t[30]:
        raise Rejected("time stamps do not increase")
    t = np.maximum.accumulate(t)
    if len(t) < 0.98 * info["container_frames"]:
        raise Rejected(f"only {len(t)} of {info['container_frames']} frames can be decoded")
    duration = t[-1] + np.median(np.diff(t))
    info |= {"frames": len(t), "duration": duration, "fps": (len(t) - 1) / t[-1], "largest_gap": np.diff(t).max()}
    if duration < SECONDS:
        raise Rejected(f"only {duration:.2f} s")
    start, moved = choose_start(row, t, duration)
    info |= moved
    want = start + np.arange(FPS * SECONDS) / FPS
    right = np.clip(np.searchsorted(t, want), 1, len(t) - 1)
    pick = np.where(want - t[right - 1] <= t[right] - want, right - 1, right)
    info |= {"start": start, "largest_error": np.abs(t[pick] - want).max(), "repeated": len(pick) - len(np.unique(pick))}

    folder = OUT / "frames" / name
    tmp = folder / "images.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    cap, at, size = cv2.VideoCapture(str(OUT / "videos" / f"{name}.mov"), cv2.CAP_FFMPEG), -1, 0
    for i, k in enumerate(pick):
        while at < k:
            if not cap.grab():
                raise Rejected(f"frame {k} cannot be decoded")
            at += 1
            fresh = True
        if fresh:
            ok, img = cap.retrieve()
            if not ok or img.shape[:2] != (h, w):
                raise Rejected(f"frame {k} cannot be decoded")
            small, fresh = resize_short(img, SIZE), False
        f = tmp / f"{i:06d}.jpg"
        if not cv2.imwrite(str(f), small, [cv2.IMWRITE_JPEG_QUALITY, QUALITY]):
            raise OSError(f"cannot write {f}")
        size += f.stat().st_size
    tmp.rename(folder / "images")
    return info | {"shape": list(small.shape[:2]), "bytes": size}


def record(row, **values):
    path = OUT / "meta" / f"{row['video']}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"order": int(row["order"]), "video": row["video"]} | values))
    os.replace(tmp, path)
    return values


def process(rows, connections, workers):
    """Every row ends with a record: ok or rejected. A failed connection gives none, so the next run tries it again."""
    def known(row):
        path = OUT / "meta" / f"{row['video']}.json"
        return json.loads(path.read_text()) if path.exists() else None
    todo = [r for r in rows if known(r) is None]
    start, before, done, failed, last = time.time(), received, 0, [], 0
    with ThreadPoolExecutor(connections) as net, ProcessPoolExecutor(workers) as cpu:
        jobs, queue = {}, iter(todo)

        def add():
            # few videos wait for the extraction, and the disk always keeps 100 GB free
            row = next(queue, None)
            if row is not None:
                if shutil.disk_usage(OUT).free < 100e9:
                    raise SystemExit("less than 100 GB free")
                jobs[net.submit(download, row)] = ("download", row)
        for _ in range(connections):
            add()
        while jobs:
            for job in wait(jobs, return_when=FIRST_COMPLETED)[0]:
                kind, row = jobs.pop(job)
                if kind == "download":
                    add()
                try:
                    result = job.result()
                    if kind == "download":
                        jobs[cpu.submit(extract, row)] = ("extract", row)
                        continue
                    record(row, ok=True, **result)
                except Rejected as e:
                    record(row, ok=False, reason=str(e))
                    print(f"{row['video']}: rejected, {e}", flush=True)
                except ConnectionError as e:
                    failed.append(row["video"])
                    print(e, flush=True)
                done += 1
            if time.time() - last > 60:
                last, s = time.time(), time.time() - start
                speed = (received - before) / s
                print(f"{s / 60:6.1f} min  {done}/{len(todo)} videos, {(received - before) / 1e9:.2f} GB, {speed / 1e6:.2f} MB/s",
                      flush=True)
    s = time.time() - start
    print(f"{s / 60:6.1f} min  {done}/{len(todo)} videos, {(received - before) / 1e9:.2f} GB, {(received - before) / s / 1e6:.2f} MB/s", flush=True)
    if failed:
        sys.exit(f"{len(failed)} videos without connection: start again")
    return [known(r) for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", default="configs/bdd100k_subset.csv")
    ap.add_argument("--first", type=int, default=None, help="only the first videos of the list, without spare ones")
    ap.add_argument("--connections", type=int, default=4, choices=range(1, 5))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    for d in ("videos", "frames", "meta"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(a.list)))
    main_rows, spare = [r for r in rows if r["role"] == "main"], [r for r in rows if r["role"] == "spare"]
    if a.first:
        process(main_rows[:a.first], a.connections, a.workers)
        return
    found = process(main_rows, a.connections, a.workers)
    place = list(EXCLUDED)
    bad = sorted((m for m in found if not m["ok"]),
                 key=lambda m: (place.index(m["video"]) if m["video"] in EXCLUDED else len(place), m["order"]))
    good, used, changes = [], 0, []

    def moved(order, m):
        if "draw" in m:
            changes.append((order, m["video"], f"pause of {m['pause']:.2f} s", "new start", "", "", f"{m['first_start']:.3f}",
                            f"{m['start']:.3f}", m["draw"]))
    # the spare videos in the order of the list
    for m in bad:
        while True:
            if used == len(spare):
                sys.exit(f"no spare video left, {len(bad)} rejected")
            s, = process([spare[used]], 1, 1)
            used += 1
            changes.append((m["order"], m["video"], m["reason"], "spare" if s["ok"] else f"spare rejected: {s['reason']}",
                            s["order"], s["video"], "", "", ""))
            if s["ok"]:
                good.append((m["order"], s))
                moved(m["order"], s)
                break
    for m in found:
        if m["ok"]:
            moved(m["order"], m)
    chosen = sorted([(m["order"], m) for m in found if m["ok"]] + good, key=lambda x: x[0])
    total, rows = 0, []
    for order, m in chosen:
        if total + m["bytes"] > LIMIT:
            print(f"limit of {LIMIT / 1e9:.0f} GB reached: {len(chosen) - len(rows)} videos left out")
            break
        total += m["bytes"]
        rows.append((order, m["video"], f"{m['start']:.3f}", f"{m['duration']:.3f}", m["bytes"]))
    for name, header, lines in (("final_list.csv", ("order", "video", "start", "duration", "frame_bytes"), rows),
                                ("replacements.csv", ("order", "video", "reason", "change", "spare_order", "spare", "old_start",
                                                      "new_start", "draw"), changes)):
        with open(OUT / name, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(lines)
    print(f"DONE: {len(rows)} videos, {len(rows) * SECONDS / 3600:.2f} h, {total / 1e9:.2f} GB of frames, {used} spare videos tried, "
          f"{sum('draw' in m for _, m in chosen)} new starts")


if __name__ == "__main__":
    main()
