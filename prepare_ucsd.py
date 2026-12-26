"""Usage: python prepare_ucsd.py [--root data/ucsd/x/UCSD_Anomaly_Dataset.v1p2] [--out data/ucsd]

Links the clips of UCSD Ped1 and Ped2 as folders of images, without the masks, and converts the official frame labels."""
import argparse
import json
import re
from pathlib import Path

from tad.data.frames import image_files


def read_labels(text):
    """Anomalous intervals [start, end) from 0, one list per clip; the Matlab file counts from 1, with the end included."""
    return [[[int(a) - 1, int(b)] for a, b in re.findall(r"(\d+)\s*:\s*(\d+)", line)]
            for line in re.findall(r"gt_frame\s*=\s*\[(.*?)\]", text)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/ucsd/x/UCSD_Anomaly_Dataset.v1p2")
    ap.add_argument("--out", default="data/ucsd")
    a = ap.parse_args()
    for ped in ("ped1", "ped2"):
        source, out = Path(a.root) / f"UCSD{ped}", Path(a.out) / ped
        for part in ("Train", "Test"):
            clips = sorted(d for d in (source / part).iterdir() if re.fullmatch(part + r"\d+", d.name))
            (out / part.lower()).mkdir(parents=True, exist_ok=True)
            for d in clips:
                link = out / part.lower() / d.name
                if not link.exists():
                    link.symlink_to(d.resolve())
            print(ped, part, len(clips), "clips", sum(len(image_files(d)) for d in clips), "frames")
        labels = read_labels((source / "Test" / f"UCSD{ped}.m").read_text())
        if len(labels) != len(clips):
            raise ValueError(f"{ped}: {len(labels)} labels for {len(clips)} clips")
        out_labels = {}
        for d, spans in zip(clips, labels):
            n = len(image_files(d))
            if any(not 0 <= s < e <= n for s, e in spans):
                raise ValueError(f"{d}: labels {spans} for {n} frames")
            out_labels[d.name] = {"num_frames": n, "anomalies": spans}
        (Path(a.out) / f"{ped}.json").write_text(json.dumps(out_labels, indent=1))
        print(ped, "anomalous frames", sum(e - s for spans in labels for s, e in spans))


if __name__ == "__main__":
    main()
