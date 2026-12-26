"""Usage: python prediction_figure.py --weights runs/anopred_pilot/best.pt --out results/dota/anopred_pilot.png

Real frame, predicted frame and their errors for the first 3 development clips in the fixed random order: a normal frame,
the first anomalous one and the middle of the anomaly."""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import torch
import yaml

from tad.data.color import ColorBank
from tad.data.dota import is_consistent, load_split, sample_clips, split_dev
from tad.models.anopred import CopyLast, Generator, squared_error
from train import pick_device

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--paths", default="configs/paths.yaml")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    paths, device = yaml.safe_load(Path(a.paths).read_text()), pick_device()
    state = torch.load(a.weights, map_location=device, weights_only=True)
    cfg = state["config"]
    model = Generator(cfg["frames"]).to(device).eval()
    model.load_state_dict(state["model"])
    dev = split_dev([c for c in load_split(paths["annotations"], "train") if is_consistent(c)])[1]
    clips = sorted(sample_clips(dev, 3), key=lambda c: c.name)
    bank = ColorBank(clips, paths["frames"], cfg["size"], normal_only=False, device=device, workers=3)
    c = clips
    chosen = [(0, c[0].start // 2, "normal"), (1, c[1].start, "start of the anomaly"),
              (2, (c[2].start + c[2].end) // 2, "middle of the anomaly")]
    fig, axes = plt.subplots(3, 4, figsize=(13, 6.2), layout="constrained")
    for ax, (i, t, what) in zip(axes, chosen):
        x = bank.batch(bank.offset[i] + np.arange(t - cfg["frames"] + 1, t + 1)[None])
        with torch.no_grad():
            images = [x[0, -1], model(x[:, :-1])[0]]
        errors = [squared_error(m, x)[0, 0].sqrt().cpu().numpy() for m in (model, CopyLast())]
        for k, (axis, title) in enumerate(zip(ax, ("real", "predicted", "error", "error of the copy"))):
            if k < 2:
                axis.imshow(((images[k] + 1) / 2).permute(1, 2, 0).cpu().numpy(), aspect=9 / 16)
                axis.set_title(title)
            else:
                e = errors[k - 2]
                shown = axis.imshow(e, cmap="magma", vmin=0, vmax=0.3, aspect=9 / 16)
                axis.set_title(f"{title}, MSE {(e ** 2).mean():.5f}")
            axis.set_xticks([])
            axis.set_yticks([])
        ax[0].set_ylabel(f"{what}\nframe {t}", fontsize=9)
        print(f"{clips[i].name} frame {t}, {what}: MSE {(errors[0] ** 2).mean():.5f}, copy {(errors[1] ** 2).mean():.5f}")
    fig.colorbar(shown, ax=axes, shrink=0.6, label="root of the squared error, pixels in [0, 1]")
    fig.savefig(a.out, dpi=130)


if __name__ == "__main__":
    main()
