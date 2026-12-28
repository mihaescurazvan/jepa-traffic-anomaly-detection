"""Usage: python train_decoder.py [--windows 400] [--steps 1200] [--out runs/views/decoder.pt]

Decoder from the features of V-JEPA 2 to pixels, only for views_figure.py. It sees real normal frames of the training
clips, never a prediction."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from tad.config import load_config
from tad.data.color import load_rgb
from tad.data.dota import is_consistent, load_split, split_dev
from tad.data.frames import clip_folder
from tad.future import normalise
from tad.models.decoder import FeatureDecoder
from tad.models.frozen import load_frozen
from train import pick_device

SPAN, STEP = 31, 2  # frames covered by a window of 16; the step of the final V-JEPA 2 score
HELD_OUT = 40       # windows of other clips


@torch.no_grad()
def features(clips, root, device, seed=0, batch=4):
    """One random normal window per clip: (tubelets, 16, 16, 1024) features, (tubelets, 3, 128, 128) second frames."""
    model, rng = load_frozen(load_config("configs/vjepa2.yaml")).to(device), np.random.default_rng(seed)
    z, y = [], []
    for i in range(0, len(clips), batch):
        x = []
        for c in clips[i:i + batch]:
            end = int(rng.integers(SPAN, c.start + 1))
            x.append(torch.from_numpy(load_rgb((clip_folder(root, c.name), end, 256))[end - SPAN::STEP]))
        x = torch.stack(x).to(device)
        z.append(model.encode_target(normalise(x)).half().cpu().view(-1, 16, 16, 1024))
        y.append(F.avg_pool2d(x[:, 1::2].flatten(0, 1).float(), 2).cpu() / 255)
    return torch.cat(z), torch.cat(y)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--windows", type=int, default=400)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--out", default="runs/views/decoder.pt")
    a = p.parse_args()
    paths, device, start = yaml.safe_load(Path("configs/paths.yaml").read_text()), pick_device(), time.time()
    torch.manual_seed(0)
    fit = split_dev([c for c in load_split(paths["annotations"], "train") if is_consistent(c)])[0]
    fit = [c for c in fit if c.start >= SPAN]
    rng = np.random.default_rng(0)
    clips = [fit[i] for i in rng.permutation(len(fit))[:a.windows + HELD_OUT]]
    z, y = features(clips, paths["frames"], device)
    n = 8 * a.windows
    net = FeatureDecoder().to(device)
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=0.05)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.1)
    for step in range(a.steps):
        j = torch.from_numpy(rng.integers(0, n, a.batch))
        loss = (net(z[j].float().to(device)) - y[j].to(device)).abs().mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        plan.step()
        if step % 100 == 0:
            print(f"{time.time() - start:5.0f} s  step {step}  L1 {loss.item():.4f}", flush=True)
    net.eval()
    with torch.no_grad():
        out = torch.cat([net(z[i:i + 16].float().to(device)).cpu() for i in range(n, len(z), 16)])
    mean = y[:n].mean(0)
    print(f"held-out L1 {(out - y[n:]).abs().mean():.4f}, of the mean training image {(mean - y[n:]).abs().mean():.4f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), a.out)


if __name__ == "__main__":
    main()
