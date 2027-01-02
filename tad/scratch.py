"""Training and errors of the twins trained from scratch (tad/models/lewm.py). Nothing here uses the anomaly labels."""
import math

import numpy as np
import torch

from tad.future import normalise
from tad.models.lewm import one_of_each_region, patch_pixels, sigreg
from tad.reconstruction import region_means
from tad.twins import half

DAMAGE = {"reversed": [2, 1, 0], "swapped": [1, 0, 2]}      # order of the context frames


def rate(step, steps, warmup):
    """Share of the maximum learning rate at a step from 0 on: linear rise, then cosine to 0."""
    rise = max(round(warmup * steps), 1)
    if step < rise:
        return (step + 1) / rise
    return 0.5 * (1 + math.cos(math.pi * (step - rise) / (steps - rise)))


def draw_batch(clip, step, batch, seed):
    """Rows of the training batch at a step, all from different clips; clip: clip number of every window, sorted.

    A clip is drawn in proportion to its windows. It depends only on the step, so the twins and a resumed run see the same."""
    first, count = np.unique(clip, return_index=True, return_counts=True)[1:]
    rng = np.random.default_rng([seed, step])
    pick = rng.choice(len(first), batch, replace=False, p=count / count.sum())
    return first[pick] + rng.integers(count[pick])


def pixels_in(frames):
    """(B, T, 3, H, W) in [0, 255] -> normalised input of the encoder, same shape."""
    return normalise(frames).transpose(1, 2)


def losses(model, frames, cfg, step):
    """(prediction error, regulariser) of a batch of windows. The target of the latent twin keeps its gradient, as in LeWorldModel."""
    with half(frames.device):
        z = model.encode(pixels_in(frames))[1]
        guess = model.predict(z[:, :-1])
    goal = z[:, 1:] if model.target == "latent" else patch_pixels(frames, model.patch)[:, 1:]
    draw = torch.Generator().manual_seed(1_000_003 * cfg["seed"] + step)
    with torch.set_grad_enabled(torch.is_grad_enabled() and cfg["weight"] > 0):
        spread = sigreg(one_of_each_region(z, draw), cfg["factor"], draw)
    return (guess - goal).square().mean(), spread


def make_optimizer(model, cfg):
    return torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])


def update(model, optimizer, frames, cfg, step, steps):
    """One step; returns (prediction error, regulariser). The dropout depends only on the step, so a resumed run repeats it."""
    model.train()
    torch.manual_seed(1_000_003 * cfg["seed"] + step)
    for group in optimizer.param_groups:
        group["lr"] = cfg["lr"] * rate(step, steps, cfg["warmup"])
    error, spread = losses(model, frames, cfg, step)
    loss = error + cfg["weight"] * spread
    if not torch.isfinite(loss):
        raise FloatingPointError(f"the loss is not finite at step {step}")
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_grad"])
    optimizer.step()
    return error.detach(), spread.detach()


def windows(frames, index, device):
    return frames[torch.as_tensor(index, device=frames.device)].to(device)


@torch.no_grad()
def encode_windows(model, frames, index, batch, device):
    """Tokens of the windows before and after the projection, on the CPU: two arrays (windows, T, places, dim)."""
    model.eval()
    parts = []
    for i in range(0, len(index), batch):
        with half(device):
            parts.append([x.float().cpu() for x in model.encode(pixels_in(windows(frames, index[i:i + batch], device)))])
    return [torch.cat(p) for p in zip(*parts)]


@torch.no_grad()
def measure(model, frames, index, batch, device, other=None):
    """{name: (windows, 1, 1 + regions)}, squared errors on the last frame of every window, in the space of the target.

    copy, average: last frame and mean of the context. spread, not an error: deviation between the predictions from one, two
    and three frames. other: windows of other clips; then also the errors with a damaged context, and no spread."""
    model.eval()
    parts = []
    for i in range(0, len(index), batch):
        x = windows(frames, index[i:i + batch], device)
        with half(device):
            z = model.encode(pixels_in(x))[1]
            context = z[:, :-1]
            guess = {"model": model.predict(context)[:, -1]}
            if other is None:
                shorter = [model.predict(context[:, -n:])[:, -1] for n in range(1, context.shape[1])]
            else:
                guess |= {k: model.predict(context[:, order])[:, -1] for k, order in DAMAGE.items()}
                far = model.encode(pixels_in(windows(frames, other[i:i + batch], device)[:, :-1]))[1]
                guess["other"] = model.predict(far)[:, -1]
        real = z if model.target == "latent" else patch_pixels(x, model.patch)
        guess |= {"copy": real[:, -2], "average": real[:, :-1].mean(1)}
        out = {k: (g - real[:, -1]).square().mean(-1) for k, g in guess.items()}
        if other is None:
            out["spread"] = torch.stack([guess["model"], *shorter]).std(0).mean(-1)
        parts.append({k: region_means(v.unflatten(1, (1, model.side, model.side))).cpu().numpy() for k, v in out.items()})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


@torch.no_grad()
def calibrate(model, batches):
    """Statistics of the batch normalisation of an untrained model: the mean over some batches of input windows."""
    norms = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm1d)]
    for m in norms:
        m.reset_running_stats()
        m.momentum = None
    model.train()
    for x in batches:
        with half(x.device):
            model.predict(model.encode(pixels_in(x))[1][:, :-1])
    for m in norms:
        m.momentum = 0.1
    return model.eval()
