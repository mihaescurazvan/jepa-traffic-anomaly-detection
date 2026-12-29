"""Twins on a frozen encoder: two predictors with the same input and architecture, one for the later tokens of the
encoder and one for the later pixels."""
from functools import partial

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from tad.future import frame_scores, normalise
from tad.models.videomae import pixel_cubes
from tad.models.vjepa2 import official_code
from tad.reconstruction import POOLS, SMOOTH, region_means, smooth

TARGETS = ("latent", "pixel")
SEEN = "seen"           # diagnostic, not a twin: the pixels of the context, asked at the places of the context tokens


def make_predictor(target, size, seed, embed_dim=1024, pixels=2 * 16 * 16 * 3, dim=384, depth=12, heads=12):
    """The predictor of V-JEPA 2 with random weights. For the same seed, the twins differ only in the output layer."""
    official_code()
    from src.models.predictor import VisionTransformerPredictor
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = VisionTransformerPredictor(
            img_size=(size, size), patch_size=16, num_frames=64, tubelet_size=2, embed_dim=embed_dim,
            predictor_embed_dim=dim, depth=depth, num_heads=heads, use_rope=True, use_mask_tokens=True,
            num_mask_tokens=10, norm_layer=partial(nn.LayerNorm, eps=1e-6))
        if target != "latent":
            model.predictor_proj = nn.Linear(dim, pixels)
            nn.init.trunc_normal_(model.predictor_proj.weight, std=model.init_std)
            nn.init.zeros_(model.predictor_proj.bias)
    return model


def half(device):
    """bfloat16 on the GPU for the encoder and the predictors; the targets and the errors stay in float32."""
    return torch.autocast("cuda", torch.bfloat16, enabled=str(device).startswith("cuda"))


@torch.no_grad()
def encode(backbone, clip, n_ctx):
    """Context tokens; {target: values to predict, the later ones for the twins and those of the context for SEEN};
    {target: tokens of the context, which have not seen the future}."""
    k = backbone.split(clip, n_ctx)[0].shape[1]
    context, whole, cubes = backbone.encode_context(clip, n_ctx).float(), backbone.encode_whole(clip).float(), pixel_cubes(clip)
    future = {"latent": F.layer_norm(whole, whole.shape[-1:])[:, k:], "pixel": cubes[:, k:], SEEN: cubes[:, :k]}
    return context, future, {"latent": F.layer_norm(context, context.shape[-1:]), "pixel": cubes[:, :k]}


def predict(predictor, context, ids, target=None):
    """ids: positions of the context tokens and of the later tokens. The later frames are not an input."""
    return predictor(context, [ids[0]], [ids[0] if target == SEEN else ids[1]], mask_index=0).float()


def references(known, future, per_t):
    """Predictions without training: the last context tubelet and the mean of the context, at the same place."""
    n = future.shape[1] // per_t
    return {"copy": known[:, -per_t:].repeat(1, n, 1),
            "average": known.unflatten(1, (-1, per_t)).mean(1).repeat(1, n, 1)}


@torch.no_grad()
def measure(backbone, predictors, frames, index, n_ctx, batch, device, constant=None, controls=False, exact=False):
    """{name: (windows, predicted tubelets, 1 + regions)}, mean absolute errors. Predictors are named <target>_<setting>.

    controls: also the references of both targets and, if given, the constants. exact: float32 everywhere."""
    parts = []
    for i in range(0, len(index), batch):
        clip = normalise(frames[torch.as_tensor(index[i:i + batch], device=frames.device)].to(device))
        with half("cpu" if exact else device):
            context, future, known = encode(backbone, clip, n_ctx)
            guess = {k: predict(p, context, backbone.split(clip, n_ctx), k.split("_")[0]) for k, p in predictors.items()}
        side = clip.shape[-1] // backbone.patch
        if controls:
            for t in TARGETS:
                guess |= {f"{t}_{k}": g for k, g in references(known[t], future[t], side ** 2).items()}
            guess |= {f"{t}_constant": z for t, z in (constant or {}).items()}
        parts.append({k: region_means((g - future[k.split("_")[0]]).abs().mean(-1).unflatten(1, (-1, side, side)))
                      .float().cpu().numpy() for k, g in guess.items()})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


@torch.no_grad()
def mean_targets(backbone, frames, index, n_ctx, batch, device):
    """{target: (predicted tokens, values)}: the best constant for every tubelet and place, in the squared error."""
    total = {}
    for i in range(0, len(index), batch):
        clip = normalise(frames[torch.as_tensor(index[i:i + batch], device=frames.device)].to(device))
        with half(device):
            future = encode(backbone, clip, n_ctx)[1]
        for t, z in future.items():
            total[t] = total.get(t, 0) + z.sum(0).cpu().double()
    return {t: (z / len(index)).float().to(device) for t, z in total.items()}


def augment(frames, rng, flip, light):
    """Horizontal flip, brightness and contrast, the same for all frames of a window. uint8 in, float in [0, 255] out."""
    x = frames.float()

    def draw(low, high):
        return torch.as_tensor(rng.uniform(low, high, (len(x), 1, 1, 1, 1)), dtype=x.dtype, device=x.device)
    turn = draw(0, 1) < flip
    x = torch.where(turn, x.flip(-1), x)
    mean = x.mean((1, 2, 3, 4), keepdim=True)
    return (((x - mean) * draw(1 - light, 1 + light) + mean) * draw(1 - light, 1 + light)).clamp(0, 255)


def rate(step, steps, warmup, start, rise=None):
    """Share of the maximum learning rate at a step from 0 on: linear rise, constant, linear fall to 0.

    The rise and the fall take the share `warmup` of the steps; `rise` is another number of steps for the rise."""
    n = max(round(warmup * steps), 1)
    rise = rise or n
    if step < rise:
        return start + (1 - start) * step / rise
    return min(1, (steps - step) / n)


def last_constant(cfg):
    """Step of the last evaluation before the learning rate falls."""
    fall = max(round(cfg["warmup"] * cfg["steps"]), 1)
    return (cfg["steps"] - fall) // cfg["eval_every"] * cfg["eval_every"]


class Trainer:
    """One predictor and one optimiser for every target and learning rate; all see the same batches.

    `seen` in the configuration adds the diagnostic predictor SEEN with that learning rate."""

    def __init__(self, cfg, device, **shape):
        self.cfg, self.device = cfg, device
        names = [f"{t}_{k}" for t in TARGETS for k in cfg["lrs"]]
        names = [k for k in names if k in (cfg.get("predictors") or names)]
        if cfg.get("seen"):
            names.append(f"{SEEN}_{cfg['seen']}")
        self.predictors = {k: make_predictor(k.split("_")[0], cfg["size"], cfg["seed"], **shape).to(device) for k in names}
        self.optimizers = {k: self.optimizer(p) for k, p in self.predictors.items()}
        self.stopped = {}   # name -> step at which the loss was not finite

    def optimizer(self, model):
        # as in the official code: no weight decay for biases and normalisation layers
        decay, rest = [], []
        for p in model.parameters():
            (decay if p.ndim > 1 else rest).append(p)
        return torch.optim.AdamW([{"params": decay, "weight_decay": self.cfg["weight_decay"]},
                                  {"params": rest, "weight_decay": 0}])

    def step(self, step, steps, context, ids, future):
        """One update of every predictor; returns the losses."""
        losses = {}
        for name, model in self.predictors.items():
            if name in self.stopped:
                continue
            target, setting = name.split("_")
            for group in self.optimizers[name].param_groups:
                group["lr"] = self.cfg["lrs"][setting] * rate(step, steps, self.cfg["warmup"], self.cfg["start_lr"],
                                                               self.cfg.get("rise"))
            with half(self.device):
                guess = predict(model, context, ids, target)
            loss = (guess - future[target]).abs().mean()
            if not torch.isfinite(loss):
                self.stopped[name] = step
                continue
            self.optimizers[name].zero_grad()
            loss.backward()
            self.optimizers[name].step()
            losses[name] = loss.detach()
        return losses

    def state(self):
        return {"predictors": {k: p.state_dict() for k, p in self.predictors.items()},
                "optimizers": {k: o.state_dict() for k, o in self.optimizers.items()}, "stopped": self.stopped}

    def load(self, state):
        for k, p in self.predictors.items():
            p.load_state_dict(state["predictors"][k])
            self.optimizers[k].load_state_dict(state["optimizers"][k])
        self.stopped = state["stopped"]


def score_variants(errors, index, lengths, offset):
    """{variant: one array per clip} from (windows, later tubelets, 1 + regions); mean over the later tubelets."""
    v = errors.mean(1)
    order = np.sort(v[:, 1:], 1)
    pools = {"mean": v[:, 0], "max": order[:, -1], "top3": order[:, -3:].mean(1)}
    clips = {p: frame_scores(index, pools[p], lengths, offset) for p in POOLS}
    return {f"{p}_{s}": [smooth(c, n) for c in clips[p]] for p in POOLS for s, n in SMOOTH.items()}


def clip_means(errors, clip):
    """Mean error of the whole frame for every clip in `clip`, in the order of np.unique."""
    e = errors[:, :, 0].mean(1)
    return np.array([e[clip == c].mean() for c in np.unique(clip)])

