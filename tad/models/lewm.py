"""World model without actions, trained from scratch, with one token per patch: the latent and the pixel twin.

Blocks, sizes and regulariser follow the code of LeWorldModel (github.com/lucas-maes/le-wm, MIT licence, commit 8edfeb3). Ours:
256 tokens per frame in place of one, a learned constant in place of the actions, the pixel target."""
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from tad.classic.descriptors import REGIONS

TARGETS = ("latent", "pixel")


def attend(qkv, heads, mask=None, dropout=0.):
    q, k, v = qkv.unflatten(-1, (3, heads, -1)).permute(2, 0, 3, 1, 4)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout).transpose(1, 2).flatten(2)


class EncoderBlock(nn.Module):
    """Block of the ViT of Hugging Face."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(dim, eps=1e-12), nn.LayerNorm(dim, eps=1e-12)
        self.qkv, self.out = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x):
        x = x + self.out(attend(self.qkv(self.norm1(x)), self.heads))
        return x + self.mlp(self.norm2(x))


class PredictorBlock(nn.Module):
    """ConditionalBlock of LeWorldModel (AdaLN-zero), with a mask over the tokens of all frames."""

    def __init__(self, dim, heads, head_dim, hidden, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.norm1, self.norm2 = (nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6) for _ in range(2))
        self.inner1, self.inner2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.out = nn.Linear(dim, 3 * heads * head_dim, bias=False), nn.Linear(heads * head_dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim), nn.Dropout(dropout))
        self.condition = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.condition[1].weight)
        nn.init.zeros_(self.condition[1].bias)

    def forward(self, x, mask, c):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.condition(c).chunk(6, -1)
        drop = self.dropout if self.training else 0.
        y = attend(self.qkv(self.inner1(self.norm1(x) * (1 + scale1) + shift1)), self.heads, mask, drop)
        x = x + gate1 * F.dropout(self.out(y), drop)
        return x + gate2 * self.mlp(self.inner2(self.norm2(x) * (1 + scale2) + shift2))


class Head(nn.Module):
    """Projection with batch normalisation over windows, frames and places; always in float32."""

    def __init__(self, dim, hidden, out):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.BatchNorm1d(hidden), nn.GELU(), nn.Linear(hidden, out))

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            return self.net(x.float().flatten(0, -2)).unflatten(0, x.shape[:-1])


class Twin(nn.Module):
    """Encoder of single frames, projection and predictor of the next frame from one to `context` frames.

    For the same seed, the twins differ only in the last layer."""

    def __init__(self, target, seed, size=224, patch=14, context=3, dim=192, depth=12, heads=3, predictor_depth=6,
                 predictor_heads=16, head_dim=64, hidden=2048, dropout=0.1, save_memory=False):
        super().__init__()
        if target not in TARGETS:
            raise ValueError(target)
        self.target, self.patch, self.side, self.context, self.save_memory = target, patch, size // patch, context, save_memory
        places = self.side ** 2
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.embed = nn.Conv2d(3, dim, patch, patch)
            self.place = nn.Parameter(torch.zeros(1, places, dim))
            self.encoder = nn.ModuleList(EncoderBlock(dim, heads) for _ in range(depth))
            self.norm = nn.LayerNorm(dim, eps=1e-12)
            for m in (self.embed, *self.encoder.modules()):
                if isinstance(m, nn.Linear | nn.Conv2d):
                    nn.init.trunc_normal_(m.weight, std=0.02)
                    nn.init.zeros_(m.bias)
            nn.init.trunc_normal_(self.place, std=0.02)
            self.project = Head(dim, hidden, dim)
            self.time = nn.Parameter(torch.randn(1, context, 1, dim))
            self.spot = nn.Parameter(torch.randn(1, 1, places, dim))
            self.constant = nn.Parameter(torch.randn(1, 1, dim))
            self.predictor = nn.ModuleList(PredictorBlock(dim, predictor_heads, head_dim, hidden, dropout) for _ in range(predictor_depth))
            self.last = nn.LayerNorm(dim)
            self.output = Head(dim, hidden, dim if target == "latent" else 3 * patch ** 2)
        frame = torch.arange(context).repeat_interleave(places)
        self.register_buffer("mask", frame[:, None] >= frame[None], persistent=False)

    def run(self, block, *x):
        return checkpoint(block, *x, use_reentrant=False) if self.save_memory and torch.is_grad_enabled() else block(*x)

    def encode(self, x):
        """x: (B, T, 3, H, W), normalised -> tokens before and after the projection, (B, T, places, dim). Every frame alone."""
        h = self.embed(x.flatten(0, 1)).flatten(2).transpose(1, 2) + self.place
        for block in self.encoder:
            h = self.run(block, h)
        h = self.norm(h).unflatten(0, x.shape[:2])
        return h, self.project(h)

    def predict(self, z):
        """z: (B, T, places, dim), T up to `context` -> (B, T, places, values): after every frame, the prediction of the next."""
        t, n = z.shape[1], z.shape[1] * z.shape[2]
        y = (z + self.time[:, :t] + self.spot).flatten(1, 2)
        for block in self.predictor:
            y = self.run(block, y, self.mask[:n, :n], self.constant)
        return self.output(self.last(y).unflatten(1, z.shape[1:3]))


def patch_pixels(frames, patch=14):
    """(B, T, 3, H, W) in [0, 255] -> (B, T, places, 3 * patch^2): pixels normalised for every patch and channel."""
    b, t, c, h, w = frames.shape
    x = (frames.float() / 255).view(b, t, c, h // patch, patch, w // patch, patch).permute(0, 1, 3, 5, 4, 6, 2).flatten(4, 5).flatten(2, 3)
    return ((x - x.mean(-2, keepdim=True)) / (x.var(-2, keepdim=True).sqrt() + 1e-6)).flatten(-2)


def one_of_each_region(z, generator=None):
    """(B, T, places, D) -> (T, B * regions, D): for every window, one random place of each region, the same at all times."""
    b, side = len(z), int(z.shape[2] ** 0.5)
    high, wide = side // REGIONS[0], side // REGIONS[1]
    row, col = (x.flatten() for x in torch.meshgrid(torch.arange(REGIONS[0]) * high, torch.arange(REGIONS[1]) * wide, indexing="ij"))
    row = row + torch.randint(high, (b, len(row)), generator=generator)
    col = col + torch.randint(wide, (b, len(col)), generator=generator)
    place = (row * side + col).to(z.device)
    return z.gather(2, place[:, None, :, None].expand(-1, z.shape[1], -1, z.shape[-1])).transpose(0, 1).flatten(1, 2)


def sigreg(z, factor, generator=None, knots=17, directions=1024):
    """SIGReg of LeWorldModel on (T, N, D): Epps-Pulley statistic on random directions, mean over the T times.

    The official code multiplies by N. With one token per region N is 32 times larger, so the factor is given: 128 keeps
    the pressure of the published weight."""
    t = torch.linspace(0, 3, knots, device=z.device)
    weight = torch.full((knots,), 6 / (knots - 1), device=z.device)
    weight[[0, -1]] /= 2
    phi = torch.exp(-t ** 2 / 2)
    a = F.normalize(torch.randn(z.shape[-1], directions, generator=generator).to(z.device), dim=0)
    x = (z.float() @ a)[..., None] * t
    error = (x.cos().mean(-3) - phi) ** 2 + x.sin().mean(-3) ** 2
    return (error @ (weight * phi)).mean() * factor
