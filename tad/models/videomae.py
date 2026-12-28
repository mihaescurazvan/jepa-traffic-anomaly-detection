"""Frozen VideoMAE with its decoder: error between the predicted and the real normalised pixels of the later frames."""
import copy

import torch
import torch.nn.functional as F
from torch import nn

from tad.future import MEAN, STD, FutureModel

# names in the file of Hugging Face -> names here
RENAME = (("videomae.embeddings.patch_embeddings.projection", "embed"), ("videomae.encoder.layer", "encoder"),
          ("videomae.layernorm", "norm"), ("decoder.decoder_layers", "decoder"), ("decoder.norm", "decoder_norm"),
          ("decoder.head", "head"), ("encoder_to_decoder", "narrow"), ("attention.attention.query", "q"),
          ("attention.attention.key", "k"), ("attention.attention.value", "v"), ("attention.attention.q_bias", "q.bias"),
          ("attention.attention.v_bias", "v.bias"), ("attention.output.dense", "out"), ("intermediate.dense", "fc1"),
          ("output.dense", "fc2"), ("layernorm_before", "norm1"), ("layernorm_after", "norm2"))


def rename(key):
    for old, new in RENAME:
        key = key.replace(old, new)
    return key


def sinusoid(n, dim):
    """Fixed position embedding: (1, n, dim)."""
    angle = torch.arange(n, dtype=torch.float64)[:, None] / 10000 ** (2 * (torch.arange(dim) // 2).double() / dim)
    return torch.where(torch.arange(dim) % 2 == 0, angle.sin(), angle.cos()).float()[None]


def pixel_cubes(clip, patch=16):
    """(B, tokens, 2 * patch^2 * 3): pixels in [0, 1], normalised for each cube and channel as in the training loss."""
    mean, std = (torch.tensor(v, device=clip.device).view(3, 1, 1, 1) for v in (MEAN, STD))
    b, c, t, h, w = clip.shape
    x = (clip * std + mean).view(b, c, t // 2, 2, h // patch, patch, w // patch, patch)
    x = x.permute(0, 2, 4, 6, 3, 5, 7, 1).flatten(4, 6).flatten(1, 3)  # (B, tokens, pixels of the cube, channels)
    x = (x - x.mean(-2, keepdim=True)) / (x.var(-2, keepdim=True).sqrt() + 1e-6)
    return x.flatten(2)


class Block(nn.Module):
    def __init__(self, dim, heads, hidden):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = (nn.LayerNorm(dim, eps=1e-12) for _ in range(2))
        self.q, self.v, self.out = (nn.Linear(dim, dim) for _ in range(3))
        self.k = nn.Linear(dim, dim, bias=False)
        self.fc1, self.fc2 = nn.Linear(dim, hidden), nn.Linear(hidden, dim)

    def forward(self, x):
        h = self.norm1(x)
        q, k, v = (f(h).unflatten(-1, (self.heads, -1)).transpose(1, 2) for f in (self.q, self.k, self.v))
        x = x + self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))


class VideoMAE(FutureModel):
    """The encoder sees only the visible tokens; the decoder predicts the pixels of the others.

    The defaults are those of ViT-L. The target of a cube of 2x16x16 pixels does not depend on other frames."""

    def __init__(self, size=224, frames=16, dim=1024, depth=24, heads=16, decoder_dim=512, decoder_depth=12,
                 decoder_heads=8):
        super().__init__()
        n = frames // 2 * (size // self.patch) ** 2
        self.embed = nn.Conv3d(3, dim, (2, self.patch, self.patch), (2, self.patch, self.patch))
        self.encoder = nn.ModuleList(Block(dim, heads, 4 * dim) for _ in range(depth))
        self.norm = nn.LayerNorm(dim, eps=1e-12)
        self.narrow = nn.Linear(dim, decoder_dim, bias=False)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        self.decoder = nn.ModuleList(Block(decoder_dim, decoder_heads, 4 * decoder_dim) for _ in range(decoder_depth))
        self.decoder_norm = nn.LayerNorm(decoder_dim)
        self.head = nn.Linear(decoder_dim, 3 * 2 * self.patch ** 2)
        self.register_buffer("position", sinusoid(n, dim), persistent=False)
        self.register_buffer("decoder_position", sinusoid(n, decoder_dim), persistent=False)

    def encode(self, clip, visible=None):
        """visible: (B, K) positions; the other tokens are removed before the attention."""
        x = self.embed(clip).flatten(2).transpose(1, 2) + self.position
        if visible is not None:
            x = x.gather(1, visible[..., None].expand(-1, -1, x.shape[-1]))
        for block in self.encoder:
            x = block(x)
        return self.norm(x)

    def decode(self, tokens, visible, hidden):
        """Normalised pixels at the hidden positions, from the encoded visible tokens."""
        x = torch.cat([self.narrow(tokens) + self.decoder_position[0, visible],
                       self.mask_token + self.decoder_position[0, hidden]], 1)
        for block in self.decoder:
            x = block(x)
        return self.head(self.decoder_norm(x[:, visible.shape[1]:]))

    def encode_context(self, clip, n_ctx):
        return self.encode(clip, self.split(clip, n_ctx)[0])

    def encode_late(self, clip, n_ctx):
        return self.encode(clip)[:, :self.split(clip, n_ctx)[0].shape[1]]

    def encode_whole(self, clip):
        return self.encode(clip)

    def encode_target(self, clip, whole=None):
        return pixel_cubes(clip, self.patch)

    def context_targets(self, context, clip, n_ctx):
        return self.encode_target(clip[:, :, :n_ctx])

    def predict(self, context, clip, n_ctx, predictor=None):
        return (predictor or self).decode(context, *self.split(clip, n_ctx))

    def fresh_predictor(self, seed):
        """A copy without the encoder and with a random decoder: Xavier weights, zero biases, as in masked autoencoders."""
        parts, self._modules = self._modules, {k: v for k, v in self._modules.items()
                                               if k not in ("embed", "encoder", "norm", "untrained")}
        fresh = copy.deepcopy(self).cpu()
        self._modules = parts
        torch.manual_seed(seed)
        for module in fresh.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                module.reset_parameters()
        nn.init.normal_(fresh.mask_token, std=0.02)
        return fresh

    @torch.no_grad()
    def tube_error(self, clip, ratio=0.9, seed=0):
        """Mean squared error on the task of the pre-training: the same places are hidden in all frames."""
        b, _, t, h, w = clip.shape
        per_t = (h // self.patch) * (w // self.patch)
        order = torch.rand(b, per_t, generator=torch.Generator().manual_seed(seed)).argsort(1).to(clip.device)
        shift = per_t * torch.arange(t // 2, device=clip.device)[:, None]
        n = round(per_t * (1 - ratio))
        visible, hidden = ((o[:, None] + shift).flatten(1).sort(1)[0] for o in (order[:, :n], order[:, n:]))
        target = self.encode_target(clip)
        target = target.gather(1, hidden[..., None].expand(-1, -1, target.shape[-1]))
        return (self.decode(self.encode(clip, visible), visible, hidden) - target).square().mean((1, 2))


def load_videomae(path, power=1):
    """ViT-L with decoder, from the file of Hugging Face; every tensor of the file must have a place."""
    from safetensors.torch import load_file
    model = VideoMAE()
    model.load_state_dict({rename(k): v for k, v in load_file(path).items()})
    model.power = power
    return model.eval().requires_grad_(False)
