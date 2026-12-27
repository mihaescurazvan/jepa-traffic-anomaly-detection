"""Frozen V-JEPA 2 as a predictor of the future: error between the predicted and the real tokens of the later frames."""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

CODE = Path(__file__).resolve().parents[3] / "third_party" / "vjepa2"  # official code, commit 204698b
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)               # app/vjepa/transforms.py


def official_code():
    # at the end of the path: the official repository also has a package called tests
    if str(CODE) not in sys.path:
        sys.path.append(str(CODE))


class FuturePredictor(nn.Module):
    """Encoder of the context, encoder of the targets and predictor.

    The context is cut before the attention blocks, so its tokens cannot depend on the later frames. The model of
    Hugging Face encodes the whole window first and is not used for this reason."""

    def __init__(self, context, target, predictor, mask_token=0):
        super().__init__()
        self.context, self.target, self.predictor = context, target, predictor
        self.mask_token = mask_token

    def split(self, clip, n_ctx):
        """Positions of the context tokens and of the future tokens."""
        b, _, t, h, w = clip.shape
        if h != w:
            raise ValueError("the official predictor places the tokens on a square grid")
        if n_ctx % 2 or t % 2 or not 0 < n_ctx < t:
            raise ValueError("a token covers two frames")
        per_t = (h // self.context.patch_size) * (w // self.context.patch_size)
        ids = torch.arange(per_t * t // 2, device=clip.device).expand(b, -1)
        return ids[:, :per_t * n_ctx // 2], ids[:, per_t * n_ctx // 2:]

    def encode_context(self, clip, n_ctx):
        return self.context(clip, [self.split(clip, n_ctx)[0]])

    def encode_target(self, clip):
        """Tokens of the whole window, normalised as in the training loss (app/vjepa/train.py)."""
        z = self.target(clip)
        return F.layer_norm(z, z.shape[-1:])

    def predict(self, context, clip, n_ctx):
        return self.predictor(context, *([m] for m in self.split(clip, n_ctx)), mask_index=self.mask_token)

    @torch.no_grad()
    def errors(self, clip, n_ctx):
        """clip: (B, 3, T, H, W), normalised. {name: (B, future tubelets, h, w)}, mean absolute error of each token.

        surprise: the predictor. copy: the last context tubelet, encoded without the future, repeated.
        copy_seen: the same tubelet taken from the targets, which have seen the future; favours the copy."""
        b, side = len(clip), clip.shape[-1] // self.context.patch_size
        context, target = self.encode_context(clip, n_ctx), self.encode_target(clip)
        future = target[:, context.shape[1]:]
        last = slice(context.shape[1] - side ** 2, context.shape[1])
        repeat = (1, future.shape[1] // side ** 2, 1)
        guess = {"surprise": self.predict(context, clip, n_ctx),
                 "copy": F.layer_norm(context[:, last], context.shape[-1:]).repeat(repeat),
                 "copy_seen": target[:, last].repeat(repeat)}
        return {k: (g - future).abs().mean(-1).view(b, -1, side, side) for k, g in guess.items()}


def normalise(frames):
    """(B, T, 3, H, W) uint8 -> (B, 3, T, H, W) with the statistics of the pre-training."""
    mean, std = (torch.tensor(v, device=frames.device).view(3, 1, 1) for v in (MEAN, STD))
    return ((frames.float() / 255 - mean) / std).transpose(1, 2)


def trained_mask_token(tokens):
    """The predictor has 10 mask tokens, all zero at the start; the training used only one of them."""
    used = [i for i, t in enumerate(tokens) if t.abs().max() > 0]
    if len(used) != 1:
        raise ValueError(f"expected one trained mask token, found {used}")
    return used[0]


def load_vjepa2(path, context="encoder"):
    """ViT-L from the official checkpoint. context: weights that encode the context, "encoder" (as in the training)
    or "target_encoder" (its moving average, which always gives the targets)."""
    official_code()
    from src.hub.backbones import _clean_backbone_key, vjepa2_vit_large
    weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)

    def fill(model, key):
        result = model.load_state_dict(_clean_backbone_key(dict(weights[key])), strict=False)
        # the rotary positions replace the stored table of positions
        if result.missing_keys or any("pos_embed" not in k for k in result.unexpected_keys):
            raise ValueError(f"{path}, {key}: {result}")
        return model

    target, predictor = vjepa2_vit_large(pretrained=False)
    fill(target, "target_encoder"), fill(predictor, "predictor")
    online = target if context == "target_encoder" else fill(vjepa2_vit_large(pretrained=False)[0], context)
    model = FuturePredictor(online, target, predictor, trained_mask_token(predictor.mask_tokens))
    return model.eval().requires_grad_(False)
