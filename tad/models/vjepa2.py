"""Frozen V-JEPA 2 as a predictor of the future: error between the predicted and the real tokens of the later frames."""
import copy
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from tad.future import FutureModel

CODE = Path(__file__).resolve().parents[3] / "third_party" / "vjepa2"  # official code, commit 204698b


def official_code():
    # at the end of the path: the official repository also has a package called tests
    if str(CODE) not in sys.path:
        sys.path.append(str(CODE))


class VJEPA2(FutureModel):
    """Encoder of the context, encoder of the targets and predictor.

    The context is cut before the attention blocks, so its tokens cannot depend on the later frames. The model of
    Hugging Face encodes the whole window first and is not used for this reason."""
    targets_see_future = True

    def __init__(self, context, target, predictor, mask_token=0):
        super().__init__()
        self.context, self.target, self.predictor = context, target, predictor
        self.mask_token = mask_token

    def encode_context(self, clip, n_ctx):
        return self.context(clip, [self.split(clip, n_ctx)[0]])

    def encode_late(self, clip, n_ctx):
        return self.context(clip)[:, :self.split(clip, n_ctx)[0].shape[1]]

    def encode_whole(self, clip):
        return self.target(clip)

    def encode_target(self, clip, whole=None):
        """Tokens of the whole window, normalised as in the training loss (app/vjepa/train.py)."""
        z = self.encode_whole(clip) if whole is None else whole
        return F.layer_norm(z, z.shape[-1:])

    def context_targets(self, context, clip, n_ctx):
        return F.layer_norm(context, context.shape[-1:])

    def predict(self, context, clip, n_ctx, predictor=None):
        return (predictor or self.predictor)(context, *([m] for m in self.split(clip, n_ctx)), mask_index=self.mask_token)

    def fresh_predictor(self, seed):
        """The predictor before the training, with the official initialisation; its mask tokens are zero."""
        fresh = copy.deepcopy(self.predictor).cpu()
        torch.manual_seed(seed)
        fresh.apply(fresh._init_weights)
        fresh._rescale_blocks()
        for token in fresh.mask_tokens:
            token.data.zero_()
        return fresh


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
    model = VJEPA2(online, target, predictor, trained_mask_token(predictor.mask_tokens))
    return model.eval().requires_grad_(False)
