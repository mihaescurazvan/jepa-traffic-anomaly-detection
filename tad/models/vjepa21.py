"""Frozen V-JEPA 2.1 ViT-L as an encoder only: its published predictor imitates the features of the ViT-G teacher, not
those of this encoder, so it gives no surprise."""
import torch

from tad.models.vjepa2 import VJEPA2, official_code

KEY = "ema_encoder"     # the published weights: the moving average of the distilled encoder


class VJEPA21(VJEPA2):
    """The same weights encode the context and the targets. The later frames are removed before the attention blocks."""
    predicts = False

    def __init__(self, encoder):
        super().__init__(encoder, encoder, None)


def load_vjepa21(path):
    """From the official checkpoint or from a copy that holds only the weights under KEY."""
    official_code()
    from src.hub.backbones import _clean_backbone_key, vjepa2_1_vit_large_384
    weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)[KEY]
    # 384 px is only the default grid: the positions follow the size of the input
    encoder = vjepa2_1_vit_large_384(pretrained=False)[0]
    encoder.load_state_dict(_clean_backbone_key(dict(weights)), strict=True)
    return VJEPA21(encoder).eval().requires_grad_(False)
