"""Small decoder from the features of V-JEPA 2 to pixels, only for figures.

It is trained on the features of real frames and then applied to the predicted ones, as in the V-JEPA 2 paper."""
from torch import nn


class Residual(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.net = nn.Sequential(nn.GroupNorm(8, n), nn.GELU(), nn.Conv2d(n, n, 3, padding=1),
                                 nn.GroupNorm(8, n), nn.GELU(), nn.Conv2d(n, n, 3, padding=1))

    def forward(self, x):
        return x + self.net(x)


def double(n, m):
    return nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(n, m, 3, padding=1), Residual(m))


class FeatureDecoder(nn.Module):
    """(B, 16, 16, 1024) features of a tubelet -> (B, 3, 128, 128), its second frame, about in [0, 1]."""

    def __init__(self, dim=1024):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(dim, 384, 1), Residual(384), Residual(384), double(384, 256), double(256, 128),
                                 double(128, 64), nn.GroupNorm(8, 64), nn.GELU(), nn.Conv2d(64, 3, 3, padding=1))

    def forward(self, z):
        return self.net(z.permute(0, 3, 1, 2))
