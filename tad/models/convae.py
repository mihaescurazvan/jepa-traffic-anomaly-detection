"""Convolutional autoencoder of Hasan et al. (2016) for a stack of gray frames, in the variant of the DoTA code."""
import torch
from torch import nn


def block(layer, channels):
    return nn.Sequential(layer, nn.BatchNorm2d(channels), nn.ReLU(inplace=True))


def double(channels):
    """Learned upsampling from n to 2n + 1."""
    return nn.ConvTranspose2d(channels, channels, 2, stride=2, dilation=2)


class ConvAE(nn.Module):
    """(B, frames, 227, 227) -> the same shape; the code has 128 x 13 x 13 values."""

    def __init__(self, frames=10):
        super().__init__()
        self.encoder = nn.Sequential(
            block(nn.Conv2d(frames, 512, 11, stride=4), 512), nn.MaxPool2d(2),
            block(nn.Conv2d(512, 256, 5, padding=2), 256), nn.MaxPool2d(2),
            block(nn.Conv2d(256, 128, 3, padding=1), 128))
        self.decoder = nn.Sequential(
            block(nn.ConvTranspose2d(128, 128, 3, padding=1), 128), double(128),
            block(nn.ConvTranspose2d(128, 256, 3, padding=1), 256), double(256),
            block(nn.ConvTranspose2d(256, 512, 5, padding=2), 512),
            nn.ConvTranspose2d(512, frames, 11, stride=4))
        self.apply(init)

    def forward(self, x):
        return self.decoder(self.encoder(x))


def init(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.xavier_normal_(m.weight)
        nn.init.constant_(m.bias, 0.1)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, 0.001)
        nn.init.constant_(m.bias, 0.001)


def reconstruction_loss(output, x):
    """Half the squared error, summed over a window and averaged over the batch."""
    return 0.5 * ((output - x) ** 2).sum((1, 2, 3)).mean()


@torch.no_grad()
def squared_error(model, x):
    """(B, frames, H, W); the output is limited to the range of the pixels, as in the official test."""
    return (model(x).clamp(0, 1) - x) ** 2
