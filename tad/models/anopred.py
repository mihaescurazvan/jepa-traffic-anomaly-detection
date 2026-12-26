"""Future frame prediction of Liu et al. (2018): U-Net generator, patch discriminator and the four losses.

Written from the paper; the details missing there (2x2 deconvolutions, mean instead of sum in the losses, layers of the
discriminator) follow the official code, StevenLiuWen/ano_pred_cvpr2018."""
import torch
from torch import nn


def double(n, m):
    return nn.Sequential(nn.Conv2d(n, m, 3, padding=1), nn.ReLU(inplace=True),
                         nn.Conv2d(m, m, 3, padding=1), nn.ReLU(inplace=True))


class Generator(nn.Module):
    """(B, frames - 1, 3, H, W) -> the next frame, (B, 3, H, W), in [-1, 1]."""

    def __init__(self, frames=5):
        super().__init__()
        width = [64, 128, 256, 512]
        self.down = nn.ModuleList(double(n, m) for n, m in zip([3 * (frames - 1), *width], width))
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList(nn.Sequential(nn.ConvTranspose2d(2 * n, n, 2, stride=2), nn.ReLU(inplace=True))
                                for n in width[-2::-1])
        self.merge = nn.ModuleList(double(2 * n, n) for n in width[-2::-1])
        self.out = nn.Conv2d(64, 3, 3, padding=1)
        self.apply(init)

    def forward(self, x):
        x, skip = x.flatten(1, 2), []
        for i, block in enumerate(self.down):
            x = block(x if i == 0 else self.pool(x))
            skip.append(x)
        for up, merge, s in zip(self.up, self.merge, skip[-2::-1]):
            x = merge(torch.cat([s, up(x)], 1))
        return torch.tanh(self.out(x))


class CopyLast(nn.Module):
    """Reference without training: the next frame is the last one seen."""

    def forward(self, x):
        return x[:, -1]


class Discriminator(nn.Module):
    """(B, 3, H, W) -> one probability per patch."""

    def __init__(self):
        super().__init__()
        def conv(n, m, stride):
            return nn.Conv2d(n, m, 4, stride=stride, padding=2, padding_mode="reflect")
        self.net = nn.Sequential(conv(3, 128, 2), nn.LeakyReLU(0.2), conv(128, 256, 2), nn.LeakyReLU(0.2),
                                 conv(256, 512, 2), nn.LeakyReLU(0.2), conv(512, 512, 1), nn.LeakyReLU(0.2),
                                 conv(512, 1, 1), nn.Sigmoid())
        self.apply(init)

    def forward(self, x):
        return self.net(x)


def init(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.xavier_uniform_(m.weight)
        nn.init.zeros_(m.bias)


class Flow(nn.Module):
    """Frozen RAFT. The flow is expressed in pixels of a 512x384 image, the size used by the official code, so that the
    weight of the flow loss keeps its meaning."""

    def __init__(self, weights):
        super().__init__()
        from torchvision.models.optical_flow import raft_large
        self.net = raft_large(weights=None)
        self.net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.requires_grad_(False)
        self.eval()

    def forward(self, a, b):
        h, w = a.shape[-2:]
        return self.net(a, b)[-1] * a.new_tensor([512 / w, 384 / h])[:, None, None]


def gradient_loss(output, target):
    def edges(x, dim):
        return x.diff(dim=dim).abs()
    return sum((edges(output, d) - edges(target, d)).abs().mean() for d in (-1, -2))


def generator_losses(output, x, cfg, flow=None, disc=None):
    """{term: value before weighting}; a term of weight 0 is not computed."""
    target, last = x[:, -1], x[:, -2]
    terms = {"intensity": ((output - target) ** 2).mean()}
    if cfg["w_gradient"]:
        terms["gradient"] = gradient_loss(output, target)
    if cfg["w_flow"]:
        with torch.no_grad():
            real = flow(last, target)
        terms["flow"] = (flow(last, output) - real).abs().mean()
    if cfg["w_adversarial"]:
        terms["adversarial"] = 0.5 * ((disc(output) - 1) ** 2).mean()
    return terms


def discriminator_loss(disc, output, target):
    return 0.5 * ((disc(target) - 1) ** 2).mean() + 0.5 * (disc(output.detach()) ** 2).mean()


@torch.no_grad()
def squared_error(model, x):
    """(B, 1, H, W): error of the predicted frame, mean of the colours, for pixels in [0, 1]."""
    return (((model(x[:, :-1]) - x[:, -1]) / 2) ** 2).mean(1, keepdim=True)
