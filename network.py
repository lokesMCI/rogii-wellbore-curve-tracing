"""A small U-Net predicting curve support and four ink classes."""
import torch
from torch import nn
from torch.nn import functional as F


def block(inputs, channels):
    return nn.Sequential(
        nn.Conv2d(inputs, channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(channels),
        nn.SiLU(inplace=True),
        nn.Conv2d(channels, channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(channels),
        nn.SiLU(inplace=True),
    )


class CurveNet(nn.Module):
    def __init__(self, base=16):
        super().__init__()
        widths = [base * m for m in (1, 2, 4, 6, 8)]
        self.down = nn.ModuleList(block(a, b) for a, b in zip([3] + widths, widths))
        self.up = nn.ModuleList(block(widths[i + 1] + widths[i], widths[i]) for i in range(3, -1, -1))
        self.head = nn.Conv2d(widths[0], 5, 1)

    def forward(self, x):
        features = []
        for i, layer in enumerate(self.down):
            if i:
                x = F.max_pool2d(x, 2)
            x = layer(x)
            features.append(x)
        for layer, skip in zip(self.up, reversed(features[:-1])):
            x = layer(torch.cat([F.interpolate(x, scale_factor=2), skip], dim=1))
        return self.head(x)


def objective(logits, bits):
    valid = (bits >= 128).float()
    target = torch.stack([(bits & mask) != 0 for mask in (15, 1, 2, 4, 8)], dim=1).float()
    valid = valid[:, None]
    logits = logits.float()
    pixel_loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    pixel_loss = (pixel_loss * valid * (1 + 3 * target)).sum() / (5 * valid.sum().clamp_min(1))
    pred = logits.sigmoid() * valid
    axes = (0, 2, 3)
    dice = (2 * (pred * target).sum(axes) + 1) / (pred.sum(axes) + (target * valid).sum(axes) + 1)
    return pixel_loss + 1 - 0.5 * (dice[0] + dice[1:].mean())
