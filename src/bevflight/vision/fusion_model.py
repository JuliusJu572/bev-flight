"""Compact gated decoder for joint temporal and spatial evidence."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .fusion import CHANNELS
from .urban_model import Gate, conv


class FusionHead(nn.Module):
    """Learn when to trust the first two stages and when to use context.

    A skip from the measured-column probabilities protects the base on weak
    patches. The learned gate is specific to each cell. Z is never decoded.
    """

    def __init__(self, width=24):
        super().__init__()
        a, b, c = width, 3 * width // 2, 2 * width
        self.local = nn.Sequential(
            nn.Conv2d(CHANNELS, a, 1, bias=False), nn.BatchNorm2d(a), nn.SiLU(), Gate(a), Gate(a)
        )
        self.mid = nn.Sequential(conv(a, b, 2), Gate(b), Gate(b, 2))
        self.far = nn.Sequential(conv(b, c, 2), Gate(c), Gate(c, 2), Gate(c))
        self.up = nn.Sequential(conv(c + b, b), Gate(b))
        self.classify = nn.Sequential(
            conv(b + a, a), Gate(a), nn.Dropout2d(0.05), nn.Conv2d(a, 7, 1)
        )

    @staticmethod
    def join(x, y):
        return torch.cat(
            (x, F.interpolate(y, scale_factor=2.0, mode="bilinear", align_corners=False)), 1
        )

    def forward(self, x):
        fine = self.local(x)
        medium = self.mid(fine)
        context = self.far(medium)
        wide = self.up(self.join(medium, context))
        out = self.classify(self.join(fine, wide))
        gate = torch.sigmoid(out[:, 6:7])
        prior = torch.log(x[:, 1:7].clamp(min=0.002))
        return (1.0 - gate) * prior + gate * out[:, :6]
