"""Small RGB model for map-supervised semantics and pitch centres."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def layer(cin, cout, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.SiLU()
    )


class CityNet(nn.Module):
    """Dense classes and a separate centre heatmap for adjacent pitches."""

    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(layer(3, 16), layer(16, 16))
        self.block1 = nn.Sequential(layer(16, 24, 2), layer(24, 24))
        self.block2 = nn.Sequential(layer(24, 40, 2), layer(40, 40))
        self.block3 = nn.Sequential(layer(40, 64, 2), layer(64, 64), layer(64, 64))
        self.context = nn.Sequential(layer(64, 72, 2), layer(72, 72), layer(72, 64))
        self.up3 = layer(128, 48)
        self.up2 = layer(88, 40)
        self.up1 = layer(64, 24)
        self.decode = nn.Sequential(layer(40, 24), nn.Conv2d(24, 6, 1))
        self.center = nn.Sequential(layer(40, 24), nn.Conv2d(24, 1, 1))

    def forward(self, rgb):
        def join(lo, hi):
            return torch.cat(
                (F.interpolate(lo, size=hi.shape[-2:], mode="bilinear", align_corners=False), hi),
                1,
            )

        a = self.local((rgb - 0.32) * 5)
        b = self.block1(a)
        c = self.block2(b)
        d = self.block3(c)
        u = self.up3(join(self.context(d), d))
        v = self.up2(join(u, c))
        w = self.up1(join(v, b))
        y = self.decode(join(w, a))
        h = F.interpolate(self.center(v), size=a.shape[-2:], mode="bilinear", align_corners=False)
        return y, h[:, 0]
