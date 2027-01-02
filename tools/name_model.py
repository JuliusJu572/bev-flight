"""Weakly supervised surface names on original paired camera crops."""

from __future__ import annotations

import torch
from square_model import projection
from torch import nn
from torch.nn import functional as F

from bevflight.vision.pixel_head import WIDTH
from bevflight.vision.urban_model import Gate, conv


class WaterNames(nn.Module):
    """Recognize small basins at full scale and give the classifier spatial context."""

    def __init__(self):
        super().__init__()
        self.photo = nn.Sequential(
            nn.Conv2d(3, 16, 5, 5, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(),
            Gate(16),
        )
        self.geometry = projection(WIDTH, 24)
        self.detail = nn.Sequential(conv(40, 32), Gate(32), Gate(32, 2))
        self.next = nn.Sequential(conv(32, 40, 2), Gate(40), Gate(40, 2))
        self.lower = nn.Sequential(conv(40, 56, 2), Gate(56), Gate(56, 2), Gate(56, 3))
        self.context = nn.Sequential(conv(96, 40), Gate(40))
        self.decode = nn.Sequential(
            projection(88, 32), conv(32, 24), Gate(24), nn.Conv2d(24, 4, 1)
        )
        self.wet = nn.Conv2d(40, 1, 1)

    def forward(self, x, rgb):
        def up(t):
            return F.interpolate(t, scale_factor=2, mode="bilinear", align_corners=False)

        pic = self.photo(rgb)
        full = self.detail(torch.cat((self.geometry(x), pic), 1))
        mid = self.next(full)
        pooled = self.context(torch.cat((mid, up(self.lower(mid))), 1))
        scores = self.decode(torch.cat((pic, full, up(pooled)), 1))
        return scores, up(self.wet(pooled))


def criterion(pred, y, weights):
    """Rare-category risk, instance-level overlap and a collapsed water head.

    A 5 m polygon is not an exact silhouette. Retain near-boundary supervision
    but assign less weight to both sides of a mixed land-water boundary.
    """
    logits, wet = pred
    one = F.one_hot(y.long(), 4).permute(0, 3, 1, 2).float()
    actual = 1.0 - one[:, 0]
    edges = F.avg_pool2d(actual[:, None], 3, 1, 1)[:, 0]
    steady = 1.0 - 2.0 * edges * (1.0 - edges)
    w = (one * weights[None, :, None, None]).sum(1) * steady
    log = logits.log_softmax(1)
    main = (-(one * log).sum(1) * w).sum() / w.sum().clamp_min(1)
    p = log.exp()[:, 1:]
    y1 = one[:, 1:]
    size = y1.sum((2, 3))
    dice = (2 * (p * y1).sum((2, 3)) + 2) / (p.sum((2, 3)) + size + 2)
    weight = (size / 20.0).clamp(0, 1)
    overlap = ((1 - dice) * weight).sum() / weight.sum().clamp_min(1)
    binary = F.binary_cross_entropy_with_logits(wet[:, 0], actual, reduction="none")
    m = steady * (1 + 3.0 * actual)
    broad = (binary * m).sum() / m.sum().clamp_min(1)
    return main + 0.48 * overlap + 0.38 * broad
