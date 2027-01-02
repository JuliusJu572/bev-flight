"""A residual camera head for small surfaces in the two on-board views.

The first model is the trained square field-of-view decoder. The second
stage can access its six classes plus sky, its distance and confidence,
the raw camera image, the same sparse range channels, and optionally the
frozen image tokens. A bounded gate corrects the shared class logits.
A separate conditional head can disagree with those weak water labels.
"""

from __future__ import annotations

import torch
from name_model import criterion
from square_model import Square, losses, projection
from torch import nn
from torch.nn import functional as F

from bevflight.vision.pixel_head import WIDTH
from bevflight.vision.urban_model import Gate, conv


class SurfaceCamera(nn.Module):
    def __init__(self, variant):
        super().__init__()
        if variant not in ("small", "pupil"):
            raise ValueError("unknown camera encoder")
        self.external = variant == "small"
        self.initial = Square(variant)
        self.texture = nn.Sequential(
            nn.Conv2d(3, 16, 5, 5, bias=False), nn.BatchNorm2d(16), nn.SiLU(), Gate(16)
        )
        self.recognition = nn.Sequential(projection(WIDTH + 10, 24), Gate(24))
        self.fine = nn.Sequential(conv(40, 32), Gate(32, 2))
        self.mid = nn.Sequential(conv(32, 40, 2), Gate(40), Gate(40, 2))
        self.low = nn.Sequential(conv(40, 56, 2), Gate(56), Gate(56, 2))
        if self.external:
            self.projection = nn.Sequential(projection(1536, 64), Gate(64), projection(64, 56))
        self.spatial = nn.Sequential(Gate(56, 2), Gate(56, 3), Gate(56))
        self.context = nn.Sequential(projection(96, 40), Gate(40))
        self.detail = nn.Sequential(projection(88, 32), conv(32, 32), Gate(32))
        self.refine = nn.Conv2d(32, 8, 1)
        self.subtypes = nn.Conv2d(32, 4, 1)
        self.binary = nn.Conv2d(40, 1, 1)
        nn.init.zeros_(self.refine.weight)
        nn.init.zeros_(self.refine.bias)

    @staticmethod
    def up(x):
        return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

    def forward(self, x, rgb, tokens=None):
        base, d, b, q = self.initial(x, rgb, tokens)
        shared = torch.cat((base.softmax(1), d / 100, b.clamp_max(25) / 10, q.sigmoid()), 1)
        image = self.texture(rgb)
        features = self.recognition(torch.cat((x, shared), 1))
        fine = self.fine(torch.cat((image, features), 1))
        mid = self.mid(fine)
        coarse = self.low(mid)
        if self.external:
            coarse = coarse + self.projection(tokens)
        top = self.spatial(coarse)
        joined = self.context(torch.cat((mid, self.up(top)), 1))
        detail = self.detail(torch.cat((image, fine, self.up(joined)), 1))
        proposal = self.refine(detail)
        out = base + proposal[:, 7:8].sigmoid() * proposal[:, :7]
        return out, d, b, q, self.subtypes(detail), self.up(self.binary(joined))


def objective(out, x, z, y, labels, semantic_weight, subtype_weight, tutor=None):
    # Preserve the same geometric loss and the exact sparse distance anchors.
    broad = losses(out[:4], x, z, y, semantic_weight)
    finer = criterion(out[4:], labels, subtype_weight)
    im = out[0].softmax(1)[:, 3:5]
    truth = torch.stack(((y == 3).float(), (y == 4).float()), 1)
    # Focus the overlap term on actual water and road patches. Missing
    # classes still have the same cross-entropy penalty for false positives.
    size = truth.sum((2, 3))
    weight = (size / 36).clamp(0, 1)
    dice = (2 * (im * truth).sum((2, 3)) + 1) / (im.sum((2, 3)) + size + 1)
    extra = ((1 - dice) * weight).sum() / weight.sum().clamp_min(1)
    value = broad + 0.42 * finer + 0.32 * extra
    if tutor is not None:
        for src, truth, logits in ((tutor[:, :7], y, out[0]), (tutor[:, 7:], labels, out[4])):
            t = 1.4
            p = (src / t).softmax(1)
            agree = p.gather(1, truth.long()[:, None])[:, 0]
            log = (logits / t).log_softmax(1)
            kl = (p * (p.clamp_min(1e-7).log() - log)).sum(1)
            value = value + 0.28 * t * t * (agree * kl).mean()
    return value
