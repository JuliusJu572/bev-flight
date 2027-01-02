"""Onboard pixel refinement with and without a five-frame 2.5D conditioning branch."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from bevflight.vision.advanced import GatedAttention
from bevflight.vision.pixel_head import WIDTH
from bevflight.vision.urban_model import Gate, conv

DESIGNS = ("image", "range", "attention")


class Head(nn.Module):
    """Make the range column projection optional and learn when to trust it.

    Predict a distribution of optical depths around a residual estimate.
    The scale output is trained against absolute residuals under a Laplace
    likelihood. It is an internal confidence feature, not a safety radius.
    """

    def __init__(self, design):
        super().__init__()
        if design not in DESIGNS:
            raise ValueError("unknown variant")
        mask = torch.ones(1, WIDTH, 1, 1)
        if design == "image":
            mask[:, 22:35] = 0
            mask[:, 42:44] = 0
        self.register_buffer("mask", mask)
        self.stem = nn.Sequential(
            nn.Conv2d(WIDTH, 32, 1, bias=False), nn.BatchNorm2d(32), nn.SiLU()
        )
        self.fine = nn.Sequential(conv(32, 24), Gate(24))
        self.mid = nn.Sequential(conv(24, 32, 2), Gate(32), Gate(32, 2))
        self.low = nn.Sequential(conv(32, 48, 2), Gate(48), Gate(48, 2))
        self.attention = GatedAttention(48, heads=3) if design == "attention" else None
        self.merge = nn.Sequential(conv(80, 32), Gate(32))
        self.output = nn.Sequential(conv(88, 32), Gate(32), nn.Conv2d(32, 9, 1))
        nn.init.zeros_(self.output[-1].bias)
        nn.init.normal_(self.output[-1].weight, std=0.014)

    @staticmethod
    def up(x):
        return F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)

    def forward(self, x):
        x = x * self.mask
        stem = self.stem(x)
        fine = self.fine(stem)
        mid = self.mid(fine)
        low = self.low(mid)
        if self.attention is not None:
            small = F.avg_pool2d(low, 2)
            tokens = small.flatten(2).transpose(1, 2)
            delta = self.attention(tokens) - tokens
            low = low + self.up(delta.transpose(1, 2).reshape_as(small))
        merge = self.merge(torch.cat([mid, self.up(low)], dim=1))
        out = self.output(torch.cat([stem, fine, self.up(merge)], dim=1))
        logits = out[:, :7] + 0.42 * torch.log(0.001 + x[:, 1:8])
        base = 100 * x[:, 0:1]
        # Bounded log correction preserves positivity. Exact measured anchors
        # are kept. Report localization separately on pixels without an anchor.
        corrected = (base.clamp(min=1) * torch.exp(0.75 * torch.tanh(out[:, 7:8] * 0.18))).clamp(
            1, 245
        )
        measured = x[:, 37:38]
        depth = corrected * (1 - measured) + measured * x[:, 12:13] * 100
        scale = 0.18 + (0.25 + 0.045 * base) * torch.exp(2.8 * torch.tanh(out[:, 8:9] * 0.36))
        return logits, depth, scale


def objective(pred, x, z, y, weights):
    logits, d, b = pred
    p = logits.softmax(1)
    truth = F.one_hot(y.long(), 7).permute(0, 3, 1, 2).float()
    overlap = (p * truth).sum((0, 2, 3))
    dice = (2 * overlap + 0.5) / ((p + truth).sum((0, 2, 3)) + 0.5)
    ce = F.cross_entropy(logits, y.long(), weight=weights)
    semantics = ce + 0.40 * (1 - dice[:6].mean())
    valid = ((z > 0) & (x[:, 37] < 0.5)).float()
    norm = valid.sum().clamp_min(1)
    err = (d[:, 0] - z).abs()
    abs_rel = (err / z.clamp_min(2) * valid).sum() / norm
    std = b[:, 0].clamp(0.18, 50.0)
    robust = ((err / std + torch.log(std)) * valid).sum() / norm
    log_residual = torch.log(d[:, 0].clamp_min(1.0)) - torch.log(z.clamp_min(1.0))
    gradient = 0.0
    for axis in (-1, -2):
        diff = torch.diff(log_residual, dim=axis)
        keep = valid.narrow(axis, 1, diff.shape[axis]) * valid.narrow(axis, 0, diff.shape[axis])
        gradient = gradient + (diff.abs() * keep).sum() / norm
    return semantics + 2.7 * abs_rel + 0.16 * robust + 0.26 * gradient
