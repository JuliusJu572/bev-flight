"""High-resolution dual-view study. The deployed version needs no frozen ViT."""

from __future__ import annotations

import torch
from pair_model import objective
from torch import nn
from torch.nn import functional as F

from bevflight.vision.advanced import GatedAttention
from bevflight.vision.pixel_head import WIDTH
from bevflight.vision.urban_model import Gate, conv

MODES = ("small", "native", "pupil")


def projection(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o), nn.SiLU())


class Square(nn.Module):
    """Recover optical depth from a gated set of imperfect metric measurements.

    Candidates come from the compact first stage, the two sparse depth
    interpolants and the first intersection of the five-frame height field.
    A free log correction handles slopes and vertical walls. None of the
    learned predictions modify the measured sparse anchor rays.
    """

    def __init__(self, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError("unknown design")
        self.external = mode == "small"
        self.geom = projection(WIDTH, 32)
        self.camera = nn.Sequential(
            nn.Conv2d(3, 24, 5, 5, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(),
            Gate(24),
        )
        self.fine = nn.Sequential(conv(56, 32), Gate(32), Gate(32, 2))
        self.halfres = nn.Sequential(conv(32, 48, 2), Gate(48), Gate(48, 2))
        self.lower = nn.Sequential(conv(48, 64, 2), Gate(64), Gate(64, 2))
        if self.external:
            self.side = nn.Sequential(projection(1536, 96), Gate(96), projection(96, 64))
            self.mix = projection(128, 64)
        self.attention = GatedAttention(64, heads=4)
        self.context = nn.Sequential(Gate(64, 2), Gate(64))
        self.decode = nn.Sequential(conv(112, 48), Gate(48))
        self.head = nn.Sequential(
            projection(32 + 24 + 32 + 48, 48), conv(48, 40), Gate(40), nn.Conv2d(40, 14, 1)
        )
        nn.init.zeros_(self.head[-1].bias)
        nn.init.normal_(self.head[-1].weight, std=0.02)

    @staticmethod
    def up(x):
        return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

    def forward(self, x, rgb, tokens=None):
        image = self.camera(rgb)
        rough = self.geom(x)
        fine = self.fine(torch.cat([rough, image], 1))
        mid = self.halfres(fine)
        low = self.lower(mid)
        if self.external:
            low = self.mix(torch.cat([low, self.side(tokens)], 1))
        small = F.avg_pool2d(low, 2)
        z = small.flatten(2).transpose(1, 2)
        detail = (self.attention(z) - z).transpose(1, 2).reshape_as(small)
        low = self.context(low + self.up(detail))
        decode = self.decode(torch.cat([mid, self.up(low)], 1))
        y = self.head(torch.cat([image, rough, fine, self.up(decode)], 1))
        logits = y[:, :7] + 0.28 * torch.log(0.001 + x[:, 1:8])
        base = x[:, 0:1].clamp(0.01, 2.45) * 100
        proposals = torch.cat([base, x[:, 11:13] * 100, x[:, 22:23] * 100], 1)
        # In the simulator a depth of zero means a ray with no measured surface.
        # Initial preference for image depth must be learnable and finite.
        bias = torch.cat([torch.ones_like(base) * 2.5, torch.zeros_like(proposals[:, 1:])], 1)
        wt = (y[:, 7:11] + bias - 30 * (proposals <= 0).float()).softmax(1)
        d = (wt * proposals).sum(1, keepdim=True)
        d = (d * torch.exp(0.6 * torch.tanh(y[:, 11:12] * 0.18))).clamp(1, 245)
        sample = x[:, 37:38]
        d = d * (1 - sample) + sample * x[:, 12:13] * 100
        scale = 0.10 + (0.15 + 0.04 * base) * torch.exp(3.2 * torch.tanh(y[:, 12:13] * 0.36))
        # Logit for the probability a valid foreground ray lies within 5 m in 3-D.
        return logits, d, scale, y[:, 13:14]


def losses(out, x, z, y, weights, teacher=None):
    logits, depth, scale, validity = out
    d = depth[:, 0]
    valid = ((z > 0) & (x[:, 37] < 0.5)).float()
    norm = valid.sum().clamp_min(1)
    distance = (d - z).abs() * torch.linalg.vector_norm(x[:, 14:17], dim=1)
    is_close = (distance.detach() <= 5).float()
    calibration = F.binary_cross_entropy_with_logits(validity[:, 0], is_close, reduction="none")
    # Log error in metres addresses costly surface switches as well as AbsRel.
    extra = 0.13 * calibration + 0.18 * torch.log1p(distance)
    loss = objective((logits, depth, scale), x, z, y, weights) + (extra * valid).sum() / norm
    if teacher is not None:
        t = 1.65
        soft = (teacher[:, :7] / t).softmax(1)
        target = teacher[:, 7]
        # A high-entropy teacher provides little semantic guidance. Fit the true class
        # in every pixel, then add a bounded soft objective only on the training tiles.
        prob = soft.gather(1, y.long()[:, None])[:, 0]
        kl = (soft * (torch.log(soft.clamp_min(1e-7)) - (logits / t).log_softmax(1))).sum(1)
        keep = (target - z).abs() < 0.04 * z
        imitation = ((d - target).abs() / z.clamp_min(2) * valid * keep.float()).sum() / norm
        loss = loss + 0.48 * t * t * (kl * prob).mean() + 0.8 * imitation
    return loss
