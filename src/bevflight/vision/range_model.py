"""A long-range compact encoder with learned photometric calibration."""

from __future__ import annotations

from math import pi

import torch
import torch.nn.functional as F
from torch import nn

from .advanced import GatedDeltaMemory, Pyramid
from .temporal import TemporalPredictor


class PhotometricStem(nn.Module):
    """Estimate a shared exposure and suppress noise only in locally flat areas.

    Predictions depend on RGB alone. During training an auxiliary loss uses
    the known augmentation parameters. No scene metadata enters the network.
    """

    def __init__(self):
        super().__init__()
        self.register_buffer(
            "omega", pi * torch.tensor([1.0, 2.0, 4.0, 8.0, 16.0]).view(1, 5, 1, 1, 1)
        )
        self.features = nn.Sequential(
            nn.Conv2d(36, 48, 1), nn.SiLU(), nn.Conv2d(48, 48, 1), nn.SiLU()
        )
        self.decode = nn.Sequential(nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 3))
        self.params = None

    def forward(self, x):
        # Local variance distinguishes a noisy flat roof from a material edge.
        avg = F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
        variance = (
            F.avg_pool2d(x.square(), 3, 1, 1, count_include_pad=False) - avg.square()
        ).clamp_min(0)
        sample = x[:, :, 1::4, 1::4]
        angles = sample[:, None] * self.omega
        features = self.features(
            torch.cat(
                (
                    sample,
                    angles.cos().flatten(1, 2),
                    angles.sin().flatten(1, 2),
                    torch.sqrt(variance[:, :, 1::4, 1::4] + 1e-7) * 10,
                ),
                1,
            )
        )
        dot = torch.cat((features.mean((2, 3)), features.amax((2, 3))), 1)
        params = self.decode(dot)
        if self.training:
            self.params = params
        gain = 1 + 0.14 * params[:, 0:1, None, None].tanh()
        bias = 0.03 * params[:, 1:2, None, None].tanh()
        sigma = 0.024 * params[:, 2:3, None, None].sigmoid()
        allow = (sigma.square() + 1e-6) * 2.0
        local = variance.mean(1, keepdim=True)
        strength = 1 / (1 + ((local / allow).clamp_max(50)) ** 3)
        smooth = x + strength * (avg - x)
        return ((smooth - 0.45 - bias) / gain + 0.45).clamp(0, 1)


class RangePyramid(Pyramid):
    def __init__(self, gated=True):
        super().__init__(gated)
        self.adapter = PhotometricStem()
        # Pointwise colour evidence should not depend on the other views in a batch.
        for block in self.colour:
            block[1] = nn.Identity()

    def heads(self, dense):
        return self.semantic(dense), 256.0 * self.depth(dense).sigmoid().squeeze(1)


def range_network(arch):
    if arch not in ("range", "range-gate", "range-delta"):
        raise ValueError("unknown range architecture")
    net = TemporalPredictor(RangePyramid(gated=arch != "range"))
    if arch == "range-delta":
        net.gate = None
        net.memory = GatedDeltaMemory()
    return net
