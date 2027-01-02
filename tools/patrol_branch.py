"""A matched family of memory-bounded patrol encoders and compact students.

The teacher ingests four Depth Anything V2 feature taps computed offline.
Students use at most the 44 survey channels and a 0.5 m RGB crop. The
six-way branch is trained independently of the water specialist, which
remains fixed during the comparisons.
"""

from __future__ import annotations

import numpy as np
import torch
from fused_maps import OUTPUT, digest, read
from patrol_tokens import SIZES
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from train_alignment import Hierarchy
from train_shore import Shore

from bevflight.vision.urban_model import Gate

DIMS = {"small": 1536, "base": 3072, "large": 4096}
STUDENTS = ("extend", "patch", "distil", "patch-distil")
VISUAL = ("patch", "patch-distil")
SOFT = ("distil", "patch-distil")
BASE = OUTPUT / "joint"
BASIN = OUTPUT / "context"


def checked(folder):
    model = read(folder / "model.json")
    path = folder / ("water.safetensors" if folder == BASIN else "model.safetensors")
    if digest(path) != model["weights_sha256"]:
        raise ValueError("weights have changed " + str(folder))
    return load_file(path)


class Residual(nn.Module):
    """Map either token taps or the raw 10 by 10 RGB footprint to a cell."""

    def __init__(self, mode):
        super().__init__()
        self.tokens = mode in SIZES
        if self.tokens:
            self.encode = nn.Sequential(
                nn.Conv2d(DIMS[mode], 64, 1, groups=4, bias=False),
                nn.BatchNorm2d(64),
                nn.SiLU(),
                nn.Conv2d(64, 32, 1, bias=False),
                nn.BatchNorm2d(32),
                nn.SiLU(),
            )
        else:
            self.encode = nn.Sequential(
                nn.Conv2d(3, 24, 5, stride=5, bias=False),
                nn.BatchNorm2d(24),
                nn.SiLU(),
                Gate(24),
                nn.Conv2d(24, 32, 2, stride=2, bias=False),
                nn.BatchNorm2d(32),
                nn.SiLU(),
            )
        self.channel = nn.Sequential(nn.Conv2d(64, 32, 1), nn.Sigmoid())
        self.mix = nn.Sequential(Gate(32), nn.Dropout2d(0.08), nn.Conv2d(32, 32, 1))
        nn.init.zeros_(self.mix[-1].bias)
        nn.init.normal_(self.mix[-1].weight, std=0.01)

    def forward(self, first, extra):
        return self.join(first, self.encode(extra))

    def join(self, first, aux):
        gate = self.channel(torch.cat([first, aux], dim=1))
        return first + gate * self.mix(aux)


class Broad(Hierarchy):
    def __init__(self, mode, warm=False):
        if mode not in (*SIZES, *STUDENTS):
            raise ValueError("unknown training arm")
        super().__init__("joint")
        if warm:
            self.load_state_dict(checked(BASE), strict=True)
        del self.water
        self.extra = Residual(mode) if mode in (*SIZES, *VISUAL) else None

    def forward(self, x, extra=None):
        x = self.stem(x)
        if self.extra is not None:
            x = self.extra(x, extra)
        return self.predict(x)

    def predict(self, x):
        lo = self.fine(x)
        wide = F.interpolate(self.wide(lo), scale_factor=2, mode="bilinear", align_corners=False)
        z = self.merge(torch.cat([lo, wide], dim=1))
        return self.semantic(torch.cat([x, z], dim=1)), self.proximity(z)


class Combined(nn.Module):
    """Use a separately calibrated, frozen water head for all comparison arms."""

    def __init__(self, net, temperature):
        super().__init__()
        self.net = net
        self.wet = Shore("context")
        self.wet.load_state_dict(checked(BASIN))
        self.land_t = float(temperature)
        self.wet_t = float(read(BASIN / "model.json")["calibration"]["temperature"])

    def forward(self, x, extra=None):
        main = self.net(x, extra)[0]
        water = F.softmax(self.wet(x) / self.wet_t, dim=1)
        land = F.softmax(torch.cat([main[:, :3], main[:, 4:]], dim=1) / self.land_t, dim=1)
        land = land * water[:, :1]
        typed = water[:, 1:]
        return torch.cat((land[:, :3], typed.sum(1, keepdim=True), land[:, 3:]), dim=1), typed


def side_input(m, crop):
    """Already grid-aligned. Keep a single channel-last chunk in host memory."""
    if m in SIZES:
        return crop.astype(np.float32) / 32
    if m in VISUAL:
        return crop.astype(np.float32) / 127.5 - 1
    if crop is not None:
        raise ValueError("unexpected branch")
    return None
