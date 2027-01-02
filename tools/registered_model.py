"""Small multiscale update of the five-frame readout, with matched ablations."""

import torch
from column_model import Reader
from torch import nn
from torch.nn import functional as F

from bevflight.vision.fusion import CHANNELS
from bevflight.vision.semantic_bank import EXTRA
from bevflight.vision.urban_model import Gate, conv

MODES = ("geometry", "current", "temporal")


class SurfaceReadout(Reader):
    """Keep the base geometry reader and learn a bounded optical residual."""

    def __init__(self, mode="temporal"):
        super().__init__()
        if mode not in MODES:
            raise ValueError("unknown optical history")
        self.mode = mode
        self.optical = nn.Sequential(
            nn.Conv2d(EXTRA, 24, 1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(),
            Gate(24),
            Gate(24, 2),
        )
        self.mix = nn.Sequential(
            nn.Conv2d(32 + 24, 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(),
            Gate(48),
            nn.Conv2d(48, 64, 1),
        )
        self.geometry = nn.Sequential(conv(48, 64, 2), Gate(64, 2), Gate(64, 3))
        self.refine = nn.Sequential(conv(64 + 48, 48), Gate(48, 2), Gate(48))
        self.conditional = nn.Sequential(conv(48 + 32, 32), Gate(32, 2), nn.Conv2d(32, 4, 1))
        # Start exactly at the old function before updating any layers.
        nn.init.zeros_(self.mix[-1].weight)
        nn.init.zeros_(self.mix[-1].bias)
        nn.init.zeros_(self.conditional[-1].weight)
        nn.init.zeros_(self.conditional[-1].bias)

    def forward(self, x):
        base = x[:, :CHANNELS]
        optical = x[:, CHANNELS:]
        if self.mode == "geometry":
            optical = optical * 0
        elif self.mode == "current":
            scale = optical[:, 30:31]
            now = optical[:, :10]
            mean = now * (scale * 3).clamp_max(1) / torch.sqrt(scale.clamp_min(1e-5))
            optical = torch.cat((now, mean, now, scale, scale / 5), 1)
        fine = self.local(base)
        raw = self.optical(optical)
        update, gate = self.mix(torch.cat((fine, raw), 1)).chunk(2, 1)
        fine = fine + torch.sigmoid(gate) * update
        medium = self.mid(fine)
        context = self.far(medium)
        wide = self.up(self.join(medium, context))
        out = self.classify(self.join(fine, wide))
        # Separate detail pass for narrow channels and small basins.
        relief = self.geometry(medium)
        names = self.refine(self.join(medium, relief))
        residual = self.conditional(self.join(fine, names))
        bias = residual[:, :3] * torch.sigmoid(residual[:, 3:4])
        gate = out[:, 6:7].sigmoid()
        prior = torch.log(base[:, 1:7].clamp(min=0.002))
        return ((1 - gate) * prior + gate * out[:, :6]) / self.temperature[0], (
            out[:, 7:] + bias
        ) / self.temperature[1]


def named_overlap(semantic, sub, y):
    wet = semantic.softmax(1)[:, 3:4]
    pred = wet * sub.softmax(1)
    classes = torch.arange(3, device=y.device)[None, :, None, None]
    truth = (y[:, 1:2] == classes).float()
    annotated = (y[:, 0:1] != 255) & ((y[:, 0:1] != 3) | (y[:, 1:2] != 255))
    pred = pred * annotated.float()
    mass = truth.sum((2, 3))
    dice = (2 * (pred * truth).sum((2, 3)) + 1) / (mass + pred.sum((2, 3)) + 1)
    weight = (mass / 8).clamp(0, 1)
    return (weight * (1 - dice)).sum() / weight.sum().clamp_min(1)


def objective(outputs, y, w, q):
    from train_inspection import overlap

    broad, sub = outputs
    ce = F.cross_entropy(broad, y[:, 0], weight=w, ignore_index=255)
    soft = overlap(broad, y[:, 0])
    loss = F.cross_entropy(sub, y[:, 1], weight=q, ignore_index=255, reduction="sum")
    typed = loss / ((y[:, 1] != 255).float().sum().clamp_min(96))
    return ce + 0.38 * soft + 0.17 * typed + 0.34 * named_overlap(broad, sub, y)
