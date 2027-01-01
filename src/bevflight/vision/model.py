"""Optional PyTorch example: gated multi-level fusion and joint dense prediction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..model import Land

# The last logit denotes invalid/sky, separately from a valid OTHER surface.
SKY = len(Land)


class TinyTower(nn.Module):
    """Four inexpensive feature taps. No pretrained weights or model downloads."""

    channels = (16, 24, 32, 48)

    def __init__(self):
        super().__init__()
        self.stages = nn.ModuleList()
        source = 3
        for i, c in enumerate(self.channels):
            self.stages.append(
                nn.Sequential(
                    nn.Conv2d(source, c, 3, 1 if i == 0 else 2, 1),
                    nn.BatchNorm2d(c),
                    nn.SiLU(),
                    nn.Conv2d(c, c, 1),
                    nn.SiLU(),
                )
            )
            source = c

    def forward(self, x):
        taps = []
        for stage in self.stages:
            x = stage(x)
            taps.append(x)
        return taps


class JointPredictor(nn.Module):
    """RGB [0,1] -> semantic logits (including sky) and optical depth in metres."""

    def __init__(self, tower: nn.Module | None = None, width: int = 24):
        super().__init__()
        self.tower = tower if tower is not None else TinyTower()
        channels = self.tower.channels
        self.lateral = nn.ModuleList(nn.Conv2d(c, width, 1) for c in channels)
        self.gates = nn.Conv2d(width * len(channels), len(channels), 1)
        self.context = nn.TransformerEncoderLayer(
            width, 4, width * 2, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
        )
        self.position = nn.Linear(2, width)
        self.pixel = nn.Sequential(
            nn.Conv2d(width * 2 + 5, 40, 1), nn.SiLU(), nn.Conv2d(40, 32, 1), nn.SiLU()
        )
        self.semantic = nn.Conv2d(32, SKY + 1, 1)
        self.depth = nn.Sequential(nn.Conv2d(32, 16, 1), nn.SiLU(), nn.Conv2d(16, 1, 1))

    def encode(self, rgb):
        b, _, h, w = rgb.shape
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, h, device=rgb.device, dtype=rgb.dtype),
            torch.linspace(-1, 1, w, device=rgb.device, dtype=rgb.dtype),
            indexing="ij",
        )
        xy = torch.stack([x, y])[None].expand(b, -1, -1, -1)
        taps = self.tower(rgb)
        coarse_size = (max(1, h // 4), max(1, w // 4))

        def resize(t, size):
            return F.interpolate(t, size, mode="bilinear", align_corners=False)

        levels = [resize(conv(t), coarse_size) for conv, t in zip(self.lateral, taps, strict=True)]
        weights = self.gates(torch.cat(levels, dim=1)).softmax(dim=1)
        fused = (torch.stack(levels, dim=1) * weights[:, :, None]).sum(dim=1)
        # Limit attention to a small spatial grid. Preserve high-frequency RGB
        # and the earliest features on a separate path to the pixel heads.
        size = (min(6, coarse_size[0]), min(8, coarse_size[1]))
        tokens = resize(fused, size).flatten(2).transpose(1, 2)
        pos = resize(xy, size).flatten(2).transpose(1, 2)
        out = self.context(tokens + self.position(pos))
        context = out.transpose(1, 2).reshape(b, -1, *size)
        fine = resize(self.lateral[0](taps[0]), (h, w))
        features = torch.cat(
            (resize(fused + resize(context, coarse_size), (h, w)), fine, rgb, xy), dim=1
        )
        return self.pixel(features)

    def heads(self, dense):
        return self.semantic(dense), 80.0 * self.depth(dense).sigmoid().squeeze(1)

    def forward(self, rgb):
        return self.heads(self.encode(rgb))


def joint_loss(logits, depth, target_class, target_depth):
    """Supervise depths only where a synthetic camera actually hit a surface."""
    valid = target_depth > 0
    targets = target_class.masked_fill(~valid, SKY)
    ce = F.cross_entropy(logits, targets)
    error = (torch.log1p(depth) - torch.log1p(target_depth)).abs()
    depth_term = (error * valid).sum() / valid.sum().clamp_min(1)
    return ce + 3.0 * depth_term


def load_predictor(path: str | Path, device: str = "cpu"):
    """Load only tensor data for the small example model, never pickled code."""
    from safetensors.torch import load_file

    net = JointPredictor()
    net.load_state_dict(load_file(str(path)))
    net.to(device).eval()

    @torch.inference_mode()
    def predict(rgb: np.ndarray):
        x = torch.as_tensor(rgb, dtype=torch.float32, device=device).permute(0, 3, 1, 2)
        logits, depth = net(x)
        label = logits.argmax(dim=1)
        depth = depth.masked_fill(label == SKY, 0.0)
        return depth.cpu().numpy(), label.masked_fill(label == SKY, Land.OTHER).cpu().numpy()

    return predict
