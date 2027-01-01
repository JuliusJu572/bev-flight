"""A compact pyramid with spatial output gating and aligned delta-rule memory."""

from __future__ import annotations

from math import pi

import torch
import torch.nn.functional as F
from torch import nn

from .model import SKY
from .temporal import TemporalPredictor


def conv(cin, cout, kernel=1, stride=1, groups=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, stride, kernel // 2, groups=groups, bias=False),
        nn.BatchNorm2d(cout),
        nn.SiLU(),
    )


class GatedAttention(nn.Module):
    """Small spatial self-attention layer with an optional input-conditioned output gate."""

    def __init__(self, width: int, heads: int = 4, gated: bool = True):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.gate = nn.Linear(width, width) if gated else None
        self.output = nn.Linear(width, width)
        self.ffn = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.SiLU(),
            nn.Linear(2 * width, width),
        )

    def forward(self, tokens):
        b, n, c = tokens.shape
        d = c // self.heads
        normal = self.norm(tokens)
        q, k, v = self.qkv(normal).reshape(b, n, 3, self.heads, d).permute(2, 0, 3, 1, 4).unbind(0)
        weights = ((q @ k.transpose(-2, -1)) * d**-0.5).softmax(-1)
        values = (weights @ v).transpose(1, 2).reshape(b, n, c)
        if self.gate is not None:
            values = values * self.gate(normal).sigmoid()
        x = tokens + self.output(values)
        return x + self.ffn(x)


class Restoration(nn.Module):
    """An optional per-image residual correction for exposure and noise.

    Local contrast helps preserve boundaries. Spatial averages provide a
    whole-frame cue for lighting. No calibration image is required at runtime.
    """

    def __init__(self):
        super().__init__()
        self.point = nn.Sequential(
            nn.Conv2d(12, 32, 1), nn.SiLU(), nn.Conv2d(32, 32, 1), nn.SiLU()
        )
        self.context = nn.Sequential(nn.Conv2d(32, 32, 1), nn.SiLU(), nn.Conv2d(32, 12, 1))
        self.head = nn.Sequential(
            nn.Conv2d(32 + 32 + 12, 32, 1),
            nn.SiLU(),
            nn.Conv2d(32, 24, 1),
            nn.SiLU(),
            nn.Conv2d(24, 3, 1),
        )
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, rgb):
        mean = F.avg_pool2d(rgb, 3, 1, 1, count_include_pad=False)
        high = (rgb - mean) * 40
        detail = F.avg_pool2d(high.abs(), 5, 1, 2, count_include_pad=False)
        x = self.point(torch.cat(((rgb - 0.45) * 5, high, detail, (mean - 0.45) * 5), 1))
        area = F.avg_pool2d(x, 5, 1, 2, count_include_pad=False)
        cue = self.context(x.mean((2, 3), keepdim=True)).expand(
            -1, -1, rgb.shape[-2], rgb.shape[-1]
        )
        correction = self.head(torch.cat((x, area, cue), 1))
        return (rgb + 0.035 * correction).clamp(0, 1)


class Pyramid(nn.Module):
    """Full-resolution colour skip plus a 4-stage strided contextual encoder."""

    def __init__(self, gated: bool = True):
        super().__init__()
        # Periodic colour features are particularly effective on this stylised
        # renderer. They are not intended as a monocular metric-depth prior.
        self.register_buffer("omega", pi * torch.tensor([1.0, 2.0, 4.0, 8.0]).view(1, 4, 1, 1, 1))
        self.adapter = nn.Identity()
        self.colour = nn.Sequential(conv(27, 40), conv(40, 32))
        self.stages = nn.ModuleList(
            [
                nn.Sequential(conv(3, 24, 3, 2), conv(24, 24, 3, groups=24), conv(24, 24)),
                nn.Sequential(conv(24, 40, 3, 2), conv(40, 40, 3, groups=40), conv(40, 40)),
                nn.Sequential(conv(40, 64, 3, 2), conv(64, 64, 3, groups=64), conv(64, 64)),
                nn.Sequential(conv(64, 80, 3, 2), conv(80, 80, 3, groups=80), conv(80, 80)),
            ]
        )
        self.lateral = nn.ModuleList(nn.Conv2d(c, 24, 1) for c in (24, 40, 64, 80))
        self.mix = conv(96, 48)
        self.position = nn.Linear(2, 48)
        self.attention = GatedAttention(48, gated=gated)
        self.context = conv(48, 24)
        self.pixel = nn.Sequential(conv(32 + 24 + 2, 48), nn.Conv2d(48, 32, 1), nn.SiLU())
        self.semantic = nn.Sequential(nn.Conv2d(32, 40, 1), nn.SiLU(), nn.Conv2d(40, SKY + 1, 1))
        self.depth = nn.Sequential(nn.Conv2d(32, 32, 1), nn.SiLU(), nn.Conv2d(32, 1, 1))

    def encode(self, rgb):
        rgb = self.adapter(rgb)
        b, _, h, w = rgb.shape
        theta = rgb[:, None] * self.omega
        fine = self.colour(
            torch.cat((rgb, theta.cos().flatten(1, 2), theta.sin().flatten(1, 2)), 1)
        )
        y, x = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=rgb.device, dtype=rgb.dtype),
            torch.linspace(-1.0, 1.0, w, device=rgb.device, dtype=rgb.dtype),
            indexing="ij",
        )
        xy = torch.stack((x, y))[None].expand(b, -1, -1, -1)
        level = rgb
        size = (h // 8, w // 8)

        def resize(z, shape):
            return F.interpolate(z, size=shape, mode="bilinear", align_corners=False)

        maps = []
        for stage, projection in zip(self.stages, self.lateral, strict=True):
            level = stage(level)
            maps.append(resize(projection(level), size))
        fused = self.mix(torch.cat(maps, 1))
        pos = self.position(resize(xy, size).flatten(2).transpose(1, 2))
        tokens = self.attention(fused.flatten(2).transpose(1, 2) + pos)
        context = self.context(tokens.transpose(1, 2).reshape(b, -1, *size))
        return self.pixel(torch.cat((fine, resize(context, (h, w)), xy), 1))

    def heads(self, dense):
        return self.semantic(dense), 80.0 * self.depth(dense).sigmoid().squeeze(1)

    def forward(self, rgb):
        return self.heads(self.encode(rgb))


class GatedDeltaMemory(nn.Module):
    """Causal per-location associative memory on motion-aligned features.

    A small gated delta recurrence replaces a weighted average. It cannot
    inspect future frames. Invalid correspondences leave memory unchanged.
    """

    def __init__(self, width=32, heads=4, key_dim=4, value_dim=6):
        super().__init__()
        self.heads, self.key_dim, self.value_dim = heads, key_dim, value_dim
        self.write = nn.Linear(width, heads * (key_dim + value_dim + 2))
        self.read = nn.Linear(width, heads * (key_dim + value_dim))
        self.out = nn.Linear(heads * value_dim, width, bias=False)
        self.norm = nn.LayerNorm(width)

    def forward(self, reference, history, confidence):
        n, t, c, h, w = history.shape
        size = (h // 2, w // 2)
        past = (
            F.avg_pool2d(history.flatten(0, 1), 2).reshape(n, t, c, *size).permute(1, 0, 3, 4, 2)
        )
        valid = (
            F.avg_pool2d(confidence.flatten(0, 1)[:, None], 2).reshape(n, t, *size).transpose(0, 1)
        )
        current = F.avg_pool2d(reference, 2).permute(0, 2, 3, 1)
        heads, k, v = self.heads, self.key_dim, self.value_dim
        params = self.write(self.norm(past)).reshape(t, n, *size, heads, k + v + 2)
        memory = reference.new_zeros((n, *size, heads, k, v))
        for i in range(t):
            key, value, forget, write = params[i].split((k, v, 1, 1), -1)
            key = F.normalize(key, dim=-1, eps=1e-5)
            reliability = valid[i][..., None, None]
            alpha = 1.0 - reliability * forget.sigmoid()
            beta = reliability * write.sigmoid()
            decayed = memory * alpha.unsqueeze(-1)
            retrieved = (decayed * key.unsqueeze(-1)).sum(-2)
            correction = beta * (value - retrieved)
            memory = decayed + key.unsqueeze(-1) * correction.unsqueeze(-2)
        query, gate = (
            self.read(self.norm(current)).reshape(n, *size, heads, k + v).split((k, v), -1)
        )
        query = F.normalize(query, dim=-1, eps=1e-5)
        result = (memory * query.unsqueeze(-1)).sum(-2) * gate.sigmoid()
        delta = self.out(result.flatten(-2)).permute(0, 3, 1, 2)
        return reference + F.interpolate(delta, (h, w), mode="bilinear", align_corners=False)


def build_network(architecture: str):
    """Keep all ablation variants on the same image and camera interfaces."""
    if architecture.startswith("range"):
        from .range_model import range_network

        return range_network(architecture)
    if architecture == "baseline":
        return TemporalPredictor()
    restored = architecture.endswith("-restored")
    architecture = architecture.removesuffix("-restored")
    if architecture not in {"pyramid", "gated", "delta"}:
        raise ValueError(f"unknown architecture: {architecture}")
    net = TemporalPredictor(Pyramid(gated=architecture != "pyramid"))
    if architecture == "delta":
        net.gate = None
        net.memory = GatedDeltaMemory()
    if restored:
        net.encoder.adapter = Restoration()
    return net
