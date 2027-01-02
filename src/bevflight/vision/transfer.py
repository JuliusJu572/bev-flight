"""Parameter-efficient tuning of Depth Anything V2 Small, Base or Large.

Only low-rank updates and our task layers are saved. All upstream weights are
fetched separately. Base and Large are for noncommercial use under CC BY-NC 4.0.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from .urban_model import Gate, ViewNet, conv

UPSTREAM = "depth-anything/Depth-Anything-V2-Small-hf"
REVISION = "5426e4f0f36572d16453bbda7a8389317b1bef99"
DIGEST = "3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70"


BASE = "depth-anything/Depth-Anything-V2-Base-hf"
BASE_REV = "b1958afc87fb45a9e3746cb387596094de553ed8"
BASE_DIGEST = "9996d15c334d264cfcc29f4318d7d3789a006ecc444782c2fb82f7eaa1acb8bf"


LARGE = "depth-anything/Depth-Anything-V2-Large-hf"
LARGE_REV = "7581137eff8d4e94f6e796d3baea0e9fa79b22d2"
LARGE_DIGEST = "4e01e34ed5549b529b70b92d53226bc370f03041977b390d3dde45d47f516cf9"
SOURCES = {
    "small": (UPSTREAM, REVISION, DIGEST),
    "base": (BASE, BASE_REV, BASE_DIGEST),
    "large": (LARGE, LARGE_REV, LARGE_DIGEST),
}
SIZES = {v[-1]: k for k, v in SOURCES.items()}


def verify(path, expected=None):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    if h.hexdigest() not in SIZES or (expected and h.hexdigest() != expected):
        raise ValueError("Depth Anything V2 checkpoint digest mismatch")
    return h.hexdigest()


class LowRank(nn.Module):
    def __init__(self, dim, rank=8):
        super().__init__()
        self.down = nn.Linear(dim, rank, bias=False)
        self.up = nn.Linear(rank, dim, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.up(self.down(x))


class ViTBlock(nn.Module):
    """Frozen normalized attention and MLP. Q and V get rank-eight updates."""

    def __init__(self, data, index, adapt):
        super().__init__()

        def frozen(name, x):
            self.register_buffer(name, x, persistent=False)

        def get(k):
            return data[f"backbone.encoder.layer.{index}.{k}"]

        for suffix in ("weight", "bias"):
            frozen(
                "qkv_" + suffix,
                torch.cat(
                    [
                        get(f"attention.attention.{part}.{suffix}")
                        for part in ("query", "key", "value")
                    ]
                ),
            )
            for name, key in (
                ("out", "attention.output.dense"),
                ("expand", "mlp.fc1"),
                ("contract", "mlp.fc2"),
                ("n1", "norm1"),
                ("n2", "norm2"),
            ):
                frozen(name + "_" + suffix, get(key + "." + suffix))
        frozen("scale1", get("layer_scale1.lambda1"))
        frozen("scale2", get("layer_scale2.lambda1"))
        self.adapt = adapt
        if adapt:
            self.query = LowRank(len(self.scale1))
            self.value = LowRank(len(self.scale1))

    def forward(self, x):
        b, n, d = x.shape
        a = F.layer_norm(x, (d,), self.n1_weight, self.n1_bias, 1e-6)
        q, k, v = F.linear(a, self.qkv_weight, self.qkv_bias).chunk(3, -1)
        if self.adapt:
            q = q + self.query(a)
            v = v + self.value(a)
        q, k, v = (t.reshape(b, n, d // 64, 64).transpose(1, 2) for t in (q, k, v))
        z = F.scaled_dot_product_attention(q, k, v)
        x = x + self.scale1 * F.linear(
            z.transpose(1, 2).reshape(b, n, d), self.out_weight, self.out_bias
        )
        z = F.layer_norm(x, (d,), self.n2_weight, self.n2_bias, 1e-6)
        z = F.gelu(F.linear(z, self.expand_weight, self.expand_bias))
        return x + self.scale2 * F.linear(z, self.contract_weight, self.contract_bias)


class DepthEncoder(nn.Module):
    """Small fixed resolution for this demo, with four spatial feature taps."""

    def __init__(self, path, scale=4):
        super().__init__()
        self.digest = verify(path)
        self.size = SIZES[self.digest]
        self.dim = {"small": 384, "base": 768, "large": 1024}[self.size]
        self.indices = (5, 12, 18, 24) if self.size == "large" else (3, 6, 9, 12)
        depth = self.indices[-1]
        self.h, self.w = scale * 2, scale * 3
        data = load_file(str(path))

        def frozen(name, value):
            self.register_buffer(name, value, persistent=False)

        self.blocks = nn.ModuleList(ViTBlock(data, i, i >= depth - 2) for i in range(depth))
        for name, key in (
            ("cls", "embeddings.cls_token"),
            ("norm_weight", "layernorm.weight"),
            ("norm_bias", "layernorm.bias"),
            ("proj_weight", "embeddings.patch_embeddings.projection.weight"),
            ("proj_bias", "embeddings.patch_embeddings.projection.bias"),
        ):
            frozen(name, data["backbone." + key])
        pos = data["backbone.embeddings.position_embeddings"]
        patch = pos[:, 1:].reshape(1, 37, 37, self.dim).permute(0, 3, 1, 2)
        patch = F.interpolate(patch, size=(self.h, self.w), mode="bicubic", align_corners=False)
        frozen("pos", torch.cat([pos[:, :1], patch.flatten(2).transpose(1, 2)], 1))
        for name, values in (("mean", [0.485, 0.456, 0.406]), ("std", [0.229, 0.224, 0.225])):
            frozen(name, torch.tensor(values).reshape(1, 3, 1, 1))

    def forward(self, x):
        # Camera input in [-1,1]. Image resizing is explicit and rectangular.
        rgb = (x[:, :3] + 1) * 0.5
        resized = F.interpolate(
            rgb, size=(self.h * 14, self.w * 14), mode="bilinear", align_corners=False
        )
        tokens = F.conv2d(
            (resized - self.mean) / self.std, self.proj_weight, self.proj_bias, stride=14
        )
        a = (
            torch.cat([self.cls.expand(len(x), -1, -1), tokens.flatten(2).transpose(1, 2)], 1)
            + self.pos
        )
        taps = []
        for i, block in enumerate(self.blocks):
            a = block(a)
            if i + 1 in self.indices:
                y = F.layer_norm(a[:, 1:], (self.dim,), self.norm_weight, self.norm_bias, 1e-6)
                taps.append(y.transpose(1, 2).reshape(len(x), self.dim, self.h, self.w))
        return taps


class AdaptedView(ViewNet):
    """Fuse relative-depth features with the sparse metric range branch."""

    def __init__(self, path, scale=4):
        super().__init__()
        self.encoder = DepthEncoder(path, scale)
        self.taps = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(self.encoder.dim, 24, 1, bias=False), nn.BatchNorm2d(24), nn.SiLU()
            )
            for _ in range(4)
        )
        self.fusion = nn.Sequential(conv(96, 40), Gate(40), nn.Conv2d(40, 40, 1))

    def forward(self, x):
        taps = self.encoder(x)
        fused = self.fusion(
            torch.cat([block(t) for block, t in zip(self.taps, taps, strict=True)], dim=1)
        )
        lo = self.local(x)
        mid = self.mid(lo)
        spatial = self.deep(mid) + F.interpolate(
            fused, size=(16, 24), mode="bilinear", align_corners=False
        )
        m = self.merge(torch.cat([mid, self.up(spatial)], dim=1))
        y = self.head(torch.cat([lo, self.up(m)], dim=1))
        return y[:, :7], (x[:, 3:4] + y[:, 7:8] * 0.25).clamp(0.0025, 2.5) * 100


class PyramidView(AdaptedView):
    """High resolution block features plus a gravity-aligned metric branch."""

    def __init__(self, path, scale=6):
        super().__init__(path, scale)
        self.geometry = nn.Sequential(conv(5, 16), Gate(16), conv(16, 16))
        self.detail = nn.Sequential(
            conv(24 + 16 + 16, 32), Gate(32), Gate(32, 2), conv(32, 24), nn.Conv2d(24, 8, 1)
        )
        nn.init.zeros_(self.detail[-1].weight)
        nn.init.zeros_(self.detail[-1].bias)

    def forward(self, x):
        taps = self.encoder(x)
        fine = self.fusion(
            torch.cat([block(t) for block, t in zip(self.taps, taps, strict=True)], dim=1)
        )
        lo = self.local(x)
        mid = self.mid(lo)
        spatial = self.deep(mid) + F.interpolate(
            fine, size=(16, 24), mode="bilinear", align_corners=False
        )
        m = self.merge(torch.cat([mid, self.up(spatial)], dim=1))
        y = self.head(torch.cat([lo, self.up(m)], 1))
        # World z from interpolated axial anchors, in units of 100 m.
        z = x[:, 3:4] * x[:, 8:9]
        floor = F.avg_pool2d(-F.max_pool2d(-z, 9, 1, 4), 5, 1, 2)
        geometry = self.geometry(
            torch.cat([z, (z - floor) * 5, x[:, 4:5] * x[:, 8:9], x[:, 5:6], x[:, 8:9]], 1)
        )
        out = y + self.detail(torch.cat([lo, geometry, self.up(m)], 1))
        return out[:, :7], (x[:, 3:4] + out[:, 7:8] * 0.25).clamp(0.0025, 2.5) * 100
