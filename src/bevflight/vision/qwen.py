"""Optional Qwen3.5 vision-only features. No tokenizer or language generation."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils import parametrize


def load_local_visual(directory: str | Path):
    """Load only vision tensors from a local Hugging Face safetensors directory."""
    from safetensors import safe_open
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

    root = Path(directory)
    config = json.loads((root / "config.json").read_text(encoding="utf8"))
    visual = Qwen3_5VisionModel(Qwen3_5VisionConfig(**config["vision_config"]))
    expected = set(visual.state_dict())
    state = {}
    for file in sorted(root.glob("*.safetensors")):
        with safe_open(str(file), framework="pt", device="cpu") as tensors:
            for key in tensors.keys():  # noqa: SIM118 - safe_open exposes keys(), not iteration
                name = key.removeprefix("model.").removeprefix("visual.")
                if name in expected:
                    if name in state:
                        raise ValueError(f"duplicate vision key: {name}")
                    state[name] = tensors.get_tensor(key)
    visual.load_state_dict(state, strict=True)
    return visual


class Qwen35Features(nn.Module):
    """Extract full patch grids before spatial merging, with one-based tap numbers."""

    def __init__(self, visual: nn.Module, layers: tuple[int, ...] | None = None):
        super().__init__()
        self.visual = visual
        depth = len(visual.blocks)
        self.layers = (
            layers
            if layers is not None
            else tuple(sorted({max(1, round(depth * i / 4)) for i in range(1, 5)}))
        )
        if (
            not self.layers
            or len(set(self.layers)) != len(self.layers)
            or not all(1 <= i <= depth for i in self.layers)
        ):
            raise ValueError(f"choose distinct block numbers in [1,{depth}]")
        self.channels = (visual.config.hidden_size,) * len(self.layers)

    def forward(self, rgb):
        b, c, h, w = rgb.shape
        cfg = self.visual.config
        p, m, t = cfg.patch_size, cfg.spatial_merge_size, cfg.temporal_patch_size
        if c != 3 or h % (m * p) or w % (m * p):
            raise ValueError(f"expected RGB with both dimensions divisible by {m * p}")
        gh, gw = h // p, w // p
        # A single image is repeated across the temporal patch dimension.
        # The block order groups m x m patch neighbourhoods contiguously.
        norm = (rgb - 0.5) / 0.5
        patches = norm.reshape(b, c, gh // m, m, p, gw // m, m, p).permute(0, 2, 5, 3, 6, 1, 4, 7)
        packed = (
            patches.unsqueeze(-3)
            .expand(-1, -1, -1, -1, -1, -1, t, -1, -1)
            .reshape(b * gh * gw, -1)
        )
        grid = torch.tensor([[1, gh, gw]] * b, device=rgb.device, dtype=torch.long)
        taps = {}

        def capture(block):
            def save(module, inputs, output):
                values = output[0] if isinstance(output, tuple) else output
                grouped = values.reshape(b, gh // m, gw // m, m, m, -1)
                taps[block] = (
                    grouped.permute(0, 5, 1, 3, 2, 4).reshape(b, -1, gh, gw).to(rgb.dtype)
                )

            return save

        handles = [
            self.visual.blocks[i - 1].register_forward_hook(capture(i)) for i in self.layers
        ]
        try:
            self.visual(
                hidden_states=packed.to(next(self.visual.parameters()).dtype), grid_thw=grid
            )
        finally:
            for handle in handles:
                handle.remove()
        return [taps[i] for i in self.layers]


class LowRankDelta(nn.Module):
    """Small, zero-initialised weight update applied to a frozen projection."""

    def __init__(self, weight, rank: int):
        super().__init__()
        out_dim, in_dim = weight.shape
        if not 1 <= rank <= min(in_dim, out_dim):
            raise ValueError("invalid LoRA rank")
        self.a = nn.Parameter(weight.new_empty(rank, in_dim))
        nn.init.normal_(self.a, std=in_dim**-0.5)
        self.b = nn.Parameter(weight.new_zeros(out_dim, rank))

    def forward(self, weight):
        return weight + (self.b @ self.a) / self.a.shape[0]


def add_lora(visual: nn.Module, rank: int = 4):
    """Freeze the tower and train fused QKV updates. Call before creating an optimiser."""
    projections = [block.attn.qkv for block in visual.blocks]
    if any(parametrize.is_parametrized(layer, "weight") for layer in projections):
        raise ValueError("projection already has a parametrization")
    updates = [LowRankDelta(layer.weight, rank) for layer in projections]
    visual.requires_grad_(False)
    for layer, update in zip(projections, updates, strict=True):
        parametrize.register_parametrization(layer, "weight", update)


def merge_lora(visual: nn.Module):
    for block in visual.blocks:
        layer = block.attn.qkv
        if parametrize.is_parametrized(layer, "weight") and isinstance(
            layer.parametrizations.weight[0], LowRankDelta
        ):
            parametrize.remove_parametrizations(layer, "weight", leave_parametrized=True)
