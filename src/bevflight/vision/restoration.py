"""Learn a lightweight RGB correction on paired procedural perturbations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from .advanced import Restoration
from .corpus import open_split
from .experiment import evaluate, load_network


def train(root: Path, initial: Path, output: Path, steps=6000, seed=262):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data = [open_split(root, key)[0] for key in ("train", "near")]
    adapter = Restoration()
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=0.003, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.0001)
    for i in range(1, steps + 1):
        group = data[int(rng.random() < 1 / 3)]
        ids = rng.integers(len(group), size=3)
        target = torch.from_numpy(group[ids, -1]).float().flatten(0, 1)
        shape = (len(target), 1, 1, 1)
        strength = (torch.rand(shape) > 0.22).float()
        contrast = 1 + strength * (torch.rand(shape) - 0.5) * 0.22
        brightness = strength * (torch.rand(shape) - 0.5) * 0.035
        std = strength * torch.rand(shape) * 0.02
        noisy = (
            (target - 0.45) * contrast + 0.45 + brightness + std * torch.randn_like(target)
        ).clamp(0, 1)
        output_rgb = adapter(noisy)
        loss = F.smooth_l1_loss(100 * output_rgb, 100 * target, beta=0.25)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 2.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if i == 1 or i % 500 == 0 or i == steps:
            print(f"step {i} loss={loss.item():.4f}", flush=True)
    net = load_network(initial)
    with safe_open(str(initial), framework="pt") as f:
        architecture = f.metadata()["architecture"] + "-restored"
    net.encoder.adapter = adapter
    output.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        net.state_dict(), str(output), metadata={"architecture": architecture, "seed": str(seed)}
    )
    dev = open_split(root, "dev")
    report = dict(
        architecture=architecture,
        parameters=sum(p.numel() for p in net.parameters()),
        steps=steps,
        seed=seed,
        init=initial.name,
        dev_single=evaluate(net, dev, 1),
        dev_multi=evaluate(net, dev, 3),
        dev_shift=evaluate(net, dev, 3, shift=True),
        dev_near=evaluate(net, open_split(root, "near_dev"), 3),
    )
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/corpus"))
    parser.add_argument("--init", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/restored.safetensors"))
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    train(args.root, args.init, args.output, args.steps)


if __name__ == "__main__":
    main()
