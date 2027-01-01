"""Train and ablate the temporal gate on independent moving-camera clips."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from math import cos, sin
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .camera import render, rig
from .model import joint_loss
from .temporal import TemporalPredictor, projection
from .train import metrics, random_scene


def clips(seed: int, count: int):
    """[B,3,2,...] RGB and calibration, with supervision only at the last pose."""
    rng = np.random.default_rng(seed)
    rgbs, poses, targets, depths = [], [], [], []
    for _ in range(count):
        scene = random_scene(rng)
        s = scene.initial
        speed = rng.uniform(0.3, 4.0)
        turn = rng.uniform(-0.22, 0.22)
        path = []
        cameras = []
        for lag in (2, 1, 0):
            p = (90.0 - lag * speed * cos(s.yaw), 90.0 - lag * speed * sin(s.yaw), s.position[2])
            x, y = scene.grid.index(*p[:2])
            if scene.top[y, x] + 2 > s.position[2]:
                p = s.position
            state = replace(
                s,
                position=p,
                yaw=s.yaw - turn * lag,
                pitch=s.pitch + lag * rng.uniform(-0.04, 0.04),
            )
            views = rig(state)
            images = [render(scene, c) for c in views]
            path.append([im.rgb for im in images])
            cameras.append([projection(c) for c in views])
        rgbs.append(path)
        poses.append(cameras)
        targets.append([im.semantic for im in images])
        depths.append([im.depth for im in images])
    rgb = torch.from_numpy(np.asarray(rgbs)).permute(0, 1, 2, 5, 3, 4).contiguous()
    return (
        rgb,
        torch.from_numpy(np.asarray(poses)),
        torch.from_numpy(np.asarray(targets)).long(),
        torch.from_numpy(np.asarray(depths)),
    )


@torch.no_grad()
def compare(net, data, device):
    """Ablation with identical model parameters and target frames."""
    net.eval()
    x, p, y, d = (t.to(device) for t in data)
    out = {}
    for t in (1, 3):
        scores, est = net(x[:, -t:], p[:, -t:])
        out[f"frames_{t}"] = metrics(
            scores.flatten(0, 1), est.flatten(0, 1), y.flatten(0, 1), d.flatten(0, 1)
        )
    return out


def train(
    output: Path, initial: Path | None, steps: int, count: int, batch: int, seed: int, device: str
):
    if min(steps, count, batch) < 1:
        raise ValueError("training counts must be positive")
    torch.manual_seed(seed)
    data = clips(seed, count)
    validation = clips(seed + 1, 12)
    net = TemporalPredictor()
    if initial:
        net.encoder.load_state_dict(load_file(str(initial)))
    net.to(device)
    peak = 0.0008 if initial else 0.003
    optimizer = torch.optim.AdamW(
        [
            {"params": net.encoder.parameters(), "lr": peak},
            {"params": net.gate.parameters(), "lr": 0.003},
        ]
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.00006)
    before = compare(net, validation, device)
    print("before", before, flush=True)
    net.train()
    for step in range(steps):
        ids = torch.randint(count, (batch,))
        rgb, poses, y, d = (t[ids].to(device) for t in data)
        optimizer.zero_grad(set_to_none=True)
        scores, z = net(rgb, poses)
        loss = joint_loss(scores.flatten(0, 1), z.flatten(0, 1), y.flatten(0, 1), d.flatten(0, 1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        optimizer.step()
        schedule.step()
        if (step + 1) % 100 == 0 or step == 0:
            print(f"step {step + 1}/{steps} loss={float(loss.detach()):.5f}", flush=True)
    after = compare(net, validation, device)
    print("after", after, flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        net.cpu().state_dict(),
        str(output),
        metadata={"dataset": "procedural-clips", "seed": str(seed)},
    )
    report = dict(
        steps=steps,
        clips=count,
        batch=batch,
        seed=seed,
        device=device,
        warm_start=bool(initial),
        before=before,
        after=after,
    )
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/temporal.safetensors"))
    parser.add_argument("--init", type=Path)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--clips", type=int, default=128)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    train(args.output, args.init, args.steps, args.clips, args.batch, args.seed, args.device)


if __name__ == "__main__":
    main()
