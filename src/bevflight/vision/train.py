"""Train a small multi-task sensor on procedurally generated aerial views."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from ..model import FlightState, Grid, Land, Limits
from ..world import Scene
from .camera import render, rig
from .model import SKY, JointPredictor, joint_loss


def random_scene(rng: np.random.Generator) -> Scene:
    """Generate a new layout independently of the flight demo fixtures."""
    g = Grid(37, 37)
    x, y = np.meshgrid(*g.axes())
    base = rng.uniform(-2.0, 3.0)
    ground = base + rng.uniform(0, 10) * np.exp(-((x - 40) ** 2 + (y - 110) ** 2) / 3000)
    top = ground.copy()
    labels = np.full(g.shape, int(Land.GRASS))
    for _ in range(32):
        cls = int(
            rng.choice(
                [
                    Land.ROAD,
                    Land.ROAD,
                    Land.TREE,
                    Land.WATER,
                    Land.BUILDING,
                    Land.BUILDING,
                    Land.WALL,
                    Land.TOWER,
                    Land.BRIDGE,
                    rng.integers(len(Land)),
                ]
            )
        )
        cx, cy = rng.uniform(0, 180, 2)
        sx, sy = rng.uniform(5, 22, 2)
        raise_by = 0.0
        if cls in (Land.ROAD, Land.WATER):
            sx, sy = (
                (rng.uniform(3, 10), 100.0) if rng.random() > 0.5 else (100.0, rng.uniform(3, 10))
            )
        if cls in (Land.WALL, Land.TOWER, Land.BUILDING):
            raise_by = rng.uniform(10, 80)
        elif cls in (Land.TREE, Land.BRIDGE, Land.ROCK, Land.SHRUB):
            raise_by = rng.uniform(1, 18)
        m = (np.abs(x - cx) <= sx) & (np.abs(y - cy) <= sy)
        m &= np.hypot(x - 90, y - 90) > 8.0
        labels[m] = cls
        top[m] = ground[m] + raise_by
    state = FlightState(
        (90.0, 90.0, rng.uniform(16, 52)),
        yaw=rng.uniform(-np.pi, np.pi),
        pitch=rng.uniform(-0.23, 0.23),
        roll=rng.uniform(-0.07, 0.07),
    )
    return Scene("procedural", g, ground, top, labels, state, (40.0, 40.0, 30.0), Limits(), 65.0)


def dataset(seed: int, pairs: int):
    rng = np.random.default_rng(seed)
    images = []
    for _ in range(pairs):
        scene = random_scene(rng)
        images.extend(render(scene, c) for c in rig(scene.initial))
    rgb = torch.from_numpy(np.stack([im.rgb for im in images])).permute(0, 3, 1, 2).contiguous()
    cls = torch.from_numpy(np.stack([im.semantic for im in images])).long()
    depth = torch.from_numpy(np.stack([im.depth for im in images]))
    return rgb, cls, depth


@torch.no_grad()
def evaluate(net, batch, device: str) -> dict:
    net.eval()
    x, y, d = (t.to(device) for t in batch)
    scores, est = net(x)
    return metrics(scores, est, y, d)


def metrics(scores, est, y, d) -> dict:
    label = scores.argmax(1)
    valid = d > 0
    ratio = torch.maximum(est[valid] / d[valid], d[valid] / est[valid])
    target = y.masked_fill(~valid, SKY)
    ious = []
    for c in range(SKY):
        intersection = ((target == c) & (label == c)).sum()
        union = ((target == c) | (label == c)).sum()
        if int(union) > 0:
            ious.append(float(intersection / union))
    return dict(
        abs_rel=float(((est[valid] - d[valid]).abs() / d[valid]).mean()),
        delta_1=float((ratio < 1.25).float().mean()),
        miou=float(np.mean(ious)),
        valid_pixels=int(valid.sum()),
        views=len(y),
    )


def train(steps: int, pairs: int, batch_size: int, seed: int, device: str, output: Path):
    if min(steps, pairs, batch_size) < 1:
        raise ValueError("training counts must be positive")
    torch.manual_seed(seed)
    data = dataset(seed, pairs)
    validation = dataset(seed + 1, 12)
    net = JointPredictor().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.00015)
    initial = evaluate(net, validation, device)
    print("before", initial, flush=True)
    net.train()
    for i in range(steps):
        ids = torch.randint(2 * pairs, (batch_size,))
        x, cls, d = (t[ids].to(device) for t in data)
        optimizer.zero_grad(set_to_none=True)
        logits, depth = net(x)
        loss = joint_loss(logits, depth, cls, d)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        optimizer.step()
        schedule.step()
        if i == 0 or (i + 1) % 100 == 0:
            print(f"step {i + 1}/{steps} loss={float(loss.detach()):.5f}", flush=True)
    final = evaluate(net, validation, device)
    print("after", final, flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        net.cpu().state_dict(), str(output), metadata={"dataset": "procedural", "seed": str(seed)}
    )
    report = dict(
        steps=steps,
        pairs=pairs,
        batch=batch_size,
        seed=seed,
        device=device,
        before=initial,
        after=final,
    )
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/tiny.safetensors"))
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--pairs", type=int, default=96)
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    train(args.steps, args.pairs, args.batch, args.seed, args.device, args.output)


if __name__ == "__main__":
    main()
