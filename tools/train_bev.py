"""Prepare stage two from actual first-stage predictions on simulator flights."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from bevflight.model import FlightState, Land
from bevflight.vision.bev import features
from bevflight.vision.camera import rig
from bevflight.vision.collect import mission_scene
from bevflight.vision.corpus import open_split
from bevflight.vision.portable import ASSETS, PortablePredictor
from bevflight.vision.projection import aggregate, inverse_sample


def prepare(root, split, quota, model):
    rgb, poses, _, _ = open_split(root, split)
    meta = (root / split / "clips.jsonl").read_text().splitlines()
    rng = np.random.default_rng(115)
    idx = np.sort(rng.choice(len(meta), min(len(meta), quota), replace=False))
    net = PortablePredictor(model)
    # One cache per split. Lazy mmap keeps only the current batch resident.
    file = root / split / "pillars.npy"
    data = np.lib.format.open_memmap(
        file, mode="w+", dtype="float32", shape=(len(idx), 9 + len(Land), 48, 64)
    )
    previous = -1
    for k, i in enumerate(idx):
        record = json.loads(meta[i])
        scene_id = int(record["scene"].split("-")[1])
        if scene_id != previous:
            s = mission_scene(split, scene_id)
            previous = scene_id
        state = FlightState(**record["poses"][-1])
        depth, classes = net(rgb[i, -3:].transpose(0, 1, 3, 4, 2), poses[i, -3:])
        levels = np.arange(-10, s.limits.z_max + 15, 2.5)
        ev = [
            inverse_sample(cam, d, y, s.grid, levels, s.sensor_range)
            for cam, d, y in zip(rig(state), depth, classes, strict=True)
        ]
        crop = s.footprint.mask(s.grid, state).ravel()
        for e in ev:
            ok = crop[e.cell]
            e.cell, e.height, e.label = e.cell[ok], e.height[ok], e.label[ok]
            e.free[~crop] = np.inf
        obs = aggregate(s.grid, ev, s.limits.z_max)
        # The first 24 channels are the entire input. Last 3 are GT targets.
        frame = np.concatenate([features(obs), np.stack([s.ground, s.top, s.semantic])])
        x, y = s.grid.index(*state.position[:2])
        a = max(0, min(x - 21, s.grid.width - 64))
        b = max(0, min(y - 24, s.grid.height - 48))
        section = frame[:, b : b + 48, a : a + 64]
        data[k] = 0
        data[k, :, : section.shape[1], : section.shape[2]] = section
        if (k + 1) % 100 == 0:
            print(split, k + 1, len(idx), flush=True)
    data.flush()


def evaluate(net, data):
    import torch

    base, pred, truth = [], [], []
    with torch.no_grad():
        for offset in range(0, len(data), 8):
            d = torch.tensor(data[offset : offset + 8])
            x = d[:, :-3]
            valid = x[:, 0].bool()
            logits, g, z = net(x)
            base.append(
                torch.stack(
                    [x[:, 6:].argmax(1)[valid], x[:, 1][valid] * 20, x[:, 2][valid] * 40]
                ).numpy()
            )
            pred.append(torch.stack([logits.argmax(1)[valid], g[valid], z[valid]]).numpy())
            truth.append(torch.stack([d[:, -1][valid], d[:, -3][valid], d[:, -2][valid]]).numpy())
    c, ground, top = np.concatenate(truth, axis=1)

    def score(labels, g, t):
        n = len(Land)
        conf = np.bincount((c * n + labels).astype(int), minlength=n * n).reshape(n, n)
        tp = conf.diagonal()
        union = conf.sum(1) + conf.sum(0) - tp
        return dict(
            miou=float(np.mean((tp / np.maximum(union, 1))[union > 0])),
            ground_mae=float(np.abs(g - ground).mean()),
            top_mae=float(np.abs(t - top).mean()),
            under_2m=float((t < top - 2).mean()),
        )

    a, b, h = np.concatenate(base, axis=1)
    classes, g, t = np.concatenate(pred, axis=1)
    return dict(
        clips=len(data),
        observed_cells=len(c),
        geometry=score(a, b, h),
        regressed=score(classes, np.minimum(g, t), t),
        guarded=score(classes, np.minimum(g, np.maximum(t, h)), np.maximum(t, h)),
    )


def train(args):
    import onnx
    import torch
    import torch.nn.functional as F
    from safetensors.torch import save_file

    from bevflight.vision.bev_model import BEVHead
    from bevflight.vision.export import _clear_metadata
    from bevflight.vision.runtime import setup, used_mib

    device = setup(args.device)
    torch.manual_seed(352)
    rng = np.random.default_rng(352)
    data = np.load(args.root / "rollouts" / "pillars.npy", mmap_mode="r")
    net = BEVHead().to(device)
    optim = torch.optim.AdamW(net.parameters(), lr=0.003)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optim, args.steps, eta_min=0.00012)
    start = time.monotonic()
    for i in range(args.steps):
        batch = torch.tensor(data[rng.integers(len(data), size=8)], device=device)
        if rng.random() < 0.5:
            batch = batch.flip(-1)
        if rng.random() < 0.5:
            batch = batch.flip(-2)
        scores, g, t = net(batch[:, :-3])
        valid = batch[:, 0]
        loss = F.cross_entropy(scores, batch[:, -1].long(), reduction="none")
        loss = loss + 0.15 * F.smooth_l1_loss(g, batch[:, -3], reduction="none", beta=0.5)
        loss = loss + 0.15 * F.smooth_l1_loss(t, batch[:, -2], reduction="none", beta=0.5)
        loss = (loss * valid).sum() / valid.sum().clamp_min(1)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        decay.step()
        if (i + 1) % 200 == 0:
            print(
                i + 1,
                loss.item(),
                round(time.monotonic() - start, 1),
                used_mib(device),
                flush=True,
            )
    net.cpu().eval()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    stats = evaluate(net, np.load(args.root / "rollouts_test" / "pillars.npy", mmap_mode="r"))
    stats.update(
        train_clips=len(data),
        steps=args.steps,
        seed=352,
        parameters=sum(p.numel() for p in net.parameters()),
    )
    print(stats, flush=True)
    save_file(net.state_dict(), str(out / "bev.safetensors"))
    (out / "bev.json").write_text(json.dumps(stats, indent=2) + "\n")
    axes = {2: torch.export.Dim("height", min=4), 3: torch.export.Dim("width", min=4)}
    torch.onnx.export(
        net,
        (torch.zeros(1, len(Land) + 6, 48, 64),),
        str(out / "bev.onnx"),
        external_data=False,
        dynamic_shapes=({**axes},),
        input_names=["evidence"],
        output_names=["logits", "ground", "top"],
        opset_version=18,
        dynamo=True,
    )
    model = onnx.load(str(out / "bev.onnx"))
    _clear_metadata(model)
    onnx.checker.check_model(model)
    onnx.save(model, str(out / "bev.onnx"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/corpus"))
    p.add_argument("--model", type=Path, default=ASSETS / "temporal.onnx")
    p.add_argument("--out", type=Path, default=Path("runs/bev"))
    p.add_argument("--device", default="auto")
    p.add_argument("--steps", type=int, default=950)
    p.add_argument("--prepared", action="store_true")
    a = p.parse_args()
    if not a.prepared:
        prepare(a.root, "rollouts", 620, a.model)
        prepare(a.root, "rollouts_test", 140, a.model)
    train(a)
