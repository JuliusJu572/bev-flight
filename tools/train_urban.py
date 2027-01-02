"""Train both Zürich stages from scratch with bounded batches and MPS memory."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from bevflight.model import FlightState
from bevflight.vision.city_renderer import load_mesh_tile
from bevflight.vision.runtime import setup, used_mib
from bevflight.vision.urban_features import SIDE, anchors, inputs, patch, probabilities
from bevflight.vision.urban_model import BasicColumns, ColumnNet, ViewNet
from bevflight.zurich import INDEX, MORE, TRAIN, cameras, load_tile
from bevflight.zurich_splits import EXPANSION


class Frames:
    """Read only the samples in the current mini-batch, even with five cameras."""

    def __init__(self, cache, index):
        self.cache = cache
        self.frames = index["frames"]
        self.mesh = index.get("mesh", False)
        self.surround = index.get("surround", False)

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        entry = self.frames[i]
        with np.load(self.cache / entry["file"], allow_pickle=False) as f:
            base = f["pose"]
            state = FlightState(tuple(base[:3]), yaw=base[3], pitch=base[4], roll=base[5])
            d = f["depth"]
            features = inputs(f["rgb"], anchors(d), state, cameras(state, self.surround))
            return (
                features.astype(np.float16),
                d,
                f["label"],
                entry["tile"],
                state,
                f["x"],
                f["y"],
                f["height"],
            )

    def counts(self):
        result = []
        for item in self.frames:
            with np.load(self.cache / item["file"], allow_pickle=False) as f:
                result.append(np.bincount(f["label"].ravel(), minlength=7))
        return np.stack(result)


def read(cache):
    index = json.loads((cache / "train.json").read_text())
    tiles = {f["tile"] for f in index["frames"]}
    if not set(TRAIN) <= tiles <= set((*TRAIN, *MORE, *EXPANSION)):
        raise ValueError("unexpected training split")
    return index, Frames(cache, index)


def augment(x, rng):
    # Independent camera exposure, white balance and signal noise throughout training.
    b = len(x)
    gain = rng.uniform(0.68, 1.32, (b, 1, 1, 1)) * rng.uniform(0.92, 1.08, (b, 3, 1, 1))
    noise = rng.standard_normal(x[:, :3].shape, dtype=np.float32) * rng.uniform(
        0, 0.09, (b, 1, 1, 1)
    )
    x[:, :3] = np.clip((x[:, :3] + 1) * gain + noise - 1, -1, 1)


def view_loss(model, batch, rng, device, weights=None):
    x, d, y = (np.concatenate([b[j] for b in batch]) for j in range(3))
    x = x.astype(np.float32)
    augment(x, rng)
    logits, z = model(torch.from_numpy(x).to(device))
    target = torch.from_numpy(y.astype(np.int64)).to(device)
    depth = torch.from_numpy(d).to(device)
    valid = depth > 0
    diff = (z[:, 0] - depth).abs() / (depth + 5)
    # Distant depth discontinuities get a robust penalty.
    loss_d = (torch.log1p(diff) * valid).sum() / valid.sum().clamp(min=1)
    w = logits.new_tensor([1.0, 1.0, 1.0, 1.7, 1.5, 2.1, 0.5])
    if weights is not None:
        return balanced_loss(logits, target, torch.ones_like(depth), weights) + 3 * loss_d
    return F.cross_entropy(logits, target, weight=w) + 3 * loss_d


@torch.inference_mode()
def build_columns(view, images, root, device, basic):
    """Only the inputs to the loss can read reference.npz or see ground truth heights."""
    view.eval()
    result = []
    previous = None
    for x, _, _, tile, state, i, j, heights in images:
        if previous != tile:
            scene = (
                load_mesh_tile(root, tile, render=False)
                if getattr(images, "mesh", False)
                else load_tile(root, tile)
            )
            previous = tile
        logits, d = view(torch.from_numpy(x.astype(np.float32)).to(device))
        a = patch(
            scene.grid,
            state,
            i,
            j,
            heights,
            probabilities(logits.cpu().numpy()),
            d.cpu().numpy(),
            None if basic else x[:, :3].transpose(0, 2, 3, 1).astype(np.float32),
            cameras(state, len(x) == 5),
        )
        v, u = a.indices
        # Store a sparse CPU copy, reconstruct small dense batches on demand.
        targets = np.stack([INDEX[scene.semantic[j, i]], scene.top[j, i], scene.ground[j, i]])
        result.append((a.tensor[:, v, u].astype(np.float16), v, u, targets.astype(np.float32)))
    return result


def column_loss(model, batch, rng, device, weights=None):
    channels = batch[0][0].shape[0]
    x = np.zeros((len(batch), channels, SIDE, SIDE), np.float32)
    y = np.zeros((len(batch), 3, SIDE, SIDE), np.float32)
    for i, (data, v, u, target) in enumerate(batch):
        x[i][:, v, u] = data
        y[i][:, v, u] = target
        if channels > 14:
            # Randomize the vertical datum. A street's elevation should not
            # become a postcode substitute or distinguish a particular tile.
            shift = rng.uniform(-22, 40)
            x[i, 1:3, v, u] += shift / 100
            x[i, 5, v, u] += shift / 100
            y[i, 1:, v, u] += shift
            rgb = x[i, 14:17, v, u]
            rgb = np.clip(
                (rgb + 1) * rng.uniform(0.72, 1.28) - 1 + rng.normal(0, 0.045, rgb.shape), -1, 1
            )
            rgb[data[4] <= 0] = 0
            x[i, 14:17, v, u] = rgb
            x[i, 17, v, u] = 2 * rgb[:, 1] - rgb[:, 0] - rgb[:, 2]
    if rng.random() < 0.5:
        x, y = x[:, :, :, ::-1].copy(), y[:, :, :, ::-1].copy()
    if rng.random() < 0.5:
        x, y = x[:, :, ::-1].copy(), y[:, :, ::-1].copy()
    data = torch.from_numpy(x).to(device)
    target = torch.from_numpy(y).to(device)
    logits, z, floor = model(data)
    valid = data[:, 0]
    w = logits.new_tensor([1.0, 1.0, 1.0, 1.25, 1.45, 1.6])
    sem = F.cross_entropy(logits, target[:, 0].long(), weight=w, reduction="none")
    dz = (z[:, 0] - target[:, 1]).abs()
    dg = (floor[:, 0] - target[:, 2]).abs()
    if weights is not None:
        semantic = balanced_loss(logits, target[:, 0].long(), valid, weights)
        return semantic + ((0.45 * dz + 0.18 * torch.log1p(dg)) * valid).sum() / valid.sum().clamp(
            min=1
        )
    return ((sem + 0.45 * dz + 0.18 * torch.log1p(dg)) * valid).sum() / valid.sum().clamp(min=1)


def balanced_loss(logits, target, valid, weights):
    """Class-balanced CE and soft Dice on present foreground classes."""
    w = logits.new_tensor(weights)
    ce = F.cross_entropy(logits, target, weight=w, reduction="none")
    mask = valid[:, None]
    labels = F.one_hot(target, num_classes=logits.shape[1]).permute(0, 3, 1, 2) * mask
    p = logits.softmax(dim=1) * mask
    dims = (0, 2, 3)
    dice = 1 - (2 * (p * labels).sum(dims) + 1) / ((p + labels).sum(dims) + 1)
    active = (labels.sum(dims)[:6] > 0).float()
    return (ce * valid).sum() / valid.sum().clamp(min=1) + 0.25 * (
        dice[:6] * active
    ).sum() / active.sum().clamp(min=1)


def balance(counts):
    """Mix uniform sampling and per-class sampling with capped rare-frame repetition."""
    totals = counts.sum(0)
    freq = totals / totals.sum()
    weights = np.clip((np.median(freq[:6]) / np.maximum(freq, 1e-6)) ** 0.4, 0.65, 2.2)
    if len(weights) == 7:
        weights[-1] = 0.45
    rare = (counts[:, :6] / np.maximum(totals[:6], 1)).sum(1)
    q = 0.6 / len(counts) + 0.4 * rare / max(rare.sum(), 1.0)
    q = np.minimum(q, 3 / len(counts))
    return weights.tolist(), q / q.sum()


def train(name, net, data, loss_fn, steps, batch, rng, device, out, *, counts=None, lr=0.002):
    start = time.perf_counter()
    net = net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00012)
    info = {
        "name": name,
        "steps": steps,
        "batch_pairs": batch,
        "parameters": sum(t.numel() for t in net.parameters()),
        "trace": [],
    }
    running = []
    weights = None
    if counts is not None:
        weights, q = balance(counts)
        info.update(
            training_counts=counts.sum(0).tolist(),
            weights=weights,
            expected_counts_per_draw=(q @ counts).tolist(),
        )
    order = []
    for step in range(1, steps + 1):
        if len(order) < batch:
            if counts is None:
                order.extend(rng.permutation(len(data)).tolist())
            else:
                order.extend(rng.choice(len(data), len(data), p=q).tolist())
        samples = [data[order.pop()] for _ in range(batch)]
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(net, samples, rng, device, weights)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        schedule.step()
        running.append(loss.detach())
        if step % 50 == 0 or step == steps:
            value = float(torch.stack(running).mean().cpu())
            if not np.isfinite(value):
                raise RuntimeError("nonfinite training loss")
            sample = dict(
                step=step, train_loss=round(value, 5), sampled_driver_mib=used_mib(device)
            )
            info["trace"].append(sample)
            print(name, sample, flush=True)
            running = []
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()},
        out / f"{name}.safetensors",
    )
    info["training_s"] = round(time.perf_counter() - start, 2)
    return info


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("runs/urban"))
    cli.add_argument("--clips", type=Path, default=Path("runs/clips"))
    cli.add_argument("--out", type=Path, default=Path("runs/models"))
    cli.add_argument("--device", default="auto", choices=("auto", "mps", "cuda", "cpu"))
    cli.add_argument("--memory-gib", type=float, default=3.0)
    cli.add_argument("--seed", type=int, default=4501)
    cli.add_argument("--view-steps", type=int, default=1000)
    cli.add_argument("--column-steps", type=int, default=800)
    cli.add_argument("--basic", action="store_true", help="14-channel ablation")
    cli.add_argument("--batch", type=int, default=3)
    a = cli.parse_args()
    if min(a.batch, a.view_steps, a.column_steps) < 1:
        cli.error("training steps and batch must be positive")
    a.out.mkdir(parents=True, exist_ok=True)
    device = setup(a.device, memory_gib=a.memory_gib)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    index, images = read(a.clips)
    print(device, len(images), "paired frames", flush=True)
    heights = [r["agl_m"] for r in index["frames"]]
    meta = dict(
        tiles=sorted({f["tile"] for f in index["frames"]}),
        seed=a.seed,
        mesh=images.mesh,
        surround=images.surround,
        render_seed=index["seed"],
        clips_per_tile=index["clips_per_tile"],
        pairs=len(images),
        agl_range_m=[min(heights), max(heights)],
        device=device,
        mps_limit_gib=a.memory_gib,
        torch=torch.__version__,
    )
    view = ViewNet()
    meta["view"] = train(
        "view", view, images, view_loss, a.view_steps, a.batch, rng, device, a.out
    )
    print("Projecting stage-one outputs", flush=True)
    columns = build_columns(view, images, a.root, device, a.basic)
    meta["features"] = 14 if a.basic else 22
    del images, view
    meta["columns"] = train(
        "columns",
        BasicColumns() if a.basic else ColumnNet(),
        columns,
        column_loss,
        a.column_steps,
        a.batch,
        rng,
        device,
        a.out,
    )
    (a.out / "training.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
