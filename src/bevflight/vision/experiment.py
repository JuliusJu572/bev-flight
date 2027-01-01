"""Budget-matched ablations for the compact perception models."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .advanced import build_network
from .corpus import open_split
from .model import SKY


def load_network(path):
    with safe_open(str(path), framework="pt") as handle:
        architecture = (handle.metadata() or {}).get("architecture", "baseline")
    model = build_network(architecture)
    model.load_state_dict(load_file(str(path)))
    return model


def batch(data, ids, frames, device):
    rgb, matrices, classes, depth = data
    images = torch.from_numpy(rgb[ids, -frames:]).to(device=device, dtype=torch.float32)
    poses = torch.from_numpy(matrices[ids, -frames:]).to(device=device)
    y = torch.from_numpy(classes[ids]).to(device=device, dtype=torch.long)
    d = torch.from_numpy(depth[ids]).to(device=device)
    return images, poses, y, d


def objective(scores, z, classes, d):
    """Balance uncommon classes and robust relative/absolute metric depth loss."""
    scores = scores.flatten(0, 1)
    z = z.flatten(0, 1)
    d = d.flatten(0, 1)
    label = classes.flatten(0, 1)
    valid = d > 0
    ce = F.cross_entropy(scores, label.masked_fill(~valid, SKY), reduction="none")
    # Focal weighting lets the small heads concentrate on rare materials.
    sem = (ce * (1.0 - (-ce).exp()).pow(1.25)).mean()
    diff = (torch.log1p(z) - torch.log1p(d)).abs() + 0.012 * (z - d).abs()
    depth = (diff * valid).sum() / valid.sum().clamp_min(1)
    return sem + 2.5 * depth


@torch.inference_mode()
def evaluate(model, data, frames=3, device="cpu", shift=False, n=None):
    """Accumulate a global confusion matrix and pixel-weighted depth scores."""
    model.eval()
    count = len(data[0]) if n is None else min(len(data[0]), n)
    confusion = np.zeros((SKY + 1, SKY + 1), dtype=np.int64)
    valid_count = delta = 0
    relative = 0.0
    rng = np.random.default_rng(109)
    for begin in range(0, count, 4):
        ids = np.arange(begin, min(count, begin + 4))
        x, p, y, d = batch(data, ids, frames, device)
        if shift:
            # Pair the target noise across single-frame and temporal runs.
            shape = (len(ids), max(3, frames), *x.shape[2:])
            noise = rng.normal(0, 0.012, shape)[:, -frames:].astype(np.float32)
            x = (0.94 * x + 0.025 + torch.from_numpy(noise).to(device)).clamp(0, 1)
        scores, estimate = model(x, p)
        labels = scores.argmax(2)
        valid = d > 0
        target = y.masked_fill(~valid, SKY)
        pair = (target * (SKY + 1) + labels).flatten().cpu().numpy()
        confusion += np.bincount(pair, minlength=(SKY + 1) ** 2).reshape(SKY + 1, SKY + 1)
        ratios = (estimate[valid] / d[valid]).cpu().numpy().astype(float)
        relative += np.abs(1.0 - ratios).sum()
        delta += int((np.maximum(ratios, 1.0 / np.maximum(ratios, 1e-9)) < 1.25).sum())
        valid_count += len(ratios)
    tp = np.diag(confusion)
    union = confusion.sum(0) + confusion.sum(1) - tp
    iou = tp[:SKY] / np.maximum(1, union[:SKY])
    return dict(
        clips=count,
        views=2 * count,
        valid_pixels=valid_count,
        abs_rel=float(relative / valid_count),
        delta_1=delta / valid_count,
        miou=float(np.mean(iou[union[:SKY] > 0])),
        iou=iou.tolist(),
        support=confusion.sum(1)[:SKY].tolist(),
    )


def train(
    root: Path,
    arch: str,
    count: int,
    pre: int,
    temporal: int,
    bs: int,
    seed: int,
    output: Path,
    device: str = "cpu",
    initial: Path | None = None,
    augment: bool = False,
    near_count: int = 0,
    refine: bool = False,
):
    train_data = open_split(root, "train")
    dev = open_split(root, "dev")
    if not (0 < count <= len(train_data[0]) and pre >= 0 and temporal >= 0 and bs > 0):
        raise ValueError("invalid training budget")
    near = open_split(root, "near") if near_count else None
    if near_count < 0 or (near is not None and near_count > len(near[0])):
        raise ValueError("invalid number of low-altitude clips")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = build_network(arch).to(device)
    if initial is not None:
        start_model = load_network(initial)
        if augment or refine:
            net.load_state_dict(start_model.state_dict())
        else:
            net.encoder.load_state_dict(start_model.encoder.state_dict())
    params = sum(t.numel() for t in net.parameters())
    print(f"{arch} params={params} clips={count} pre={pre} temporal={temporal}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)

    def save(path):
        save_file(
            net.state_dict(),
            str(path),
            metadata={"architecture": arch, "dataset": "procedural-v1", "seed": str(seed)},
        )

    start = time.monotonic()
    for frames, steps, lr in ((1, pre, 0.0025), (3, temporal, 0.0006)):
        if not steps:
            continue
        if refine:
            lr = 0.0002
        if frames == 3:
            # Reseed so temporal variants see exactly the same clip sequence.
            rng = np.random.default_rng(seed + 1)
        optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=lr * 0.04)
        for step in range(1, steps + 1):
            net.train()
            ids = rng.integers(count + near_count, size=bs)
            if near is not None and (ids >= count).any():
                groups = []
                if (ids < count).any():
                    groups.append(batch(train_data, ids[ids < count], frames, device))
                groups.append(batch(near, ids[ids >= count] - count, frames, device))
                x, p, y, d = (torch.cat(group) for group in zip(*groups, strict=True))
            else:
                x, p, y, d = batch(train_data, ids, frames, device)
            if augment:
                # Share light and contrast across the clip. Vary sensor noise
                # independently by pixel. Keep a fraction of clean examples.
                shape = (bs, 1, 1, 1, 1, 1)
                strength = (torch.rand(shape, device=device) > 0.25).float()
                contrast = 1.0 + strength * (torch.rand(shape, device=device) - 0.5) * 0.20
                brightness = strength * (torch.rand(shape, device=device) - 0.5) * 0.035
                noise = strength * torch.rand(shape, device=device) * 0.018
                x = (
                    (x - 0.45) * contrast + 0.45 + brightness + noise * torch.randn_like(x)
                ).clamp(0, 1)
            optimizer.zero_grad(set_to_none=True)
            scores, z = net(x, p)
            loss = objective(scores, z, y, d)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            if step == 1 or step % 500 == 0 or step == steps:
                scores = evaluate(net, dev, frames, device, n=16)
                print(
                    f"T{frames} step {step}/{steps} loss={loss.item():.4f} "
                    f"miou={scores['miou']:.3f} rel={scores['abs_rel']:.4f} "
                    f"d1={scores['delta_1']:.3f} elapsed={time.monotonic() - start:.1f}s",
                    flush=True,
                )
        if frames == 1:
            save(output.with_suffix(".pre.safetensors"))
    save(output)
    report = dict(
        architecture=arch,
        parameters=params,
        count=count,
        pre=pre,
        temporal=temporal,
        batch=bs,
        seed=seed,
        device=device,
        augment=augment,
        near_count=near_count,
        refine=refine,
        init=initial.name if initial else None,
        dev_single=evaluate(net, dev, 1, device),
        dev_multi=evaluate(net, dev, 3, device),
        dev_shift=evaluate(net, dev, 3, device, shift=True),
    )
    if near is not None:
        report["dev_near"] = evaluate(net, open_split(root, "near_dev"), 3, device)
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(
        {k: v for k, v in report["dev_multi"].items() if k not in ("iou", "support")}, flush=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/corpus"))
    parser.add_argument(
        "--arch", choices=["baseline", "pyramid", "gated", "delta"], default="delta"
    )
    parser.add_argument("--count", type=int, default=4096)
    parser.add_argument("--pre", type=int, default=4000)
    parser.add_argument("--temporal", type=int, default=1600)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seed", type=int, default=113)
    parser.add_argument("--output", type=Path, default=Path("runs/delta.safetensors"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--init", type=Path)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--near-count", type=int, default=0)
    parser.add_argument("--refine", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    train(
        args.root,
        args.arch,
        args.count,
        args.pre,
        args.temporal,
        args.batch,
        args.seed,
        args.output,
        args.device,
        args.init,
        args.augment,
        args.near_count,
        args.refine,
    )


if __name__ == "__main__":
    main()
