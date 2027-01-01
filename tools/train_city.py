"""Fit a compact urban model with geographically held-out evaluation."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from prepare_city import CLASSES, TARGET, TRAIN
from safetensors.torch import save_file

from bevflight.vision.city_model import CityNet
from bevflight.vision.runtime import setup, used_mib


def read(folder):
    rgb = np.asarray(Image.open(folder / "ortho.jpg"))
    mask = np.asarray(Image.open(folder / "classes.png"))
    pitches = json.loads((folder / "sports.json").read_text())
    spots = np.array([[x * 2, 2000 - y * 2] for x, y in (p["center"] for p in pitches)]).reshape(
        -1, 2
    )
    heat = np.zeros_like(mask, dtype=np.float32)
    for x, y in spots:
        u, v = int(x), int(y)
        x0, x1 = max(0, u - 70), min(2000, u + 71)
        y0, y1 = max(0, v - 70), min(2000, v + 71)
        b, a = np.ogrid[y0:y1, x0:x1]
        roi = heat[y0:y1, x0:x1]
        np.maximum(roi, np.exp(-((a - x) ** 2 + (b - y) ** 2) / (2 * 21**2)), out=roi)
    return rgb, mask, heat, spots


def generate(tiles, rng, w=192, h=128):
    positive = rng.random() < 0.48
    tile = tiles[rng.integers(len(tiles) - int(positive))]
    rgb, mask, heat, spots = tile
    if positive:
        xy = spots[rng.integers(len(spots))] + rng.uniform([-120, -78], [120, 78])
    else:
        xy = rng.uniform(110, 1890, size=2)
    scale = rng.uniform(0.37, 0.68)
    ang = rng.uniform(-180, 180)
    mat = cv2.getRotationMatrix2D(tuple(xy), ang, scale)
    mat[:, 2] += np.array([w / 2, h / 2]) - xy
    frame = cv2.warpAffine(rgb, mat, (w, h), flags=cv2.INTER_LINEAR)
    sem = cv2.warpAffine(mask, mat, (w, h), flags=cv2.INTER_NEAREST, borderValue=255)
    score = cv2.warpAffine(heat, mat, (w, h), flags=cv2.INTER_LINEAR)
    if rng.random() < 0.5:
        frame, sem, score = frame[:, ::-1], sem[:, ::-1], score[:, ::-1]
    return frame, sem, score


@torch.no_grad()
def evaluate(net, folder, device):
    net.eval()
    rgb, mask, heat, spots = read(folder)
    conf = np.zeros((6, 6), np.int64)
    # Independent 1 m/pixel grid, 32 px of context around each interior tile.
    img = cv2.resize(rgb, (1000, 1000), interpolation=cv2.INTER_AREA)
    img = np.pad(img, ((32, 32), (32, 32), (0, 0)), mode="reflect")
    mask = mask[1::2, 1::2]
    pred = np.zeros_like(mask)
    field = np.zeros_like(mask, dtype=np.float32)
    for y in range(0, 1000, 125):
        for x in range(0, 1000, 125):
            patch = img[y : y + 189, x : x + 189]
            z, h = net(torch.from_numpy(patch).to(device).permute(2, 0, 1)[None] / 255.0)
            pred[y : y + 125, x : x + 125] = z.argmax(1)[0, 32:-32, 32:-32].cpu().numpy()
            field[y : y + 125, x : x + 125] = h[0, 32:-32, 32:-32].sigmoid().cpu().numpy()
    conf = np.bincount((mask * 6 + pred).ravel(), minlength=36).reshape(6, 6)
    tp = conf.diagonal()
    union = conf.sum(1) + conf.sum(0) - tp
    iou = tp / np.maximum(union, 1)
    return dict(
        classes=CLASSES,
        miou=float(iou[union > 0].mean()),
        iou=iou.tolist(),
        confusion=conf.tolist(),
        reference_pitch_centres=len(spots),
        peak_near_centres=[
            float(
                field[
                    max(0, int(y / 2) - 20) : int(y / 2) + 20,
                    max(0, int(x / 2) - 20) : int(x / 2) + 20,
                ].max()
            )
            for x, y in spots
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiles", type=Path, default=Path("runs/swiss/tiles"))
    parser.add_argument("--out", type=Path, default=Path("runs/swiss"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch", type=int, default=5)
    parser.add_argument("--seed", type=int, default=224)
    parser.add_argument("--init", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    device = setup(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    data = [read(args.tiles / name) for name in TRAIN]
    net = CityNet().to(device)
    if args.init:
        from safetensors.torch import load_file

        net.load_state_dict(load_file(str(args.init)))
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001 if args.init else 0.0028)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=0.00008)
    weights = torch.tensor([0.55, 1, 1.3, 2.1, 1.6, 1.7], device=device)
    start = time.monotonic()
    for step in range(1, args.steps + 1):
        frame, mask, heat = [
            torch.from_numpy(np.stack(items)).to(device)
            for items in zip(*(generate(data, rng) for _ in range(args.batch)), strict=True)
        ]
        x = frame.permute(0, 3, 1, 2).float() / 255

        def delta(c, k):
            return k * (torch.rand(args.batch, c, 1, 1, device=device) - 0.5)

        x = (
            (x - 0.3) * (1 + delta(1, 0.36))
            + 0.3
            + delta(1, 0.095)
            + delta(3, 0.018)
            + torch.randn_like(x) * 0.01
        ).clamp(0, 1)
        logits, pred = net(x)
        seg = F.cross_entropy(logits, mask.long(), weight=weights, ignore_index=255)
        distance = F.binary_cross_entropy_with_logits(pred, heat, reduction="none")
        objective = seg + 1.5 * (distance * (0.3 + heat * 5) * (mask != 255)).mean()
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        optimizer.step()
        decay.step()
        if step in (1, 20, args.steps) or step % 100 == 0:
            print(
                f"{device} {step}/{args.steps} seg={seg.item():.4f} loss={objective.item():.4f} gpu_MiB={used_mib(device)} elapsed={time.monotonic() - start:.1f}",
                flush=True,
            )
    save_file(
        {k: v.cpu() for k, v in net.state_dict().items()},
        str(args.out / "city.safetensors"),
        metadata={"architecture": "CityNet", "source": "© swisstopo"},
    )
    metrics = evaluate(net, args.tiles / TARGET, device)
    metrics.update(
        train_tiles=TRAIN,
        target_tile=TARGET,
        steps=args.steps,
        batch=args.batch,
        seed=args.seed,
        params=sum(p.numel() for p in net.parameters()),
    )
    print(metrics)
    (args.out / "city.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
