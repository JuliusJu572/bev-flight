"""Can a tiny local network reconcile different map products?

Fit only in 16 training tiles. Three other tiles from the original training
pool choose the checkpoint. Inputs contain no aircraft tracks, route labels,
coordinates, place names, federal data or aerial photos. The federal map
provides weak supervision. Both products may draw on common surveys.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from field_trial import digest
from safetensors.torch import save_file
from train_chart import DEV, TRAIN

from bevflight.model import Land
from bevflight.vision.cover import KINDS, Cover
from bevflight.vision.registration import Registration
from bevflight.vision.runtime import setup, used_mib

SEED = 187263
TILE = (0, 0, 1000, 1000)


class Context(nn.Module):
    def __init__(self, n, d):
        super().__init__()
        self.spatial = nn.Conv2d(n, n, 3, padding=d, dilation=d, groups=n)
        self.gate = nn.Conv2d(n, n * 2, 1)
        self.merge = nn.Conv2d(n, n, 1)

    def forward(self, x):
        a, b = self.gate(self.spatial(x)).chunk(2, dim=1)
        return x + self.merge(F.silu(a) * torch.sigmoid(b))


class Alignment(nn.Module):
    def __init__(self):
        super().__init__()
        n = 24
        self.read = nn.Conv2d(len(KINDS), n, 3, padding=1)
        self.cascade = nn.Sequential(*(Context(n, d) for d in (1, 2, 4, 1)))
        self.head = nn.Conv2d(n, 3, 1)

    def logits(self, x):
        return self.head(self.cascade(F.silu(self.read(x))))

    def forward(self, x):
        return torch.softmax(self.logits(x), dim=1)


def target(maps, key):
    with np.load(maps / key / "reference.npz", allow_pickle=False) as f:
        y = f["land"]
    if y.shape != (200, 200):
        raise ValueError("wrong shape")
    return np.where(y == Land.ROAD, 1, np.where(y == Land.WATER, 2, 0)).astype(np.int64)


def evaluate(p, y):
    counts = np.bincount((y * 3 + p.argmax(axis=-1)).ravel(), minlength=9).reshape(3, 3)
    iou = counts.diagonal() / np.maximum(
        1, counts.sum(axis=0) + counts.sum(axis=1) - counts.diagonal()
    )
    tp = p.reshape(-1, 3)[np.arange(y.size), y.ravel()]
    return dict(
        iou=iou.tolist(),
        macro_road_water=float(iou[1:].mean()),
        confusion=counts.tolist(),
        nll=-float(np.log(tp.clip(1.0e-7)).mean()),
        brier=float((np.sum(p**2, axis=-1).ravel() - 2 * tp + 1).mean()),
    )


def run(a):
    if a.epochs < 1 or a.batch < 1 or len(TRAIN) != 16 or len(DEV) != 3 or set(TRAIN) & set(DEV):
        raise ValueError("check splits")
    dev = setup(a.device, memory_gib=a.memory_gib)
    torch.manual_seed(SEED)
    gen = np.random.default_rng(SEED)
    src = Cover(a.cover)
    if set(src.keys) != set(TRAIN + DEV):
        raise ValueError("use only the 19 training tiles")
    x = np.stack([src.read(t, TILE) for t in TRAIN + DEV])
    y = np.stack([target(a.maps, t) for t in TRAIN + DEV])
    n = len(TRAIN)
    train_x = torch.tensor(x.transpose(0, 3, 1, 2).copy())
    train_y = torch.from_numpy(y)
    hist = np.bincount(y[:n].ravel(), minlength=3)
    weight = np.minimum(6, (hist.max() / hist) ** 0.45)
    weights = torch.tensor(weight, dtype=torch.float32, device=dev)
    correction = weights.log()[None, :, None, None]
    model = Alignment().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.0004)
    batches = 16
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * batches, eta_min=0.0003)
    history = []
    best = -np.inf
    size = 80
    for epoch in range(a.epochs):
        model.train()
        costs = []
        for _ in range(batches):
            images, truth = [], []
            for _ in range(a.batch):
                idx = int(gen.integers(n))
                j, i = gen.integers(201 - size, size=2)
                q = int(gen.integers(4))
                xx = train_x[idx, :, j : j + size, i : i + size].rot90(q, (-2, -1))
                yy = train_y[idx, j : j + size, i : i + size].rot90(q, (-2, -1))
                if gen.random() < 0.5:
                    xx, yy = xx.flip(-1), yy.flip(-1)
                images.append(xx)
                truth.append(yy)
            inp = torch.stack(images).to(dev)
            gt = torch.stack(truth).to(dev)
            opt.zero_grad(set_to_none=True)
            logits = model.logits(inp)
            # Correct for the prior change induced by the class weights.
            loss = F.cross_entropy(logits + correction, gt, weight=weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            schedule.step()
            costs.append(loss.detach())
        model.eval()
        with torch.no_grad():
            est = model(train_x[n:].to(dev)).permute(0, 2, 3, 1).cpu().numpy()
        stats = evaluate(est, y[n:])
        value = stats["macro_road_water"] - 0.10 * stats["nll"]
        history.append(
            dict(
                epoch=epoch + 1,
                loss=float(torch.stack(costs).mean().cpu()),
                validation=stats,
                criterion=value,
                driver_mib=used_mib(dev),
            )
        )
        if value > best:
            best = value
            chosen = copy.deepcopy(model).cpu().eval()
            selected = epoch + 1
        print(epoch + 1, stats["iou"], stats["nll"], history[-1]["driver_mib"], flush=True)
    a.out.mkdir(exist_ok=True, parents=True)
    path = a.out / "registration.onnx"
    torch.onnx.export(
        chosen,
        train_x[:1],
        str(path),
        input_names=["fractions"],
        output_names=["posterior"],
        opset_version=17,
        dynamo=False,
    )
    save_file(chosen.state_dict(), a.out / "registration.safetensors")
    engine = Registration(path)
    estimate = np.stack([engine(z) for z in x[n:]])
    with torch.no_grad():
        error = float(np.max(np.abs(estimate - chosen(train_x[n:]).permute(0, 2, 3, 1).numpy())))
    if not error < 1.0e-4:
        raise ValueError("ONNX predictions changed")
    report = dict(
        seed=SEED,
        device=dev,
        fit=TRAIN,
        calibration_tiles=DEV,
        sources=src.digest,
        labels={key: digest(a.maps / key / "reference.npz") for key in TRAIN + DEV},
        classes=["other", "road", "water"],
        features=KINDS,
        weights=weight.tolist(),
        histogram=hist.tolist(),
        steps_per_epoch=batches,
        patch=size,
        batch=a.batch,
        memory_budget_gib=a.memory_gib,
        parameters=sum(p.numel() for p in chosen.parameters()),
        selected=selected,
        history=history,
        validation=evaluate(estimate, y[n:]),
        max_ort_error=error,
        sha256=engine.digest,
        bytes=path.stat().st_size,
    )
    (a.out / "training.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        "selected", selected, report["parameters"], "parameters", report["validation"], flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maps", type=Path, default=Path("runs/urban"))
    p.add_argument("--cover", type=Path, default=Path("examples/zurich/training-cover"))
    p.add_argument("--out", type=Path, default=Path("examples/zurich/registration"))
    p.add_argument("--device", default="auto")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--memory-gib", type=float, default=2)
    run(p.parse_args())
