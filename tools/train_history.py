"""Fit a gated semantic adjustment on causal five-frame clips.

Use the projection cache created by train_scan for the same training index.
The sparse range bounds, altitude limits and physical checks remain unchanged.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from train_scan import build, pose
from train_urban import balanced_loss, train

from bevflight.model import Grid
from bevflight.vision.runtime import setup, used_mib
from bevflight.vision.temporal_columns import CHANNELS, combine
from bevflight.vision.urban import History, Sample
from bevflight.vision.urban_features import SIDE, probabilities
from bevflight.vision.urban_model import ScanColumns, ScanView, TemporalColumns
from bevflight.zurich import MORE, TRAIN
from bevflight.zurich_splits import EXPANSION


@torch.inference_mode()
def sequences(a, device, rows, mesh=False):
    grid = Grid(200, 200, 5, 2.5, 2.5)
    data = [(a.cache / r["file"], r["tile"]) for r in rows]
    head = ScanView()
    head.load_state_dict(load_file(str(a.init / "scan.safetensors")))
    net = ScanColumns()
    net.load_state_dict(load_file(str(a.init / "refined.safetensors")))
    net.eval().to(device)
    columns = build(head.to(device), data, a.root, device, mesh=mesh)
    output = []
    prev = None
    for i, (r, (features, v, u, target)) in enumerate(zip(rows, columns, strict=True)):
        name = (r["tile"], r["clip"])
        if name != prev:
            hist = History()
            prev = name
        with np.load(a.cache / r["file"], allow_pickle=False) as f:
            state = pose(f["pose"])
            x, y, h = f["x"].astype(int), f["y"].astype(int), f["h"]
        # Ensure no accidental reuse across clips, acquisitions or tiles.
        ix, iy = grid.index(*state.position[:2])
        if not (np.array_equal(u, x - ix + SIDE // 2) and np.array_equal(v, y - iy + SIDE // 2)):
            raise ValueError("projection cache mismatch")
        inp = np.zeros((1, 43, SIDE, SIDE), np.float32)
        inp[0][:, v, u] = features
        logit, z, floor = (t.cpu().numpy() for t in net(torch.from_numpy(inp).to(device)))
        sample = Sample(
            y * grid.width + x,
            probabilities(logit)[0][:, v, u].T,
            z[0, 0, v, u],
            floor[0, 0, v, u],
            h,
            features[4].astype(np.float32),
            features[22:43].T,
        )
        estimate = hist.add(r["frame"], sample)
        a0 = combine(estimate, hist.frames)
        output.append((a0.T.astype(np.float16), v, u, target[0].astype(np.uint8)))
        if i % 400 == 0:
            print("Window", i, "driver MiB", used_mib(device), flush=True)
    return output


def loss(net, batch, rng, device, weights):
    x = np.zeros((len(batch), CHANNELS, SIDE, SIDE), np.float32)
    y = np.zeros((len(batch), SIDE, SIDE), np.int64)
    for i, (features, v, u, target) in enumerate(batch):
        x[i][:, v, u] = features
        y[i, v, u] = target
    k = int(rng.integers(4))
    x, y = (np.rot90(z, k, axes=(-2, -1)) for z in (x, y))
    if rng.random() < 0.5:
        x, y = x[..., ::-1], y[..., ::-1]
    values = torch.from_numpy(x.copy()).to(device)
    labels = torch.from_numpy(y.copy()).to(device)
    (logits,) = net(values)
    valid = values[:, 0]
    # A moderate residual prior discourages inventing a new class when a cell
    # has almost no image evidence. Counts control both drawing and weighting.
    penalty = (logits - torch.log(values[:, 1:7].clamp(min=1.0e-4))).square().mean(1)
    return balanced_loss(logits, labels, valid, np.sqrt(weights)) + 0.035 * (
        penalty * valid
    ).sum() / valid.sum().clamp(min=1)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("runs/urban"))
    cli.add_argument("--clips", type=Path, default=Path("runs/sweep11"))
    cli.add_argument("--cache", type=Path, default=Path("runs/ring-cache"))
    cli.add_argument("--init", type=Path, default=Path("examples/zurich/scan"))
    cli.add_argument("--out", type=Path, default=Path("runs/history"))
    cli.add_argument("--seed", type=int, default=8124)
    cli.add_argument("--steps", type=int, default=1550)
    cli.add_argument("--batch", type=int, default=3)
    cli.add_argument("--device", default="auto", choices=("auto", "mps", "cuda", "cpu"))
    cli.add_argument("--memory-gib", type=float, default=3.0)
    a = cli.parse_args()
    if a.init.resolve() == a.out.resolve() or min(a.steps, a.batch) < 1:
        cli.error("use a separate output folder with positive steps and batch")
    index = json.loads((a.clips / "train.json").read_text())
    tiles = sorted({r["tile"] for r in index["frames"]})
    if not set(TRAIN) <= set(tiles) <= set((*TRAIN, *MORE, *EXPANSION)):
        raise ValueError("unknown or evaluation tile")
    if not index.get("surround"):
        cli.error("use the five-camera training cache")
    a.out.mkdir(exist_ok=True, parents=True)
    device = setup(a.device, memory_gib=a.memory_gib)
    torch.manual_seed(a.seed)
    data = sequences(a, device, index["frames"], index.get("mesh", False))
    counts = np.stack([np.bincount(row[-1], minlength=6) for row in data])
    info = dict(
        seed=a.seed,
        tiles=tiles,
        mesh=index.get("mesh", False),
        device=device,
        torch=torch.__version__,
        poses=len(data),
        render_seed=index["seed"],
        mps_limit_gib=a.memory_gib,
        weight_exponent=0.5,
    )
    info["temporal"] = train(
        "temporal",
        TemporalColumns(),
        data,
        loss,
        a.steps,
        a.batch,
        np.random.default_rng(a.seed),
        device,
        a.out,
        counts=counts,
        lr=0.0012,
    )
    for key in ["scan", "refined"]:
        shutil.copyfile(a.init / f"{key}.safetensors", a.out / f"{key}.safetensors")
    (a.out / "training.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
