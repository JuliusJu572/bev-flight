"""Range-conditioned fusion on top of a frozen, adapted image encoder.

All camera geometry used to construct features comes from the *measured*
surface. Dense depth and tile labels are read exclusively as loss targets.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from train_urban import augment, balanced_loss, column_loss, train

from bevflight.model import FlightState, Grid
from bevflight.vision.city_renderer import load_mesh_tile
from bevflight.vision.runtime import setup, used_mib
from bevflight.vision.scan import condition, enrich
from bevflight.vision.urban import Networks
from bevflight.vision.urban_features import anchors, inputs, patch, probabilities
from bevflight.vision.urban_model import ScanColumns, ScanView
from bevflight.zurich import INDEX, MORE, TRAIN, cameras, load_tile
from bevflight.zurich_splits import EXPANSION


def pose(p):
    return FlightState(tuple(p[:3]), yaw=p[3], pitch=p[4], roll=p[5])


def records(args, net, index, rng):
    counts = []
    grid = Grid(200, 200, 5, 2.5, 2.5)
    args.cache.mkdir(parents=True, exist_ok=True)
    data = []
    for i, row in enumerate(index["frames"]):
        with np.load(args.clips / row["file"], allow_pickle=False) as f:
            rgb, d, label, x, y, h, p = (
                f[k] for k in ("rgb", "depth", "label", "x", "y", "height", "pose")
            )
        state = pose(p)
        if i % 2:
            colours = rgb.transpose(0, 3, 1, 2).astype(np.float32) / 127.5 - 1
            augment(colours, rng)
            rgb = np.rint((colours.transpose(0, 2, 3, 1) + 1) * 127.5).astype(np.uint8)
        cams = cameras(state, len(rgb) == 5)
        logits, z = net.forward(0, inputs(rgb, anchors(d), state, cams))
        combined, ids = condition(grid, state, rgb, x, y, h, probabilities(logits), z, cams)
        path = args.cache / row["file"]
        np.savez(
            path,
            feat=combined.astype(np.float16),
            ids=ids.astype(np.int32),
            target=d,
            label=label,
            x=x,
            y=y,
            h=h,
            pose=p,
        )
        data.append((path, row["tile"]))
        counts.append(np.bincount(label.ravel(), minlength=7))
        if i % 250 == 0:
            print("Projected", i, used_mib(net.device), "MiB sampled", flush=True)
    return data, np.stack(counts)


def scan_loss(net, samples, rng, device, weights):
    arrays = []
    for path, _ in samples:
        with np.load(path, allow_pickle=False) as f:
            arrays.append((f["feat"], f["label"], f["target"]))
    x, c, d = (np.concatenate(v) for v in zip(*arrays, strict=True))
    if rng.random() < 0.5:
        x, c, d = (a[..., ::-1].copy() for a in (x, c, d))
    x = x.astype(np.float32)
    # Keep geometry usable when the image classifier is indecisive.
    if rng.random() < 0.2:
        x[:, :7] = 0.85 * x[:, :7] + 0.15 / 7
    logits, depth = net(torch.from_numpy(x).to(device))
    labels = torch.from_numpy(c.astype(np.int64)).to(device)
    truth = torch.from_numpy(d).to(device)
    ok = truth > 0
    error = (depth[:, 0] - truth).abs() / (truth + 1.0)
    return balanced_loss(logits, labels, torch.ones_like(truth), weights) + 4.0 * (
        torch.log1p(error) * ok
    ).sum() / ok.sum().clamp(min=1)


@torch.inference_mode()
def build(head, data, root, device, mesh=False):
    head.eval()
    output = []
    prev = None
    for path, tile in data:
        if tile != prev:
            scene = load_mesh_tile(root, tile, render=False) if mesh else load_tile(root, tile)
            prev = tile
        with np.load(path, allow_pickle=False) as f:
            features = f["feat"].astype(np.float32)
            x, y, h, ids, state = f["x"], f["y"], f["h"], f["ids"], pose(f["pose"])
        logits, z = head(torch.from_numpy(features).to(device))
        prob = probabilities(logits.cpu().numpy())
        rgb = features[:, 8:11].transpose(0, 2, 3, 1)
        local = patch(
            scene.grid, state, x, y, h, prob, z.cpu().numpy(), rgb, cameras(state, len(rgb) == 5)
        )
        values = enrich(scene.grid, local, x, y, h, ids, rgb, prob)
        v, u = local.indices
        target = np.stack([INDEX[scene.semantic[y, x]], scene.top[y, x], scene.ground[y, x]])
        output.append((values[:, v, u].astype(np.float16), v, u, target.astype(np.float32)))
    return output


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("runs/urban"))
    cli.add_argument("--clips", type=Path, default=Path("runs/clips"))
    cli.add_argument("--models", type=Path, default=Path("examples/zurich/adapted"))
    cli.add_argument("--encoder", type=Path, default=Path("runs/base/model.safetensors"))
    cli.add_argument(
        "--compact", action="store_true", help="use portable ViewNet without a transformer"
    )
    cli.add_argument("--init", type=Path, help="warm-start the two range heads")
    cli.add_argument("--cache", type=Path, default=Path("runs/scan-cache"))
    cli.add_argument("--out", type=Path, default=Path("runs/range"))
    cli.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    cli.add_argument("--memory-gib", type=float, default=3.0)
    cli.add_argument("--seed", type=int, default=3207)
    cli.add_argument("--view-steps", type=int, default=1250)
    cli.add_argument("--column-steps", type=int, default=1800)
    cli.add_argument("--batch", type=int, default=3)
    a = cli.parse_args()
    device = setup(a.device, memory_gib=a.memory_gib)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    index = json.loads((a.clips / "train.json").read_text())
    tiles = sorted({f["tile"] for f in index["frames"]})
    if not set(TRAIN) <= set(tiles) <= set((*TRAIN, *MORE, *EXPANSION)):
        raise ValueError("training selection contains an unknown or evaluation tile")
    a.out.mkdir(parents=True, exist_ok=True)
    net = Networks(a.models, device, None if a.compact else a.encoder)
    info = dict(
        tiles=tiles,
        device=device,
        torch=torch.__version__,
        seed=a.seed,
        encoder_sha256=None if a.compact else net.models[0].encoder.digest,
        pairs=len(index["frames"]),
        render_seed=index["seed"],
        clips_per_tile=index["clips_per_tile"],
        mps_limit_gib=a.memory_gib,
        surround=index.get("surround", False),
        targeted=index.get("targeted", False),
        broad=index.get("broad", False),
        mixed=index.get("mixed", False),
        warm=bool(a.init),
        mesh=index.get("mesh", False),
    )
    data, counts = records(a, net, index, rng)
    del net
    head = ScanView()
    if a.init:
        head.load_state_dict(load_file(str(a.init / "scan.safetensors")))
    info["scan"] = train(
        "scan",
        head,
        data,
        scan_loss,
        a.view_steps,
        a.batch,
        rng,
        device,
        a.out,
        counts=counts,
        lr=0.0008 if a.init else 0.002,
    )
    columns = build(head, data, a.root, device, mesh=info["mesh"])
    counts = np.stack([np.bincount(row[-1][0].astype(int), minlength=6) for row in columns])
    columns_model = ScanColumns()
    if a.init:
        columns_model.load_state_dict(load_file(str(a.init / "refined.safetensors")))
    info["refined"] = train(
        "refined",
        columns_model,
        columns,
        column_loss,
        a.column_steps,
        a.batch,
        rng,
        device,
        a.out,
        counts=counts,
        lr=0.0008 if a.init else 0.0017,
    )
    (a.out / "training.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
