"""Fit an optional calibrated BEV readout from sparse five-frame windows.

The three calibration regions are part of the original 19 training tiles.
Only this new model excludes all three. The frozen dual-view baseline may
have seen them, so do not use these results as geographic transfer scores.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from fusion_data import CALIBRATION, SEED, TILES
from safetensors.torch import save_file
from torch.nn import functional as F
from train_inspection import overlap

from bevflight.model import Land
from bevflight.vision.fusion import CHANNELS, SIDE
from bevflight.vision.fusion_model import FusionHead
from bevflight.vision.runtime import setup, used_mib
from bevflight.zurich import IDS


@torch.no_grad()
def average(target, source, fraction):
    """Smooth parameters and running moments without retaining old batches."""
    for a, b in zip(target.state_dict().values(), source.state_dict().values(), strict=True):
        if a.is_floating_point():
            a.lerp_(b, fraction)
        else:
            a.copy_(b)


def open_data(root):
    manifest = json.loads((root / "manifest.json").read_text())
    if set(manifest) != set(TILES):
        raise ValueError("incomplete collection")
    seen = set()
    fit, dev = [], []
    counts = np.zeros(len(IDS), np.int64)
    for j, tile in enumerate(TILES):
        entry = manifest[tile]
        spec = entry["spec"]
        seen.add(tuple(sorted(spec["init"].items())))
        if (
            spec["tile"] != tile
            or spec["side"] != SIDE
            or spec["channels"] != CHANNELS
            or spec["seed"] != SEED + j
            or entry["poses"] != 5 * spec["clips"]
        ):
            raise ValueError("wrong clip inventory")
        path = root / (tile + ".npz")
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError("training data mismatch")
        with np.load(path, allow_pickle=False) as d:
            x, y, pix, offsets = (d[k] for k in ("f", "gt", "pix", "offsets"))
        if (
            len(x) != len(y)
            or len(x) != len(pix)
            or x.shape[1] != CHANNELS
            or offsets[0] != 0
            or any(np.diff(offsets) <= 0)
            or len(offsets) != entry["poses"] + 1
            or offsets[-1] != len(x)
            or pix.max() >= SIDE * SIDE
            or y.max() >= len(IDS)
        ):
            raise ValueError("invalid sparse training indices")
        if tile not in CALIBRATION:
            counts += np.bincount(y, minlength=len(IDS))
        split = dev if tile in CALIBRATION else fit
        for left, right in zip(offsets[:-1], offsets[1:], strict=True):
            split.append((x[left:right], pix[left:right], y[left:right]))
    if len(seen) != 1 or counts.min() == 0:
        raise ValueError("unmatched base models or missing class")
    return fit, dev, counts, manifest


def pack(samples, keys, device):
    # Keep the corpus sparse (~1 GiB). Densify only the current batch.
    a = np.zeros((len(keys), SIDE * SIDE, CHANNELS), np.float16)
    b = np.full((len(keys), SIDE * SIDE), 255, np.uint8)
    for j, i in enumerate(keys):
        x, pix, y = samples[i]
        a[j, pix] = x
        b[j, pix] = y
    f = torch.from_numpy(a.reshape(-1, SIDE, SIDE, CHANNELS)).permute(0, 3, 1, 2)
    truth = torch.from_numpy(b.reshape(-1, SIDE, SIDE))
    return f.to(device, dtype=torch.float32), truth.to(device, dtype=torch.long)


def scores(matrix):
    diag = matrix.diagonal()
    labels = matrix.sum(1)
    union = labels + matrix.sum(0) - diag
    iou = diag / union.clip(min=1)
    return dict(
        miou=float(iou[labels > 0].mean()),
        iou=iou.tolist(),
        support=labels.tolist(),
        confusion=matrix.tolist(),
    )


@torch.inference_mode()
def validate(model, samples, device, batch):
    model.eval()
    matrix = np.zeros((6, 6), np.int64)
    for start in range(0, len(samples), batch):
        x, y = pack(samples, range(start, min(start + batch, len(samples))), device)
        guess = model(x).argmax(1).cpu().numpy()
        truth = y.cpu().numpy()
        keep = truth != 255
        matrix += np.bincount(6 * truth[keep] + guess[keep], minlength=36).reshape(6, 6)
    return scores(matrix)


def train(a):
    timer = perf_counter()
    device = setup(a.device, memory_gib=a.memory_gib)
    fit, dev, count, manifest = open_data(a.data)
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    w = np.clip((count.mean() / count) ** a.balance, 0.6, 3.2)
    weights = torch.tensor(w, device=device, dtype=torch.float32)
    net = FusionHead(a.width).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.006)
    batches = (len(fit) + a.batch - 1) // a.batch
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, 0.002, epochs=a.epochs, steps_per_epoch=batches, pct_start=0.13
    )
    candidate = copy.deepcopy(net).requires_grad_(False) if a.averaging else net
    updates = 0
    best = -1.0
    trace = []
    a.out.mkdir(exist_ok=True, parents=True)
    for epoch in range(1, a.epochs + 1):
        net.train()
        order = rng.permutation(len(fit))
        loss_sum = torch.zeros((), device=device)
        for k in range(batches):
            x, y = pack(fit, order[k * a.batch : (k + 1) * a.batch], device)
            quarter = int(rng.integers(4))
            if quarter:
                x, y = (torch.rot90(v, quarter, (-2, -1)) for v in (x, y))
            if rng.random() < 0.5:
                x, y = x.flip(-1), y.flip(-1)
            # Occasionally remove the base semantic vote, preserving texture,
            # measured features, height and the no-evidence mask.
            if rng.random() < a.dropout:
                x[:, 1:13] = x[:, :1].expand(-1, 12, -1, -1) / 6.0
                x[:, 13:19] = 0.0
            optimizer.zero_grad(set_to_none=True)
            logits = net(x)
            loss = F.cross_entropy(logits, y, weight=weights, ignore_index=255)
            if a.overlap:
                loss = loss + a.overlap * overlap(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            optimizer.step()
            schedule.step()
            loss_sum += loss.detach()
            if a.averaging and (k + 1) % 12 == 0:
                updates += 1
                average(candidate, net, max(1.0 / updates, 1.0 - a.averaging))
        if a.averaging and not updates:
            average(candidate, net, 1.0)
        report = validate(candidate, dev, device, a.batch)
        trace.append(
            dict(
                epoch=epoch,
                loss=float(loss_sum) / batches,
                dev=report,
                sampled_driver_mib=used_mib(device),
                seconds=round(perf_counter() - timer, 3),
            )
        )
        print(
            epoch,
            round(float(loss_sum) / batches, 4),
            round(report["miou"], 5),
            np.round(report["iou"], 3),
            used_mib(device),
            trace[-1]["seconds"],
            flush=True,
        )
        if report["miou"] > best:
            best = report["miou"]
            selected = epoch
            saved = copy.deepcopy(candidate).cpu().eval()
            save_file(saved.state_dict(), a.out / "fusion.safetensors")
    # Compare a held-out measurement with the actual deployment provider.
    import onnxruntime as ort

    x, _ = pack(dev, [0], "cpu")
    f = a.out / "fusion.onnx"
    torch.onnx.export(
        saved,
        x,
        str(f),
        input_names=["features"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(f), options, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        diff = float(abs(session.run(None, {"features": x.numpy()})[0] - saved(x).numpy()).max())
    if not diff < 0.001:
        raise ValueError("ONNX export diverged")
    result = dict(
        seed=SEED,
        device=device,
        calibration=CALIBRATION,
        fit_views=len(fit),
        dev_views=len(dev),
        class_names=[Land(x).name for x in IDS],
        fit_count=count.tolist(),
        weight=w.tolist(),
        views=manifest,
        arch="FusionHead",
        width=a.width,
        epochs=a.epochs,
        batch=a.batch,
        averaging=a.averaging,
        overlap=a.overlap,
        balance=a.balance,
        dropout=a.dropout,
        selected=selected,
        curve=trace,
        parameters=sum(p.numel() for p in saved.parameters()),
        onnx_bytes=f.stat().st_size,
        export_max_abs=diff,
        wall_s=round(perf_counter() - timer, 3),
    )
    (a.out / "training.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("selected", selected, best, result["parameters"], result["wall_s"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default="auto")
    p.add_argument("--memory-gib", default=3.0, type=float)
    p.add_argument("--width", default=24, type=int)
    p.add_argument("--batch", default=16, type=int)
    p.add_argument("--epochs", default=15, type=int)
    p.add_argument("--balance", default=0.42, type=float)
    p.add_argument("--overlap", default=0.55, type=float)
    p.add_argument("--dropout", default=0.12, type=float)
    p.add_argument(
        "--averaging",
        default=0.0,
        type=float,
        help="EMA retention every 12 steps, zero to disable",
    )
    args = p.parse_args()
    if not 0 <= args.averaging < 1:
        p.error("invalid EMA retention")
    train(args)
