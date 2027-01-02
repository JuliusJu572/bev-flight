"""Train a compact class-balanced semantic verifier for seen range cells."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from inspection_data import SEED, TILES, VALIDATION
from safetensors.torch import save_file

from bevflight.model import Land
from bevflight.vision.inspection import CHANNELS, SIDE
from bevflight.vision.runtime import setup, used_mib
from bevflight.vision.urban_model import Gate, conv
from bevflight.zurich import IDS


class SurfaceNet(nn.Module):
    """Multi-scale gated convolutions. Output logits on the original grid."""

    def __init__(self):
        super().__init__()
        self.texture = nn.Sequential(conv(CHANNELS, 24), Gate(24), Gate(24))
        self.area = nn.Sequential(conv(24, 40, 2), Gate(40), Gate(40, 2), Gate(40))
        self.score = nn.Sequential(conv(64, 24), Gate(24), nn.Conv2d(24, len(IDS), 1))

    def forward(self, x):
        a = self.texture(x)
        b = F.interpolate(self.area(a), scale_factor=2, mode="bilinear", align_corners=False)
        return self.score(torch.cat((a, b), 1))


class ContextSurface(nn.Module):
    """Three resolutions. Early filters stay local and the coarse branch
    provides context on roads, rooftops and narrow tree-lined channels.
    """

    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(conv(CHANNELS, 32), Gate(32), Gate(32))
        self.area = nn.Sequential(conv(32, 48, 2), Gate(48), Gate(48, 2))
        self.wide = nn.Sequential(conv(48, 64, 2), Gate(64), Gate(64, 2), Gate(64))
        self.decode = nn.Sequential(conv(112, 48), Gate(48))
        self.score = nn.Sequential(
            conv(80, 32), Gate(32), nn.Dropout2d(0.06), nn.Conv2d(32, len(IDS), 1)
        )

    @staticmethod
    def merge(a, b):
        return torch.cat(
            [a, F.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False)], dim=1
        )

    def forward(self, x):
        a = self.local(x)
        b = self.area(a)
        c = self.wide(b)
        return self.score(self.merge(a, self.decode(self.merge(b, c))))


def overlap(logits, y):
    """Macro overlap on labelled cells only, downweighting abundant classes."""
    mask = y != 255
    labels = torch.arange(len(IDS), device=y.device)[None, :, None, None]
    hot = (y[:, None] == labels).float()
    p = logits.softmax(1) * mask[:, None]
    axes = (0, 2, 3)
    return 1.0 - ((2.0 * (p * hot).sum(axes) + 1) / ((p + hot).sum(axes) + 1)).mean()


def load(root, dev_limit=None):
    manifest = json.loads((root / "manifest.json").read_text())
    if set(manifest["tiles"]) != set(TILES) or manifest["seed"] != SEED:
        raise ValueError("unrecognised training inventory")

    def gather(tiles, limit=None):
        # Preallocate once. Keeping 19 NPZ expansions plus a concatenated
        # copy would double the peak unified memory of the training input.
        lengths = [manifest["tiles"][tile]["views"] for tile in tiles]
        if limit is not None:
            if limit < 1 or min(lengths) < limit:
                raise ValueError("not enough validation views")
            lengths = [limit] * len(tiles)
        count = sum(lengths)
        x = np.empty((count, CHANNELS, SIDE, SIDE), np.float16)
        y = np.empty((count, SIDE, SIDE), np.uint8)
        offset = 0
        for tile, n in zip(tiles, lengths, strict=True):
            with np.load(root / (tile + ".npz"), allow_pickle=False) as data:
                if len(data["meta"]) != manifest["tiles"][tile]["views"]:
                    raise ValueError("stale inspection cache")
                x[offset : offset + n] = data["x"][:n]
                y[offset : offset + n] = data["y"][:n]
                offset += n
        return torch.from_numpy(x), torch.from_numpy(y)

    return (
        gather([t for t in TILES if t not in VALIDATION]),
        gather([t for t in TILES if t in VALIDATION], dev_limit),
        manifest,
    )


@torch.inference_mode()
def evaluate(model, x, y, device):
    model.eval()
    table = np.zeros((6, 6), np.int64)
    for xx, yy in zip(x.split(32), y.split(32), strict=True):
        score = model(xx.to(device, dtype=torch.float32))
        pred = score.argmax(dim=1).cpu().numpy()
        mask = yy.numpy() != 255
        table += np.bincount(yy.numpy()[mask].astype(int) * 6 + pred[mask], minlength=36).reshape(
            6, 6
        )
    diag = table.diagonal()
    total = table.sum(1) + table.sum(0) - diag
    iou = diag / total.clip(min=1)
    return dict(
        confusion=table.tolist(),
        iou=iou.tolist(),
        support=table.sum(1).tolist(),
        miou=float(iou[table.sum(1) > 0].mean()),
    )


def train(a):
    start = perf_counter()
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    dev = setup(a.device, memory_gib=a.memory_gib)
    (x, y), (vx, vy), manifest = load(a.data, a.dev_limit)
    counts = np.bincount(y.numpy().ravel(), minlength=256)[:6]
    if min(counts) == 0:
        raise ValueError("missing fit class")
    scale = np.clip((counts.mean() / counts) ** 0.5, 0.65, 3.2)
    weight = torch.tensor(scale, dtype=torch.float32, device=dev)
    model = (SurfaceNet() if a.arch == "small" else ContextSurface()).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.005)
    batches = (len(x) + a.batch - 1) // a.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.002, epochs=a.epochs, steps_per_epoch=batches, pct_start=0.15
    )
    best = -1.0
    peak = 0
    records = []
    a.out.mkdir(parents=True, exist_ok=True)
    for epoch in range(a.epochs):
        model.train()
        order = torch.from_numpy(rng.permutation(len(x)))
        loss_sum = torch.zeros((), device=dev)
        for ix in order.split(a.batch):
            batch = x[ix].to(dev, dtype=torch.float32)
            gt = y[ix].to(dev, dtype=torch.long)
            # The patch axes are world-aligned, every channel is a scalar.
            # Mirroring/rotating the *whole* field preserves neighbourhoods.
            turn = int(rng.integers(4))
            if turn:
                batch, gt = (torch.rot90(q, turn, (-2, -1)) for q in (batch, gt))
            if rng.integers(2):
                batch, gt = batch.flip(-1), gt.flip(-1)
            opt.zero_grad(set_to_none=True)
            pred = model(batch)
            loss = F.cross_entropy(pred, gt, weight=weight, ignore_index=255)
            if a.overlap:
                loss = loss + a.overlap * overlap(pred, gt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            sched.step()
            loss_sum += loss.detach()
        score = evaluate(model, vx, vy, dev)
        peak = max(peak, used_mib(dev) or 0)
        records.append(
            dict(
                epoch=epoch + 1,
                loss=float(loss_sum) / batches,
                dev=score,
                driver_mib=used_mib(dev),
            )
        )
        print(
            epoch + 1,
            round(float(loss_sum) / batches, 4),
            round(score["miou"], 5),
            np.round(score["iou"], 3),
            peak,
            flush=True,
        )
        if score["miou"] > best:
            best = score["miou"]
            saved = copy.deepcopy(model).cpu().eval()
            selected = epoch + 1
    save_file(saved.state_dict(), a.out / "surface.safetensors")
    path = a.out / "surface.onnx"
    example = vx[:1].float()
    torch.onnx.export(
        saved,
        example,
        str(path),
        input_names=["features"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        err = float(
            np.max(
                abs(session.run(None, {"features": example.numpy()})[0] - saved(example).numpy())
            )
        )
    if not err < 0.001:
        raise ValueError("inspection export mismatch")
    report = dict(
        seed=SEED,
        device=dev,
        arch=a.arch,
        overlap=a.overlap,
        dev_limit=a.dev_limit,
        fit_views=len(x),
        dev_views=len(vx),
        views=manifest,
        classes=[Land(i).name.lower() for i in IDS],
        counts=counts.tolist(),
        weights=scale.tolist(),
        batch=a.batch,
        channels=CHANNELS,
        side=SIDE,
        epochs=a.epochs,
        selected=selected,
        parameters=sum(p.numel() for p in saved.parameters()),
        onnx_bytes=path.stat().st_size,
        export_max_abs=err,
        driver_peak_sample_mib=peak,
        wall_s=round(perf_counter() - start, 3),
        curve=records,
    )
    (a.out / "training.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("selected", selected, "miou", best, report["parameters"], report["wall_s"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument(
        "--dev-limit",
        type=int,
        help="use the same first N dev views per tile as a smaller experiment",
    )
    p.add_argument("--arch", choices=("small", "context"), default="small")
    p.add_argument("--overlap", type=float, default=0.0, help="additional macro Dice weight")
    p.add_argument("--device", default="auto")
    p.add_argument("--memory-gib", type=float, default=3.0)
    a = p.parse_args()
    train(a)


if __name__ == "__main__":
    main()
