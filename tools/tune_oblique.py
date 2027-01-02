"""Test small water footprints with the same oblique inspector and five-pose vote.

Fine-tune on a mix of the original survey and additional oblique views.
Validation includes both original and focused views of two withheld tiles.
Do not select the checkpoint by downstream flight results.
"""

from __future__ import annotations

import argparse
import copy
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from focus_views import SEED as FOCUS
from inspection_data import SEED, TILES, VALIDATION
from safetensors.torch import load_file, save_file
from train_inspection import ContextSurface, overlap

from bevflight.model import Land
from bevflight.report import dumps
from bevflight.vision.inspection import CHANNELS, SIDE
from bevflight.vision.runtime import setup, used_mib
from bevflight.zurich import IDS, INDEX

ROOT = Path(__file__).resolve().parents[1]
START = ROOT / "examples/zurich/inspection-context/surface.safetensors"
OUTPUT = ROOT / "examples/zurich/inspection-focus"
WATER = int(INDEX[int(Land.WATER)])
RANDOM = 194826
CAP = 48


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def dataset(folder, keys, seed, limit=None):
    spec = json.loads((folder / "manifest.json").read_text())
    if spec["seed"] != seed or set(spec["tiles"]) != set(TILES):
        raise ValueError("unexpected training sample")
    sizes = [spec["tiles"][k]["views"] for k in keys]
    if limit is not None:
        if min(sizes) < limit:
            raise ValueError("not enough examples")
        sizes = [limit] * len(keys)
    x = np.empty((sum(sizes), CHANNELS, SIDE, SIDE), np.float16)
    y = np.empty((len(x), SIDE, SIDE), np.uint8)
    off = 0
    gen = np.random.default_rng(RANDOM + seed)
    for k, n in zip(keys, sizes, strict=True):
        with np.load(folder / (k + ".npz"), allow_pickle=False) as z:
            indices = gen.permutation(len(z["meta"]))[:n]
            x[off : off + n] = z["x"][indices]
            y[off : off + n] = z["y"][indices]
            off += n
    if not np.isin(y, [0, 1, 2, 3, 4, 5, 255]).all():
        raise ValueError("bad labels")
    return torch.from_numpy(x), torch.from_numpy(y)


def stats(cm):
    tp = cm.diagonal()
    total = cm.sum(0) + cm.sum(1) - tp
    iou = tp / np.maximum(total, 1)
    return dict(iou=iou.tolist(), miou=float(iou[total > 0].mean()), confusion=cm.tolist())


@torch.inference_mode()
def measure(model, data, dev):
    model.eval()
    cm = np.zeros((6, 6), np.int64)
    rare = np.zeros_like(cm)
    tp = pos = det = 0
    x, y = data
    for xx, yy in zip(x.split(24), y.split(24), strict=True):
        p = model(xx.to(dev, dtype=torch.float32)).softmax(1).cpu().numpy()
        gt = yy.numpy().astype(np.int64)
        good = gt != 255
        small = ((gt == WATER).sum((1, 2), keepdims=True) <= CAP) & good
        pred = p.argmax(1)
        cm += np.bincount((6 * gt + pred)[good], minlength=36).reshape(6, 6)
        rare += np.bincount((6 * gt + pred)[small], minlength=36).reshape(6, 6)
        # Include dry frames in precision. This is a single-view diagnostic,
        # not the actual fusion rule, and gives the model no chart information.
        wet = p[:, WATER] >= 0.05
        tp += int(np.count_nonzero((gt == WATER) & small & wet))
        pos += int(np.count_nonzero((gt == WATER) & small))
        det += int(np.count_nonzero(small & wet))
    return dict(
        views=len(y),
        all=stats(cm),
        thin=stats(rare),
        low_gate=dict(
            hits=tp,
            positive=pos,
            detections=det,
            recall=tp / max(pos, 1),
            precision=tp / max(det, 1),
        ),
    )


def quality(sets):
    return float(
        np.mean(
            [
                0.4 * s["all"]["miou"]
                + 0.2 * s["all"]["iou"][WATER]
                + 0.4 * s["thin"]["iou"][WATER]
                for s in sets.values()
            ]
        )
    )


def fit(a):
    import onnxruntime as ort

    tic = perf_counter()
    torch.manual_seed(RANDOM)
    rng = np.random.default_rng(RANDOM)
    dev = setup(a.device, memory_gib=a.memory_gib)
    model = ContextSurface()
    model.load_state_dict(load_file(START))
    model = model.to(dev)
    fit_tiles = [k for k in TILES if k not in VALIDATION]
    parts = [dataset(a.original, fit_tiles, SEED, 144), dataset(a.focus, fit_tiles, FOCUS)]
    val = dict(
        original=dataset(a.original, VALIDATION, SEED), focused=dataset(a.focus, VALIDATION, FOCUS)
    )
    counts = sum(np.bincount(y.numpy().ravel(), minlength=256)[:6] for _, y in parts)
    weight = torch.tensor(
        np.clip((counts.mean() / counts) ** 0.5, 0.65, 3.2), device=dev, dtype=torch.float32
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.00055, weight_decay=0.005)
    labels = [(d, i) for d, (_, y) in enumerate(parts) for i in range(len(y))]
    steps = (len(labels) + a.batch - 1) // a.batch
    decay = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.00055, epochs=a.epochs, steps_per_epoch=steps, pct_start=0.18
    )
    history = []
    peak = 0
    best = -1.0
    for epoch in range(a.epochs + 1):
        total = torch.zeros((), device=dev)
        if epoch:
            model.train()
            order = rng.permutation(len(labels))
            for offset in range(0, len(order), a.batch):
                ids = [labels[pos] for pos in order[offset : offset + a.batch]]
                x, y = (torch.stack([parts[g][axis][i] for g, i in ids]) for axis in (0, 1))
                x, y = x.to(dev, dtype=torch.float32), y.to(dev, dtype=torch.int64)
                turn = int(rng.integers(4))
                if turn:
                    x, y = (torch.rot90(q, turn, (-2, -1)) for q in (x, y))
                if rng.integers(2):
                    x, y = x.flip(-1), y.flip(-1)
                opt.zero_grad(set_to_none=True)
                pred = model(x)
                loss_map = F.cross_entropy(
                    pred, y, ignore_index=255, weight=weight, reduction="none"
                )
                wet = y == WATER
                thin = wet & (wet.sum((1, 2), keepdim=True) <= CAP)
                factor = 1.0 + 3.0 * thin.float()
                loss = (loss_map * factor).sum() / ((y != 255) * factor).sum().clamp_min(
                    1
                ) + 0.30 * overlap(pred, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                opt.step()
                decay.step()
                total += loss.detach()
        metrics = {k: measure(model, v, dev) for k, v in val.items()}
        score = quality(metrics)
        peak = max(peak, used_mib(dev) or 0)
        history.append(
            dict(epoch=epoch, loss=float(total) / steps if epoch else None, score=score, **metrics)
        )
        if score > best:
            best = score
            selected = epoch
            saved = copy.deepcopy(model).cpu().eval()
        print(
            epoch,
            round(score, 5),
            [
                (k, round(s["all"]["miou"], 4), round(s["thin"]["iou"][WATER], 4))
                for k, s in metrics.items()
            ],
            peak,
            flush=True,
        )
    a.out.mkdir(parents=True, exist_ok=True)
    save_file(saved.state_dict(), a.out / "surface.safetensors")
    dest = a.out / "surface.onnx"
    batch = val["focused"][0][:8].float()
    torch.onnx.export(
        saved,
        batch[:1],
        str(dest),
        input_names=["features"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(str(dest), opts, providers=["CPUExecutionProvider"])
    y = np.stack([session.run(None, {"features": v[None]})[0][0] for v in batch.numpy()])
    with torch.no_grad():
        error = float(np.max(abs(y - saved(batch).numpy())))
    if error >= 1.0e-3:
        raise ValueError("ONNX parity")
    report = dict(
        seed=RANDOM,
        device=dev,
        fit=fit_tiles,
        validation=VALIDATION,
        base_sha256=digest(START),
        sha256=digest(dest),
        batch=a.batch,
        epochs=a.epochs,
        data=[json.loads((f / "manifest.json").read_text()) for f in (a.original, a.focus)],
        channels=CHANNELS,
        side=SIDE,
        classes=[Land(n).name.lower() for n in IDS],
        fit_views=[len(p[0]) for p in parts],
        fit_cells=counts.tolist(),
        small_at_most=CAP,
        loss_factor=4.0,
        export_max_abs=error,
        parameters=sum(p.numel() for p in saved.parameters()),
        onnx_bytes=dest.stat().st_size,
        history=history,
        selected=selected,
        driver_peak_sample_mib=peak,
        wall_s=round(perf_counter() - tic, 3),
        budget_gib=a.memory_gib,
    )
    (a.out / "training.json").write_text(dumps(report) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", type=Path, default=Path("runs/inspection-384"))
    p.add_argument("--focus", type=Path, default=Path("runs/focus"))
    p.add_argument("--out", type=Path, default=OUTPUT)
    p.add_argument("--epochs", type=int, default=7)
    p.add_argument("--device", default="auto")
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--memory-gib", type=float, default=3)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if not a.check:
        fit(a)
    t = json.loads((a.out / "training.json").read_text())
    scores = [quality({k: z[k] for k in ("original", "focused")}) for z in t["history"]]
    if (
        t["selected"] != int(np.argmax(scores))
        or t["base_sha256"] != digest(START)
        or t["sha256"] != digest(a.out / "surface.onnx")
        or t["export_max_abs"] >= 0.001
        or set(t["fit"]) != set(TILES) - set(VALIDATION)
        or t["validation"] != list(VALIDATION)
        or not np.allclose(scores, [z["score"] for z in t["history"]])
    ):
        raise ValueError("stale oblique head")
    print(
        "selected",
        t["selected"],
        t["parameters"],
        "parameters",
        t["driver_peak_sample_mib"],
        "MiB sampled",
    )


if __name__ == "__main__":
    main()
