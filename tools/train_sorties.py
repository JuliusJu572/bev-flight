"""Learn a compact semantic readout from automatic flight records only.

Keep the two original Lite stages frozen. Two runs have exactly the same
initialisation, number of updates, pose order and spatial augmentation.
Only the second sees photometric augmentation. Two further fits share
the augmentation, initial weights, loss weights and full training schedule.
They add six random or six class-targeted flights respectively.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import save_file
from sortie_data import (
    CALIBRATION,
    CHANNELS,
    LENGTHS,
    SEED,
    SENSOR,
    SIDE,
    TILES,
    N,
    digest,
)
from torch.nn import functional as F
from train_fusion import pack, validate
from train_inspection import overlap

from bevflight.vision.fusion_model import FusionHead
from bevflight.vision.runtime import setup, used_mib

WIDTH = 16
VARIANTS = ("original", "augmented")


def samples(folder):
    info = json.loads((folder / "collection.json").read_text())
    if (
        info["poses"] != N
        or info["lengths"] != list(LENGTHS)
        or list(info["tiles"]) != list(TILES)
        or info["seed"] != SEED
        or info["base_sha256"] != {k: digest(SENSOR / k) for k in ("view.onnx", "columns.onnx")}
    ):
        raise ValueError("use an intact 19-flight collection and matching Lite model")
    fit, dev = [], [[], []]
    counts = np.zeros(6, np.int64)
    for tile, rec in info["tiles"].items():
        f = folder / (tile + ".npz")
        if digest(f) != rec["sha256"] or (
            (tile in CALIBRATION) != (rec["split"] == "calibration")
        ):
            raise ValueError("changed feature data or calibration split")
        with np.load(f, allow_pickle=False) as a:
            x, p, y, ix = (a[k] for k in ("features", "pix", "labels", "offsets"))
        if (
            len(ix) != sum(LENGTHS) + 1
            or ix[0] != 0
            or ix[-1] != len(y)
            or x.shape != (3, len(y), CHANNELS)
            or len(p) != len(y)
            or np.any(p >= SIDE**2)
            or not np.all(np.diff(ix) > 0)
            or np.bincount(y, minlength=6).tolist() != rec["labels"]
        ):
            raise ValueError("bad captured grid")
        if tile not in CALIBRATION:
            counts += np.asarray(rec["labels"])
        for left, right in zip(ix[:-1], ix[1:], strict=True):
            triplet = [(x[n, left:right], p[left:right], y[left:right]) for n in range(3)]
            if tile in CALIBRATION:
                for j, block in enumerate(dev):
                    block.append(triplet[j * 2])
            else:
                fit.append(triplet)
    if (
        len(fit) != 240
        or len(dev[0]) != 45
        or not np.array_equal(counts.sum(), sum(len(item[0][1]) for item in fit))
    ):
        raise ValueError("unmatched labels or missing flight")
    return info, fit, dev, counts


def extra(folder, key, rec):
    f = folder / (key + ".npz")
    if digest(f) != rec["sha256"] or rec["poses"] != 90:
        raise ValueError("wrong supplemental sample")
    with np.load(f, allow_pickle=False) as a:
        x, p, y, ix = (a[k] for k in ("features", "pix", "labels", "offsets"))
    if (
        len(ix) != 91
        or ix[0] != 0
        or ix[-1] != len(y)
        or x.shape != (3, len(y), CHANNELS)
        or len(p) != len(y)
        or np.any(p >= SIDE**2)
        or not np.all(np.diff(ix) > 0)
        or np.bincount(y, minlength=6).tolist() != rec["labels"]
    ):
        raise ValueError("supplemental samples are inconsistent")
    return [
        [(x[n, left:right], p[left:right], y[left:right]) for n in range(3)]
        for left, right in zip(ix[:-1], ix[1:], strict=True)
    ]


def export(net, folder, key, dev):
    import onnxruntime as ort

    out = folder / (key + ".onnx")
    saved = folder / (key + ".safetensors")
    save_file(net.state_dict(), saved)
    x, _ = pack(dev[0], [0], "cpu")
    torch.onnx.export(
        net,
        x,
        str(out),
        input_names=["features"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(out), opts, providers=["CPUExecutionProvider"])
    diff = 0.0
    changed = 0
    valid = 0
    with torch.inference_mode():
        for sampleset in dev:
            for i in range(len(sampleset)):
                x, y = pack(sampleset, [i], "cpu")
                a = net(x).numpy()
                b = session.run(None, {"features": x.numpy()})[0]
                if not np.isfinite(b).all():
                    raise ValueError("non-finite export")
                diff = max(diff, float(np.max(np.abs(a - b))))
                mask = y.numpy() != 255
                valid += int(mask.sum())
                changed += int(((a.argmax(1) != b.argmax(1)) & mask).sum())
    if diff > 1e-3 or changed > valid * 1e-4:
        raise ValueError("significant drift on observed calibration columns")
    return dict(
        sha256=digest(out),
        bytes=out.stat().st_size,
        checkpoint_sha256=digest(saved),
        max_abs=diff,
        labels_changed=changed,
        labels_checked=valid,
    )


def train(args, device, fit, dev, count, key):
    timer = perf_counter()
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = FusionHead(WIDTH).to(device)
    start_hash = hashlib.sha256()
    for value in net.state_dict().values():
        start_hash.update(value.detach().cpu().numpy().tobytes())
    opt = torch.optim.AdamW(net.parameters(), lr=0.0019, weight_decay=0.006)
    batches = (len(fit) + args.batch - 1) // args.batch
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.0019, epochs=args.epochs, steps_per_epoch=batches, pct_start=0.14
    )
    # The floor avoids unbounded weights when a class is absent on actual routes.
    w = np.clip((count.mean() / np.maximum(count, 1)) ** 0.4, 0.55, 3.5)
    w = torch.as_tensor(w, dtype=torch.float32, device=device)
    curve = []
    best = -1.0
    draw = hashlib.sha256()
    votes = np.zeros(3, np.int64)
    for epoch in range(args.epochs):
        net.train()
        order = rng.permutation(len(fit))
        variants = (
            (np.arange(len(fit)) + epoch) % 3 if key != "original" else np.zeros(len(fit), int)
        )
        items = [g[i] for g, i in zip(fit, variants, strict=True)]
        votes += np.bincount(variants, minlength=3)
        total = torch.zeros((), device=device)
        for j in range(0, len(fit), args.batch):
            ix = order[j : j + args.batch]
            x, y = pack(items, ix, device)
            rot, flip = rng.integers(4), rng.random() < 0.5
            draw.update(ix.astype("<i4").tobytes() + bytes([int(rot), int(flip)]))
            if rot:
                x, y = (torch.rot90(q, int(rot), (-2, -1)) for q in (x, y))
            if flip:
                x, y = x.flip(-1), y.flip(-1)
            opt.zero_grad(set_to_none=True)
            z = net(x)
            loss = F.cross_entropy(z, y, ignore_index=255, weight=w) + 0.55 * overlap(z, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
            schedule.step()
            total += loss.detach()
        clean, noisy = [validate(net, data, device, args.batch) for data in dev]
        value = (clean["miou"] + noisy["miou"]) / 2
        curve.append(
            dict(
                epoch=epoch + 1,
                training_loss=float(total) / batches,
                clean=clean,
                perturbed=noisy,
                score=value,
                driver_mib=used_mib(device),
            )
        )
        if value > best:
            selected = epoch + 1
            saved = deepcopy(net).cpu().eval()
            best = value
        print(
            key,
            epoch + 1,
            round(clean["miou"], 5),
            round(noisy["miou"], 5),
            used_mib(device),
            round(perf_counter() - timer, 2),
            flush=True,
        )
    run = dict(
        start_sha256=start_hash.hexdigest(),
        order_sha256=draw.hexdigest(),
        variants=votes.tolist(),
        epochs=args.epochs,
        weight=w.tolist(),
        selected=selected,
        updates=args.epochs * batches,
        parameters=sum(p.numel() for p in saved.parameters()),
        curve=curve,
        training_s=round(perf_counter() - timer, 3),
        export=export(saved, args.out, key, dev),
    )
    return run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("runs/sorties"))
    p.add_argument("--out", type=Path, default=Path("runs/sortie-models"))
    p.add_argument(
        "--additional", action="store_true", help="also compare two matched 6-flight supplements"
    )
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--device", default="auto")
    p.add_argument("--memory-gib", type=float, default=3)
    a = p.parse_args()
    if not (3 <= a.epochs <= 90 and a.epochs % 3 == 0 and 1 <= a.batch <= 32):
        p.error(
            "use a multiple of three epochs for equal optical exposure counts and batch 1 to 32"
        )
    a.out.mkdir(exist_ok=True, parents=True)
    device = setup(a.device, memory_gib=a.memory_gib)
    info, fit, dev, count = samples(a.data)
    data = dict(
        views=info,
        seed=SEED,
        device=device,
        batch=a.batch,
        width=WIDTH,
        fit=len(fit),
        calibration=len(dev[0]),
        calibration_tiles=CALIBRATION,
        counts=count.tolist(),
        arms={},
    )
    manifest = {}
    pairs = [VARIANTS]
    if a.additional:
        more = json.loads((a.data / "extra.json").read_text())
        if more["base"] != digest(a.data / "collection.json"):
            raise ValueError("different collection")
        data["supplement"] = more
        pairs.append(("random", "targeted"))
    for key in (v for pair in pairs for v in pair):
        supplied = fit if key in VARIANTS else fit + extra(a.data, key, more["runs"][key])
        # Freeze loss weights at the original 16-tile frequencies for both supplements.
        result = train(a, device, supplied, dev, count, key)
        result["poses"] = len(supplied)
        data["arms"][key] = result
        manifest[key + ".onnx"] = result["export"]
        print("selected", key, result["selected"], result["export"], flush=True)
    for label in ("start_sha256", "order_sha256", "updates", "weight", "parameters"):
        for left, right in pairs:
            if data["arms"][left][label] != data["arms"][right][label]:
                raise ValueError(f"unpaired runs at {label}")
    for name, report in (("training", data), ("manifest", dict(files=manifest))):
        (a.out / (name + ".json")).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
