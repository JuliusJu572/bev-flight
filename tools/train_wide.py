"""Fine-tune the oblique semantic verifier on three stabilised camera views.

The two validation tiles stay fixed. They are used for model selection, not
to estimate downstream flight reliability. Peak device use is sampled.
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
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from train_inspection import ContextSurface, overlap
from wide_data import SEED, TILES, VALIDATION

from bevflight.model import Land
from bevflight.vision.runtime import setup, used_mib
from bevflight.vision.wide import CHANNELS, FOV, HEIGHT, SIDE, TILT, WIDTH
from bevflight.zurich import IDS


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(folder):
    info = json.loads((folder / "manifest.json").read_text())
    if (
        info["seed"] != SEED
        or set(info["tiles"]) != set(TILES)
        or info["side"] != SIDE
        or info["channels"] != CHANNELS
        or info["rig"] != [3, WIDTH, HEIGHT, FOV, TILT]
    ):
        raise ValueError("incorrect dataset")

    def load(keys):
        n = sum(info["tiles"][k]["views"] for k in keys)
        features = np.empty((n, CHANNELS, SIDE, SIDE), np.float16)
        labels = np.empty((n, SIDE, SIDE), np.uint8)
        light = np.empty(n, bool)
        j = 0
        for k in keys:
            path = folder / (k + ".npz")
            if digest(path) != info["tiles"][k]["sha256"]:
                raise ValueError("dataset hash mismatch")
            with np.load(path) as packet:
                count = info["tiles"][k]["views"]
                features[j : j + count] = packet["x"]
                labels[j : j + count] = packet["y"]
                light[j : j + count] = packet["meta"][:, 1] > 0
                j += count
        return torch.from_numpy(features), torch.from_numpy(labels), light

    return info, load([k for k in TILES if k not in VALIDATION]), load(VALIDATION)


def metrics(counts):
    diag = counts.diagonal()
    rows = counts.sum(1)
    iou = diag / (rows + counts.sum(0) - diag).clip(min=1)
    return dict(
        miou=float(iou[rows > 0].mean()),
        iou=iou.tolist(),
        support=rows.tolist(),
        confusion=counts.tolist(),
    )


@torch.inference_mode()
def evaluate(model, values, device):
    model.eval()
    x, y, light = values
    count = np.zeros((2, 6, 6), np.int64)
    for i in range(0, len(x), 16):
        pred = model(x[i : i + 16].to(device, dtype=torch.float32)).argmax(dim=1).cpu().numpy()
        yy = y[i : i + 16].numpy()
        valid = yy != 255
        classes = yy.astype(int) * 6 + pred + light[i : i + 16, None, None] * 36
        count += np.bincount(classes[valid], minlength=72).reshape(2, 6, 6)
    return dict(
        clean=metrics(count[0]), perturbed=metrics(count[1]), overall=metrics(count.sum(0))
    )


def export(model, folder, example):
    import onnxruntime as ort

    model.eval().cpu()
    model.to(memory_format=torch.contiguous_format)
    save_file(model.state_dict(), folder / "surface.safetensors")
    path = folder / "surface.onnx"
    torch.onnx.export(
        model,
        example[:1],
        str(path),
        input_names=["features"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    opt.inter_op_num_threads = 1
    ort_model = ort.InferenceSession(str(path), opt, providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        real = model(example).numpy()
    exports = np.concatenate(
        [ort_model.run(None, {"features": q[None].numpy()})[0] for q in example]
    )
    delta = float(np.max(np.abs(real - exports)))
    if not delta < 0.001:
        raise ValueError("ONNX mismatch")
    return dict(
        onnx_sha256=digest(path),
        onnx_bytes=path.stat().st_size,
        parity_inputs=len(example),
        parity_max_abs=delta,
        parity_label_diff=int(np.count_nonzero(real.argmax(1) != exports.argmax(1))),
    )


def fit(a):
    start = perf_counter()
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    dev = setup(a.device, memory_gib=a.memory_gib)
    info, (x, y, _), val = read(a.data)
    net = ContextSurface()
    initial = a.initial / "surface.safetensors"
    net.load_state_dict(load_file(initial))
    net.to(dev, memory_format=torch.channels_last)
    base = evaluate(net, val, dev)
    print("warm", base["clean"]["miou"], base["perturbed"]["miou"], flush=True)
    counts = np.bincount(y.numpy().ravel(), minlength=256)[:6]
    scale = np.clip((counts.mean() / counts) ** 0.5, 0.65, 3.2)
    weight = torch.tensor(scale, dtype=torch.float32, device=dev)
    batches = (len(x) + a.batch - 1) // a.batch
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.005)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.001, epochs=a.epochs, steps_per_epoch=batches, pct_start=0.17
    )
    curve = []
    peak = used_mib(dev)
    saved = copy.deepcopy(net).cpu()
    best = 0.5 * (base["clean"]["miou"] + base["perturbed"]["miou"])
    selected = 0
    for epoch in range(a.epochs):
        net.train()
        loss_sum = torch.zeros((), device=dev)
        order = torch.from_numpy(rng.permutation(len(x)))
        for step, ix in enumerate(order.split(a.batch)):
            batch = x[ix].to(dev, dtype=torch.float32)
            target = y[ix].to(dev, dtype=torch.long)
            k = int(rng.integers(4))
            if k:
                batch, target = (torch.rot90(t, k, (-2, -1)) for t in (batch, target))
            if rng.integers(2):
                batch, target = batch.flip(-1), target.flip(-1)
            opt.zero_grad(set_to_none=True)
            z = net(batch.contiguous(memory_format=torch.channels_last))
            loss = F.cross_entropy(z, target, weight=weight, ignore_index=255) + 0.55 * overlap(
                z, target
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            schedule.step()
            loss_sum += loss.detach()
            if step % 25 == 0:
                peak = max(peak, used_mib(dev))
        measurement = evaluate(net, val, dev)
        score = 0.5 * (measurement["clean"]["miou"] + measurement["perturbed"]["miou"])
        curve.append(
            dict(epoch=epoch + 1, loss=float(loss_sum) / batches, dev=measurement, score=score)
        )
        if score > best:
            selected = epoch + 1
            best = score
            saved = copy.deepcopy(net).cpu()
        peak = max(peak, used_mib(dev))
        print(
            "epoch",
            epoch + 1,
            round(float(loss_sum) / batches, 4),
            round(measurement["clean"]["miou"], 4),
            round(measurement["perturbed"]["miou"], 4),
            np.round(measurement["overall"]["iou"], 3),
            peak,
            flush=True,
        )
    a.out.mkdir(exist_ok=True, parents=True)
    parity = export(saved, a.out, val[0][:8].float())
    result = dict(
        seed=SEED,
        device=dev,
        classes=[Land(i).name.lower() for i in IDS],
        views=info,
        initial_sha256=digest(initial),
        train=len(x),
        dev=len(val[0]),
        counts=counts.tolist(),
        weights=scale.tolist(),
        params=sum(q.numel() for q in saved.parameters()),
        batch=a.batch,
        epochs=a.epochs,
        before=base,
        selected=selected,
        criterion="max average of clean and perturbed development mIoU",
        after=curve[selected - 1]["dev"] if selected else base,
        curve=curve,
        peak_driver_sample_mib=peak,
        wall_s=round(perf_counter() - start, 3),
        **parity,
    )
    (a.out / "training.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("best", selected, best, result["params"], result["wall_s"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--initial", type=Path, default=Path("examples/zurich/inspection-context"))
    p.add_argument("--out", type=Path, default=Path("examples/zurich/inspection-wide"))
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--device", default="auto")
    p.add_argument("--memory-gib", type=float, default=3.0)
    fit(p.parse_args())
