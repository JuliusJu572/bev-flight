"""Fit a compact depth and class residual on sixteen Zürich areas only.

Each step mixes two independent tiles. The three remaining development
areas select the epoch using class overlap and non-anchor depth error.
Commands and their success labels do not enter this program.
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from air_pairs import OUT
from fused_maps import CALIBRATION, FIT, KIT, digest, read
from pair_features import FILE, WIDTH, item
from pair_model import DESIGNS, Head, objective
from safetensors.torch import load_file, save_file

from bevflight.report import dumps
from bevflight.vision.pixel_head import Residual
from bevflight.vision.runtime import setup, used_mib

SEED = 404521
STEPS = 192
BATCH = 10
CROP = 64
EPOCHS = 10
BASE = KIT / "paired"


def blocks(root, rng):
    """Keep no more than two training shards mapped, 518 MiB in total."""
    for _ in range(3):
        keys = list(rng.permutation(FIT))
        for a, b in zip(keys[::2], keys[1::2], strict=True):
            sources = [np.load(item(root, k), mmap_mode="r") for k in [a, b]]
            for _ in range(STEPS // 24):
                batch = []
                for j in range(BATCH):
                    shard = sources[j % 2]
                    n = rng.integers(len(shard))
                    y, x = rng.integers(0, 97 - CROP, size=2)
                    # A view can be mirrored without changing its per-pixel
                    # world ray. Reverse the signed sub-lattice x-offset too.
                    patch = shard[n, :, y : y + CROP, x : x + CROP]
                    if rng.integers(2):
                        patch = patch[:, :, ::-1].copy()
                        patch[38] *= -1
                    batch.append(patch)
                yield np.stack(batch)
                del patch, batch, shard
            del sources


def tensor(batch, dev):
    return (
        torch.from_numpy(np.ascontiguousarray(batch.transpose(0, 2, 3, 1), dtype=np.float32))
        .to(dev, non_blocking=False)
        .permute(0, 3, 1, 2)
    )


def quality(cm):
    v = np.diag(cm)
    union = cm.sum(1) + cm.sum(0) - v
    scores = v / np.maximum(1, union)
    return dict(confusion=cm.tolist(), iou=scores.tolist(), miou=float(scores[:6].mean()))


def display(a):
    count, rel, total, n5, false = a
    return dict(
        n=int(count),
        absrel=float(rel / max(count, 1)),
        mae_z=float(total / max(count, 1)),
        within_5_ratio=float(n5 / max(count, 1)),
        missed_foreground=int(false),
    )


@torch.inference_mode()
def validate(root, dev, net, *, sample=False):
    if net is not None:
        net.eval()
    cross = np.zeros((2, 2, 7, 7), np.int64)
    err = np.zeros((2, 2, 5), np.float64)
    for k in CALIBRATION:
        block = np.load(item(root, k), mmap_mode="r")
        for start in range(0, 16 if sample else len(block), 8):
            xb = block[start : start + 8].astype(np.float32)
            x, z, y = xb[:, :WIDTH], xb[:, WIDTH], xb[:, WIDTH + 1].astype(np.int16)
            if net is None:
                guess = x[:, 1:8].argmax(1)
                depth = x[:, 0] * 100
            else:
                logits, d, _ = net(tensor(x, dev))
                guess = logits.argmax(1).cpu().numpy()
                depth = d[:, 0].cpu().numpy()
            if not np.isfinite(depth).all():
                raise ValueError("nonfinite output")
            for i in range(len(z)):
                frame = start + i
                view = frame % 2
                altered = int((frame // 10) % 3 != 0)
                ids = y[i] * 7 + guess[i]
                cross[view, altered] += np.bincount(ids.ravel(), minlength=49).reshape(7, 7)
                ok = (z[i] > 0) & (x[i, 37] < 0.5)
                gap = np.abs(depth[i][ok] - z[i][ok])
                err[view, altered] += [
                    ok.sum(),
                    (gap / z[i][ok]).sum(dtype=float),
                    gap.sum(dtype=float),
                    (gap <= 5.0).sum(),
                    (guess[i][ok] == 6).sum(),
                ]
        del block
    result = {}
    for key, c, e in (
        ("all", cross.sum((0, 1)), err.sum((0, 1))),
        ("clean", cross[:, 0].sum(0), err[:, 0].sum(0)),
        ("perturbed", cross[:, 1].sum(0), err[:, 1].sum(0)),
        ("front", cross[0].sum(0), err[0].sum(0)),
        ("down", cross[1].sum(0), err[1].sum(0)),
    ):
        result[key] = dict(**quality(c), **display(e))
    return result


def write(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(dumps(value) + "\n")


@torch.inference_mode()
def export(root, name, net):
    dest = BASE / name
    net.eval()
    path = dest / "head.onnx"
    torch.onnx.export(
        net,
        (torch.zeros(2, WIDTH, 96, 96),),
        str(path),
        input_names=["features"],
        output_names=["logits", "optical_z", "scale"],
        opset_version=17,
        dynamo=False,
    )
    session = Residual(path)
    n = change = 0
    peak = np.zeros(3)
    for k in CALIBRATION:
        shard = np.load(item(root, k), mmap_mode="r")
        # Sixteen synchronized pairs per development region.
        for i in range(0, len(shard), 20):
            x = np.ascontiguousarray(shard[i : i + 2, :WIDTH], dtype=np.float32)
            a = net(torch.from_numpy(x))
            b = session.infer(x)
            n += 2 * 96 * 96
            change += int((b[0].argmax(1) != a[0].numpy().argmax(1)).sum())
            peak = np.maximum(
                peak, [np.max(abs(u.numpy() - v)) for u, v in zip(a, b, strict=True)]
            )
        del shard
    if peak.max() > 0.02 or change / n > 0.0001:
        raise ValueError("export parity error")
    return dict(
        sha256=digest(path),
        bytes=path.stat().st_size,
        decision_pixels=n,
        flips=change,
        max_abs_logit_z_scale=peak.tolist(),
    )


def source(root):
    src = read(FILE)
    if len(FIT) != 16 or len(CALIBRATION) != 3 or set(FIT) & set(CALIBRATION):
        raise ValueError("unexpected geography")
    freq = np.zeros(7)
    for k in (*FIT, *CALIBRATION):
        row = src["tiles"][k]
        if row["fit"] != (k in FIT) or digest(item(root, k)) != row["features"]:
            raise ValueError("changed training source")
        if k in FIT:
            freq += np.array(row["pixels"]).sum(0)
    w = (np.median(freq) / freq) ** 0.47
    w[-1] *= 0.6
    return np.clip(w, 0.3, 3.0)


def save(net, path):
    save_file({k: p.detach().cpu().contiguous() for k, p in net.state_dict().items()}, str(path))


def fit(a):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    root = a.storage
    mode = a.mode
    dest = BASE / mode
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "head.safetensors"
    w = source(root)
    dev = setup(a.device, memory_gib=a.memory_gib, threads=1)
    weights = torch.tensor(w, device=dev, dtype=torch.float32)
    net = Head(mode).to(dev, memory_format=torch.channels_last)
    nparams = sum(p.numel() for p in net.parameters())
    optim = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        optim,
        max_lr=0.0024,
        total_steps=STEPS * EPOCHS,
        pct_start=0.10,
        div_factor=8,
        final_div_factor=16,
    )
    control = validate(root, dev, None)
    print("input", control["all"]["miou"], control["all"]["absrel"], flush=True)
    best = -np.inf
    history = []
    for epoch in range(1, EPOCHS + 1):
        net.train()
        begin = perf_counter()
        costs = []
        memory = 0
        for step, batch in enumerate(blocks(root, rng), 1):
            inp = tensor(batch, dev)
            x = inp[:, :WIDTH]
            z, y = inp[:, WIDTH], inp[:, WIDTH + 1]
            optim.zero_grad(set_to_none=True)
            loss = objective(net(x), x, z, y, weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optim.step()
            sched.step()
            costs.append(loss.detach())
            if step % 16 == 0:
                memory = max(memory, used_mib(dev))
                if step % 64 == 0:
                    print(mode, epoch, step, round(float(loss.detach()), 4), memory, flush=True)
        if step != STEPS:
            raise ValueError("incomplete epoch")
        scores = validate(root, dev, net)
        loss = float(torch.stack(costs).mean())
        stats = scores["all"]
        value = stats["miou"] - 2 * stats["absrel"]
        entry = dict(
            epoch=epoch,
            loss=loss,
            score=value,
            seconds=round(perf_counter() - begin, 3),
            scores=scores,
            driver_mib=max(memory, used_mib(dev)),
        )
        print(
            "epoch",
            mode,
            epoch,
            round(loss, 4),
            round(stats["miou"], 5),
            round(stats["absrel"], 5),
            entry["seconds"],
            entry["driver_mib"],
            flush=True,
        )
        if not np.isfinite(loss + value):
            raise ValueError("training diverged")
        history.append(entry)
        if value > best:
            best = value
            save(net, path)
    selected = max(history, key=lambda r: r["score"])
    del net, optim, sched, costs
    gc.collect()
    if dev == "mps":
        torch.mps.empty_cache()
    model = Head(mode).eval()
    model.load_state_dict(load_file(str(path)))
    pack = export(root, mode, model)
    record = dict(
        design=mode,
        source=digest(FILE),
        seed=SEED,
        fit=list(FIT),
        development=list(CALIBRATION),
        parameters=nparams,
        weights=w.tolist(),
        epochs=EPOCHS,
        batch=BATCH,
        crop=CROP,
        steps=STEPS,
        device=dev,
        torch=str(torch.__version__),
        cap_gib=a.memory_gib,
        chosen=selected["epoch"],
        choice="Maximize development six-way mIoU minus twice non-anchor AbsRel.",
        features_fp16=True,
        learned_sha256=digest(path),
        export=pack,
    )
    write(dest / "model.json", record)
    write(OUT / ("train-" + mode + ".json"), dict(model=record, control=control, history=history))
    print("selected", mode, record["chosen"], nparams, pack, flush=True)


def check(mode):
    meta = read(BASE / mode / "model.json")
    study = read(OUT / ("train-" + mode + ".json"))
    if (
        meta != study["model"]
        or meta["source"] != digest(FILE)
        or meta["fit"] != list(FIT)
        or meta["development"] != list(CALIBRATION)
        or len(study["history"]) != EPOCHS
        or meta["chosen"] != max(study["history"], key=lambda v: v["score"])["epoch"]
        or meta["learned_sha256"] != digest(BASE / mode / "head.safetensors")
        or meta["export"]["sha256"] != digest(BASE / mode / "head.onnx")
    ):
        raise ValueError("model audit failed")
    print(mode, meta["chosen"], meta["export"]["bytes"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage", type=Path, required=True)
    p.add_argument("--mode", choices=DESIGNS, required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--memory-gib", type=float, default=2.1)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.check:
        check(a.mode)
    else:
        fit(a)
