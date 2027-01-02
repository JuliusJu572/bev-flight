"""Learn water words from local camera labels and evaluate on other places.

Both arms see the same number of optimizer steps. Their validation views,
sampling of districts and exported model architecture are identical. In
the balanced arm, half the draws use extra component-anchored clips.
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from air_pairs import KIT, OUT, digest, read
from focus_shards import DEST as FOCUS
from focus_shards import file as extra
from fused_maps import CALIBRATION, FIT
from name_model import WaterNames, criterion
from pair_dataset import TILES
from pair_features import FILE, WIDTH, item
from safetensors.torch import load_file
from square_teacher import DEST, NUM, part
from surface_targets import LABELS
from train_pair import save, tensor, write

from bevflight.vision.runtime import setup, used_mib

SEED = 207931
CROP = 64
EPOCHS = 10
STEPS = 192
BATCH = 8
MODES = ("natural", "balanced")
RECORD = OUT / "water"
INPUTS = ("features", "rgb", "names")
W = np.array([1.0, 3.0, 2.2, 6.0], dtype=np.float32)


def paths(root, k, focused):
    if focused:
        return [extra(root, k, kind) for kind in INPUTS]
    return [item(root, k), part(root, k, "rgb"), part(root, k, "names")]


def shard(root, k, focused):
    return [np.load(p, mmap_mode="r") for p in paths(root, k, focused)]


def folder(mode):
    return KIT / "paired" / ("names-" + mode)


def sample(s, n, i, j, flip):
    x, rgb, y = s
    a, b = slice(i, i + CROP), slice(j, j + CROP)
    f = x[n, :WIDTH, a, b]
    p = rgb[n, i * 5 : (i + CROP) * 5, j * 5 : (j + CROP) * 5].transpose(2, 0, 1)
    m = y[n, a, b]
    if flip:
        f = f[:, :, ::-1].copy()
        f[38] *= -1
        p = p[:, :, ::-1]
        m = m[:, ::-1]
    return f, p, m


def batches(root, mode, rng, smoke):
    # A single active shard per district. No worker queues or full corpus in RAM.
    if smoke:
        s = shard(root, FIT[0], True)
        yield block([sample(s, n, 8, 8, n % 2) for n in range(2)])
        return
    for turn in (0, 1, 2, 3):
        tiles = rng.permutation(FIT)
        for a, b in zip(tiles[::2], tiles[1::2], strict=True):
            source = [
                shard(root, k, mode == "balanced" and (turn + FIT.index(k)) % 2 == 0)
                for k in (a, b)
            ]
            for _ in range(STEPS // 32):
                crops = []
                for j in range(BATCH):
                    s = source[j % 2]
                    n = rng.integers(NUM)
                    row, col = rng.integers(0, 97 - CROP, size=2)
                    crops.append(sample(s, n, row, col, rng.integers(2)))
                yield block(crops)
                del crops, s
            del source


def block(crops):
    return tuple(np.stack(p) for p in zip(*crops, strict=True))


def camera(batch, dev):
    x, rgb, y = batch
    return (tensor(x, dev), tensor(rgb, dev) / 127.5 - 1), torch.tensor(
        y.astype(np.int64), device=dev
    )


def validation(root, k, focused, step, limit=NUM):
    data, rgb, names = shard(root, k, focused)
    for i in range(0, limit, step):
        t = slice(i, i + step)
        yield i, (data[t, :WIDTH], rgb[t].transpose(0, 3, 1, 2), names[t])


def stats(cm):
    true = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - true
    iou = true / union.clip(1)
    wet = cm[1:, 1:].sum() / max(cm.sum() - cm[0, 0], 1)
    return dict(
        confusion=cm.tolist(),
        iou=iou.tolist(),
        miou_types=float(np.mean(iou[1:])),
        water_iou=float(wet),
    )


@torch.inference_mode()
def evaluate(net, root, dev, smoke=False):
    net.eval()
    counts = np.zeros((2, 2, 2, 4, 4), np.int64)
    for f in (0, 1):
        for k in (FIT[0],) if smoke else CALIBRATION:
            for n, block in validation(root, k, f, 4, 4 if smoke else NUM):
                args, y = camera(block, dev)
                logits = net(*args)[0]
                if not torch.isfinite(logits).all().item():
                    raise ValueError("nonfinite logits")
                ids = (4 * y + logits.argmax(1)).cpu().numpy()
                for j, plane in enumerate(ids):
                    mode = int(((n + j) // 10) % 3 != 0)
                    counts[f, (n + j) % 2, mode] += np.bincount(
                        plane.ravel(), minlength=16
                    ).reshape(4, 4)
    return {
        "mixed": stats(counts.sum((0, 1, 2))),
        "natural": stats(counts[0].sum((0, 1))),
        "focused": stats(counts[1].sum((0, 1))),
        "front": stats(counts[:, 0].sum((0, 1))),
        "down": stats(counts[:, 1].sum((0, 1))),
        "perturbed": stats(counts[:, :, 1].sum((0, 1))),
        "clean": stats(counts[:, :, 0].sum((0, 1))),
    }


@torch.inference_mode()
def export(net, root, path):
    import onnxruntime as ort

    net.eval()
    example = next(validation(root, CALIBRATION[0], False, 2))[1]
    args, _ = camera(example, "cpu")
    torch.onnx.export(
        net,
        tuple(a.contiguous() for a in args),
        str(path),
        input_names=list(INPUTS[:2]),
        output_names=["logits", "wet_logit"],
        dynamo=False,
        opset_version=17,
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    port = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    err = 0.0
    n = changed = 0
    for k in CALIBRATION:
        for focused in (False, True):
            for i, batch in validation(root, k, focused, 2):
                if i % 50 != 0:
                    continue
                args, _ = camera(batch, "cpu")
                ref = [v.numpy() for v in net(*args)]
                data = dict(zip(INPUTS[:2], (a.numpy() for a in args), strict=True))
                out = port.run(None, data)
                for x, y in zip(ref, out, strict=True):
                    err = max(err, float(np.abs(x - y).max()))
                n += np.prod(ref[0][:, 0].shape)
                changed += np.count_nonzero(ref[0].argmax(1) != out[0].argmax(1))
    if not np.isfinite(err) or err >= 0.005 or changed * 10000 > n:
        raise ValueError((err, changed, n))
    return dict(
        sha256=digest(path),
        bytes=path.stat().st_size,
        pixels=int(n),
        flips=int(changed),
        max_abs=err,
    )


def sources():
    return {f.name: digest(f) for f in (FOCUS, LABELS, DEST / "rgb.json", FILE)}


def validate_data(root):
    first = read(FILE)["tiles"]
    photos = read(DEST / "rgb.json")["tiles"]
    labels = read(LABELS)["tiles"]
    other = read(FOCUS)["tiles"]
    if set(TILES) != set(FIT) | set(CALIBRATION) or set(FIT) & set(CALIBRATION):
        raise ValueError("unexpected split")
    for k in TILES:
        a = (first[k]["features"], photos[k]["cache"], labels[k]["sha256"])
        b = tuple(other[k]["hashes"][kind] for kind in INPUTS)
        for i, hashes in enumerate((a, b)):
            for p, expected in zip(paths(root, k, i), hashes, strict=True):
                if digest(p) != expected:
                    raise ValueError("changed camera data " + str(p))
    return {
        "fit": {
            s: np.sum([q[k]["pixels"] for k in FIT], axis=0).tolist()
            for s, q in (("regular", labels), ("additional", other))
        },
        "validation": {
            s: np.sum([q[k]["pixels"] for k in CALIBRATION], axis=0).tolist()
            for s, q in (("regular", labels), ("additional", other))
        },
    }


def history(mode):
    return RECORD / ("names-" + mode + ".json")


def check(mode):
    f = folder(mode)
    info = read(f / "model.json")
    result = read(history(mode))
    log = result["history"]
    if (
        info != result["model"]
        or info["mode"] != mode
        or info["source"] != sources()
        or info["learned"] != digest(f / "names.safetensors")
        or info["export"]["sha256"] != digest(f / "names.onnx")
        or info["chosen"] != max(log, key=lambda e: e["score"])["epoch"]
        or info["fit"] != list(FIT)
        or info["validation"] != list(CALIBRATION)
    ):
        raise ValueError("changed name model")
    print("checked", mode, info["chosen"], info["export"]["sha256"][:15])


def fit(a):
    mode = a.mode
    root = a.storage
    counts = None if a.smoke else validate_data(root)
    dev = setup(a.device, threads=1, memory_gib=a.memory_gib)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = WaterNames().to(dev, memory_format=torch.channels_last)
    weight = torch.tensor(W, device=dev)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.016)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.0025, epochs=EPOCHS, steps_per_epoch=STEPS, pct_start=0.14
    )
    n = sum(p.numel() for p in net.parameters())
    store = folder(mode)
    if not a.smoke:
        store.mkdir(exist_ok=True, parents=True)
    model = store / "names.safetensors"
    best, chosen = -1, None
    log = []
    for epoch in range(1, EPOCHS + 1):
        clock = perf_counter()
        losses = []
        peak = 0
        net.train()
        for j, batch in enumerate(batches(root, mode, rng, a.smoke), 1):
            args, y = camera(batch, dev)
            opt.zero_grad(set_to_none=True)
            loss = criterion(net(*args), y, weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            schedule.step()
            losses.append(loss.detach())
            if j % 12 == 0:
                peak = max(peak, used_mib(dev))
        quality = evaluate(net, root, dev, smoke=a.smoke)
        if not a.smoke and j != STEPS:
            raise ValueError("missing training steps")
        summary = quality["mixed"]
        value = 0.70 * summary["miou_types"] + 0.30 * summary["water_iou"]
        avg = float(torch.stack(losses).mean())
        if not np.isfinite(value + avg):
            raise ValueError("unstable fit")
        peak = max(peak, used_mib(dev))
        seconds = round(perf_counter() - clock, 3)
        log.append(
            dict(
                epoch=epoch, loss=avg, score=value, seconds=seconds, driver_mib=peak, stats=quality
            )
        )
        print(
            "epoch",
            mode,
            epoch,
            n,
            round(avg, 4),
            round(value, 4),
            np.round(summary["iou"], 3),
            seconds,
            peak,
            flush=True,
        )
        if a.smoke:
            return
        if value > best:
            best, chosen = value, epoch
            save(net, model)
    del net, opt, schedule, args, losses
    gc.collect()
    if dev == "mps":
        torch.mps.empty_cache()
    evaluation = WaterNames().eval()
    evaluation.load_state_dict(load_file(str(model)))
    info = dict(
        mode=mode,
        source=sources(),
        seed=SEED,
        labels=read(LABELS)["order"],
        selection="0.7 mean river, lake, pool IoU + 0.3 collapsed water IoU over all development views",
        chosen=chosen,
        fit=list(FIT),
        validation=list(CALIBRATION),
        epochs=EPOCHS,
        steps=STEPS,
        batch=BATCH,
        crop=CROP,
        class_weights=W.tolist(),
        includes_extra_training=mode == "balanced",
        device=dev,
        torch=str(torch.__version__),
        limit_gib=a.memory_gib,
        trainable_parameters=n,
        learned=digest(model),
        export=export(evaluation, root, store / "names.onnx"),
    )
    write(store / "model.json", info)
    write(history(mode), dict(model=info, corpus=counts, history=log))
    print("selected", mode, chosen, best, info["export"], flush=True)
    check(mode)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage", type=Path, required=True)
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    p.add_argument("--memory-gib", type=float, default=2.1)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--check", action="store_true")
    options = p.parse_args()
    if options.check:
        check(options.mode)
    else:
        fit(options)
