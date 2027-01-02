"""Train a multi-view semantic reader. Keep chronology and fit tiles disjoint from development.

One-frame and five-frame inputs have paired poses, RNG, steps and model sizes.
The loss uses all visible cells and the auxiliary name loss only on water.
Nothing in this program reads navigation outcomes.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from air_pairs import KIT, digest, read
from column_dataset import (
    CHANNELS,
    INPUT,
    MODES,
    OUTPUT,
    SHARDS,
    SIDE,
    folder,
    identity,
)
from column_dataset import check as verify_input
from column_model import Reader
from fused_maps import CALIBRATION, FIT
from safetensors.torch import save_file
from torch.nn import functional as F
from train_fusion import average, scores
from train_inspection import overlap
from transfer_paired import write

from bevflight.vision.runtime import setup, used_mib

SEED = 905231
BATCH = 8
STEPS = 224
EPOCHS = 14
TEMP = (0.80, 0.90, 1.0, 1.10, 1.20, 1.30, 1.40, 1.60)
TWO = (6, 3)


def destination(mode):
    return KIT / "paired" / ("columns-" + mode)


def read_shard(root, key, kind, mode, card):
    path = folder(root, key, kind)
    for f in (mode, "offsets", "targets", "pixel"):
        if card["sha256"][f] != digest(path / (f + ".npy")):
            raise ValueError("inconsistent training shard " + key)

    def load(f):
        return np.load(path / (f + ".npy"), mmap_mode="r", allow_pickle=False)

    x, y, p, offsets = map(load, (mode, "targets", "pixel", "offsets"))
    ranges = []
    if len(offsets) != 161 or len(x) != len(y) or len(y) != len(p):
        raise ValueError("unpaired frames")
    for j, (a, b) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        if not (0 <= a < b <= len(p) and p[a:b].max() < SIDE * SIDE):
            raise ValueError("incorrect position index")
        ranges.append(
            (x[a:b], p[a:b], y[a:b], j % 5, int((j // 5) % 3 != 0), int(kind == "focus"))
        )
    return ranges


def corpus(root, mode, smoke):
    train = []
    valid = []
    labels = np.zeros(6, np.int64)
    names = np.zeros(4, np.int64)
    if smoke:
        k = FIT[0]
        row = verify_input(root, k, "natural", identity())
        batch = read_shard(root, k, "natural", mode, row)
        return batch, batch[:8], np.maximum(1, row["labels"]), np.maximum(1, row["types"])
    index = read(INPUT)
    if index["sources"] != identity() or set(index["raw"]) != set((*FIT, *CALIBRATION)):
        raise ValueError("different training split")
    for key, items in index["raw"].items():
        use = train if key in FIT else valid
        for kind in SHARDS:
            row = items[kind]
            if row["fit"] != (key in FIT):
                raise ValueError("unexpected split " + key)
            if key in FIT:
                labels += row["labels"]
                names += row["types"]
            use.extend(read_shard(root, key, kind, mode, row))
    if min(labels) <= 0 or min(names) <= 0 or len(train) != 5120 or len(valid) != 960:
        raise ValueError("incomplete labels")
    return train, valid, labels, names


def pack(data, rows, dev):
    size = len(rows)
    xs = np.zeros((size, SIDE * SIDE, CHANNELS), np.float16)
    ys = np.full((size, SIDE * SIDE, 2), 255, np.uint8)
    for i, k in enumerate(rows):
        x, p, y, *_ = data[k]
        xs[i, p] = x
        ys[i, p, 0] = y[:, 0]
        ys[i, p, 1] = np.where(y[:, 1] > 0, y[:, 1] - 1, 255)
    x = torch.from_numpy(xs.reshape(size, SIDE, SIDE, -1)).permute(0, 3, 1, 2)
    y = torch.from_numpy(ys.reshape(size, SIDE, SIDE, 2)).permute(0, 3, 1, 2)
    return x.to(dev, dtype=torch.float32), y.to(dev, dtype=torch.long)


def metrics(a, b, c):
    labels = scores(a)
    sub = scores(b) if b.sum() else {"miou": None, "support": [0, 0, 0], "confusion": b.tolist()}
    typed = scores(c)
    wet = typed["iou"][3:6]
    return dict(main=labels, given_water=sub, typed=typed, types=float(np.mean(wet)))


@torch.inference_mode()
def evaluate(net, data, dev):
    net.eval()
    # Inputs are complete 80-square patches, including masked unknown cells.
    curves = [np.zeros((5, 2, 2, n, n), np.int64) for n in (*TWO, 8)]
    for first in range(0, len(data), BATCH):
        rows = range(first, min(first + BATCH, len(data)))
        x, y = pack(data, rows, dev)
        a, b = net(x)
        if not torch.isfinite(a).all().item() or not torch.isfinite(b).all().item():
            raise ValueError("nonfinite posterior")
        # Other/building/tree/river/lake/pool/road/field
        p = a.softmax(1)
        prob = torch.cat((p[:, :3], p[:, 3:4] * b.softmax(1), p[:, 4:]), dim=1)
        estimates = [v.argmax(1).cpu().numpy() for v in (a, b, prob)]
        y = y.cpu().numpy()
        for i, r in enumerate(rows):
            time, noise, focused = data[r][3:]
            k, s = y[i]
            typed = np.where(
                k < 3,
                k,
                np.where(k == 3, np.where(s != 255, 3 + s, 255), np.where(k == 255, 255, k + 2)),
            )
            for j, truth in enumerate((k, s, typed)):
                use = truth != 255
                n = curves[j].shape[-1]
                curves[j][time, noise, focused] += np.bincount(
                    n * truth[use] + estimates[j][i, use], minlength=n * n
                ).reshape(n, n)

    def roll(a=slice(None), b=slice(None), c=slice(None)):
        return metrics(*(v[a, b, c].reshape(-1, *v.shape[-2:]).sum(0) for v in curves))

    return dict(
        all=roll(),
        natural=roll(c=0),
        focused=roll(c=1),
        clean=roll(b=0),
        perturbed=roll(b=1),
        frames=[roll(i) for i in range(5)],
    )


@torch.inference_mode()
def calibrate(net, data, dev):
    net.eval()
    total = np.zeros((2, len(TEMP)))
    mass = np.zeros(2)
    for first in range(0, len(data), 2 * BATCH):
        x, y = pack(data, range(first, min(first + BATCH, len(data))), dev)
        z = net(x)
        for k in (0, 1):
            logit = z[k].permute(0, 2, 3, 1).cpu().numpy()
            truth = y[:, k].cpu().numpy()
            mask = truth != 255
            a = logit[mask]
            if len(a) == 0:
                continue
            a -= a.max(-1, keepdims=True)
            pos = a[np.arange(len(a)), truth[mask]]
            mass[k] += len(a)
            for i, temp in enumerate(TEMP):
                total[k, i] += np.sum(np.log(np.exp(a / temp).sum(1)) - pos / temp, dtype=float)
    loss = total / mass[:, None].clip(1)
    choice = [TEMP[i] for i in loss.argmin(1)]
    for k, n in enumerate(mass):
        if not n:
            choice[k] = 1
    net.temperature.copy_(torch.tensor(choice, dtype=torch.float32, device=dev))
    return dict(choice=choice, grid=list(TEMP), nll=loss.tolist(), n=mass.tolist())


@torch.inference_mode()
def export(net, valid, dest):
    import onnxruntime as ort

    net = net.to("cpu").eval()
    x = pack(valid, [0], "cpu")[0].contiguous()
    torch.onnx.export(
        net,
        (x,),
        str(dest),
        input_names=["features"],
        output_names=["semantic", "names"],
        opset_version=17,
        dynamo=False,
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    engine = ort.InferenceSession(str(dest), opts, providers=["CPUExecutionProvider"])
    flips = np.zeros(2, int)
    peak = np.zeros(2, float)
    count = 0
    for i in range(0, len(valid), 11):
        x = pack(valid, [i], "cpu")[0].contiguous()
        y = engine.run(None, {"features": x.numpy()})
        mask = x.numpy()[0, 0] > 0
        count += int(mask.sum())
        for j, r in enumerate(net(x)):
            ref = r.numpy()
            peak[j] = max(peak[j], np.max(np.abs(ref - y[j])))
            flips[j] += np.count_nonzero(mask & (ref[0].argmax(0) != y[j][0].argmax(0)))
    if max(peak) > 0.005 or flips.sum() > count * 1e-4:
        raise ValueError("export precision loss")
    return dict(
        sha256=digest(dest),
        bytes=dest.stat().st_size,
        cells=count,
        flips=flips.tolist(),
        max_abs_logit=peak.tolist(),
    )


def check(mode):
    root = destination(mode)
    meta = read(root / "model.json")
    report = read(OUTPUT / (mode + ".json"))
    if (
        report["model"] != meta
        or meta["mode"] != mode
        or meta["source"] != digest(INPUT)
        or meta["chosen"] != max(report["history"], key=lambda r: r["score"])["epoch"]
        or digest(root / "columns.onnx") != meta["export"]["sha256"]
        or digest(root / "weights.safetensors") != meta["weights_sha256"]
    ):
        raise ValueError("model changed")
    print("verified", mode, meta["chosen"], report["quality"]["all"]["main"]["miou"], flush=True)


def train(a):
    dev = setup(a.device, memory_gib=a.memory_gib, threads=1)
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    fit, valid, labels, types = corpus(a.storage, a.mode, a.smoke)
    model = Reader().to(dev, memory_format=torch.channels_last)
    ema = copy.deepcopy(model).requires_grad_(False)
    best = -1
    chosen = -1
    history = []
    steps = 5 if a.smoke else STEPS
    epochs = 1 if a.smoke else EPOCHS
    opt = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=0.004)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.0025, total_steps=steps * epochs, pct_start=0.14
    )

    def weights(freq):
        return torch.tensor(
            np.clip((freq.mean() / freq) ** 0.45, 0.55, 3.4), device=dev, dtype=torch.float32
        )

    w = weights(labels)
    q = weights(types[1:])
    for epoch in range(1, epochs + 1):
        start = perf_counter()
        model.train()
        running = torch.zeros((), device=dev)
        order = rng.integers(0, len(fit), (steps, BATCH))
        for i, indices in enumerate(order):
            x, y = pack(fit, indices, dev)
            angle = int(rng.integers(4))
            if angle:
                x, y = (torch.rot90(v, angle, (-2, -1)) for v in (x, y))
            if rng.random() < 0.5:
                x, y = x.flip(-1), y.flip(-1)
            if rng.random() < 0.12:
                x[:, 1:13] = x[:, :1].expand(-1, 12, -1, -1) / 6.0
                x[:, 13:19] = 0
            logits, names = model(x.contiguous(memory_format=torch.channels_last))
            broad = F.cross_entropy(logits, y[:, 0], weight=w, ignore_index=255)
            loss_names = F.cross_entropy(
                names, y[:, 1], weight=q, ignore_index=255, reduction="sum"
            )
            support = (y[:, 1] != 255).float().sum().clamp(min=128)
            loss = broad + 0.33 * overlap(logits, y[:, 0]) + 0.14 * loss_names / support
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3)
            opt.step()
            schedule.step()
            average(ema, model, max(0.025, 1 / ((epoch - 1) * steps + i + 1)))
            running += loss.detach()
            if (i + 1) % 56 == 0:
                print(
                    a.mode, epoch, i + 1, round(float(loss.detach()), 5), used_mib(dev), flush=True
                )
        measured = evaluate(ema, valid, dev)
        last = measured["frames"][-1]
        key = (
            0.6 * measured["all"]["main"]["miou"]
            + 0.3 * last["main"]["miou"]
            + 0.1 * measured["all"]["types"]
        )
        row = dict(
            epoch=epoch,
            mean_loss=float(running) / steps,
            score=key,
            stats=measured,
            seconds=perf_counter() - start,
            driver_mib=used_mib(dev),
        )
        history.append(row)
        print(
            "epoch",
            a.mode,
            epoch,
            round(key, 6),
            round(measured["all"]["main"]["miou"], 6),
            round(last["main"]["miou"], 6),
            round(row["seconds"], 2),
            row["driver_mib"],
            flush=True,
        )
        if key > best:
            best = key
            chosen = epoch
            snapshot = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}
    ema.load_state_dict(snapshot)
    scale = calibrate(ema, valid, dev)
    quality = evaluate(ema, valid, dev)
    if a.smoke:
        return
    dest = destination(a.mode)
    dest.mkdir(parents=True, exist_ok=True)
    checkpoint = dest / "weights.safetensors"
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in ema.state_dict().items()}, str(checkpoint)
    )
    info = dict(
        mode=a.mode,
        source=digest(INPUT),
        seed=SEED,
        batch=BATCH,
        steps=steps,
        epochs=epochs,
        params=sum(v.numel() for v in model.parameters()),
        chosen=chosen,
        criterion="0.6 pooled mIoU + 0.3 last-frame mIoU + 0.1 mean end-to-end water subtype IoU",
        temperature=scale,
        device=dev,
        memory_gib=a.memory_gib,
        torch=str(torch.__version__),
        class_weights=w.cpu().tolist(),
        subtype_weights=q.cpu().tolist(),
        weights_sha256=digest(checkpoint),
        export=export(ema, valid, dest / "columns.onnx"),
    )
    write(dest / "model.json", info, False)
    write(OUTPUT / (a.mode + ".json"), dict(model=info, history=history, quality=quality), False)
    check(a.mode)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage", type=Path, required=True)
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    p.add_argument("--memory-gib", type=float, default=2.1)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.check:
        check(args.mode)
    else:
        train(args)
