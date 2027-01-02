"""Matched updates on identical 5 m observations from 16 training tiles.

All versions have the same temporal geometry and optional optical branch.
Only that branch changes its input between geometry, current and temporal.
The fixed three calibration tiles select epochs. No flight is scored here.
"""

from __future__ import annotations

import argparse
import copy
import gc
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from air_pairs import KIT, ROOT, digest, read
from column_dataset import INPUT, SHARDS, SIDE
from fused_maps import CALIBRATION, FIT
from project_surfaces import MANIFEST, REG, archive, source
from registered_model import MODES, SurfaceReadout, objective
from safetensors.torch import load_file, save_file
from train_columns import TEMP, destination, metrics, read_shard
from train_fusion import average

from bevflight.report import dumps
from bevflight.vision.runtime import setup, used_mib
from bevflight.vision.semantic_bank import CHANNELS, EXTRA, FIELDS

BATCH = 6
SEED = 826312
EPOCHS = 9
STEPS = 208


def folder(mode):
    return KIT / "registration" / mode


def base():
    return destination("five") / "weights.safetensors"


def dependencies():
    record = read(MANIFEST)
    if (
        record["source"] != source()
        or record["pairs"] != 6080
        or record["train"] != list(FIT)
        or record["development"] != list(CALIBRATION)
    ):
        raise ValueError("changed image registration split")
    if digest(base()) != read(base().with_name("model.json"))["weights_sha256"]:
        raise ValueError("pretrained backbone changed")
    files = [
        base(),
        MANIFEST,
        Path(__file__),
        ROOT / "tools/registered_model.py",
        ROOT / "tools/train_columns.py",
    ]
    return {str(f.relative_to(ROOT)): digest(f) for f in files}


def corpus(storage, smoke):
    # Only mapped, read-only arrays. No full training tensor in memory.
    original = read(INPUT)["raw"]
    book = read(MANIFEST)
    train = []
    valid = []
    rest = []
    bins = [[], [], []]
    counts = np.zeros(6, np.int64)
    names = np.zeros(4, np.int64)
    for key in FIT[:1] + CALIBRATION[:1] if smoke else FIT + CALIBRATION:
        for group in SHARDS:
            card = original[key][group]
            shard = read_shard(storage, key, group, "five", card)
            rec = book["records"][key + "/" + group]
            p = archive(storage, key, group) / "features.npy"
            if digest(p) != rec["sha256"] or rec["fit"] != (key in FIT):
                raise ValueError("inconsistent registered observations")
            extra = np.load(p, mmap_mode="r")
            if extra.shape != (sum(card["labels"]), EXTRA) or len(shard) != 160:
                raise ValueError("unexpected number of visible cells")
            if key in FIT:
                counts += card["labels"]
                names += card["types"]
            start = 0
            for row in shard:
                stop = start + len(row[0])
                data = (*row, extra[start:stop])
                start = stop
                if key in FIT:
                    k = len(train)
                    label = np.bincount(row[2][:, 1], minlength=4)
                    for j in range(3):
                        if label[j + 1] >= 5:
                            bins[j].append(k)
                    if group == "natural":
                        rest.append(k)
                    train.append(data)
                else:
                    valid.append(data)
    if not smoke and (
        min(counts) <= 0
        or min(names) <= 0
        or min(map(len, bins)) == 0
        or len(train) != 5120
        or len(valid) != 960
    ):
        raise ValueError("check registration data")
    return train, valid[:24] if smoke else valid, counts, names, (rest, *bins)


def pack(data, rows, dev):
    n = len(rows)
    x = np.zeros((n, SIDE * SIDE, FIELDS), np.float16)
    y = np.full((n, SIDE * SIDE, 2), 255, np.uint8)
    for i, r in enumerate(rows):
        cols, pix, label, _, _, _, ex = data[r]
        x[i, pix, :CHANNELS] = cols
        x[i, pix, CHANNELS:] = ex
        y[i, pix, 0] = label[:, 0]
        y[i, pix, 1] = np.where(label[:, 1] > 0, label[:, 1] - 1, 255)
    x = torch.from_numpy(x.reshape(n, SIDE, SIDE, -1)).permute(0, 3, 1, 2)
    y = torch.from_numpy(y.reshape(n, SIDE, SIDE, 2)).permute(0, 3, 1, 2)
    return x.to(dev, dtype=torch.float32), y.to(dev, dtype=torch.long)


def schedule(rng, train, subsets, steps):
    # Two uniform, two ordinary and two class-conditioned samples. Reuse
    # identical permutations and augmentations for all three versions.
    order = rng.integers(0, len(train), size=(steps, BATCH))
    order[:, 2:4] = rng.choice(subsets[0], (steps, 2))
    for j in range(3):
        for k in range(2):
            view = order[(j + k) % 3 :: 3, 4 + k]
            if subsets[j + 1]:
                view[:] = rng.choice(subsets[j + 1], len(view))
    return order


def valid_score(stats):
    return (
        0.48 * stats["all"]["main"]["miou"]
        + 0.22 * stats["frames"][-1]["main"]["miou"]
        + 0.16 * stats["all"]["types"]
        + 0.07 * stats["all"]["main"]["iou"][3]
        + 0.07 * stats["all"]["main"]["iou"][4]
    )


@torch.inference_mode()
def evaluate(net, data, dev, calibrate=False):
    net.eval()
    curves = [np.zeros((5, 2, 2, n, n), np.int64) for n in (6, 3, 8)]
    total = np.zeros((2, len(TEMP)), np.float64)
    mass = np.zeros(2, np.int64)
    for f in range(0, len(data), BATCH):
        rows = range(f, min(f + BATCH, len(data)))
        x, y = pack(data, rows, dev)
        a, b = net(x)
        p = a.softmax(1)
        joint = torch.cat((p[:, :3], p[:, 3:4] * b.softmax(1), p[:, 4:]), dim=1)
        if not torch.isfinite(joint).all().item():
            raise ValueError("nonfinite surface")
        hats = [v.argmax(1).cpu().numpy() for v in (a, b, joint)]
        y = y.cpu().numpy()
        if calibrate:
            for k, v in enumerate((a, b)):
                labels = y[:, k]
                logits = v.permute(0, 2, 3, 1).cpu().numpy()
                mask = labels != 255
                q = logits[mask]
                if not len(q):
                    continue
                q -= q.max(1, keepdims=True)
                pos = q[np.arange(len(q)), labels[mask]]
                mass[k] += len(q)
                for i, t in enumerate(TEMP):
                    total[k, i] += np.sum(np.log(np.exp(q / t).sum(1)) - pos / t, dtype=float)
        for i, r in enumerate(rows):
            t, noise, focus = data[r][3:6]
            label, sub = y[i]
            typed = np.where(
                label < 3,
                label,
                np.where(
                    label == 3,
                    np.where(sub == 255, 255, 3 + sub),
                    np.where(label == 255, 255, label + 2),
                ),
            )
            for j, truth in enumerate((label, sub, typed)):
                keep = truth != 255
                n = curves[j].shape[-1]
                curves[j][t, noise, focus] += np.bincount(
                    n * truth[keep] + hats[j][i, keep], minlength=n * n
                ).reshape(n, n)

    def roll(a=slice(None), b=slice(None), c=slice(None)):
        return metrics(*(v[a, b, c].reshape(-1, *v.shape[-2:]).sum(0) for v in curves))

    stats = dict(
        all=roll(),
        natural=roll(c=0),
        focused=roll(c=1),
        clean=roll(b=0),
        perturbed=roll(b=1),
        frames=[roll(i) for i in range(5)],
    )
    if not calibrate:
        return stats
    losses = total / mass[:, None].clip(1)
    chosen = [TEMP[i] if m else 1 for m, i in zip(mass, losses.argmin(1), strict=True)]
    net.temperature.copy_(torch.tensor(chosen, device=dev))
    return dict(choice=chosen, grid=list(TEMP), nll=losses.tolist(), n=mass.tolist())


@torch.inference_mode()
def export(net, valid, path):
    import onnxruntime as ort

    net = net.to("cpu").eval()
    x = pack(valid, [0], "cpu")[0].contiguous()
    torch.onnx.export(
        net,
        (x,),
        str(path),
        input_names=["features"],
        output_names=["semantic", "names"],
        opset_version=17,
        dynamo=False,
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    changes = np.zeros(2, np.int64)
    peak = np.zeros(2)
    count = 0
    for i in range(0, len(valid), 11):
        x = pack(valid, [i], "cpu")[0].contiguous()
        output = sess.run(None, {"features": x.numpy()})
        mask = x.numpy()[0, 0] > 0
        count += int(mask.sum())
        for j, z in enumerate(net(x)):
            v = z.numpy()
            peak[j] = max(peak[j], np.max(np.abs(v - output[j])))
            changes[j] += np.count_nonzero((v[0].argmax(0) != output[j][0].argmax(0)) & mask)
    if max(peak) > 0.005 or changes.sum() > count * 1e-4:
        raise ValueError("ONNX drift")
    return dict(
        sha256=digest(path),
        bytes=path.stat().st_size,
        changed=changes.tolist(),
        cells=count,
        max_abs=peak.tolist(),
    )


def check(mode):
    data = read(REG / (mode + ".json"))
    s = data["model"]
    dest = folder(mode)
    if (
        read(dest / "model.json") != s
        or s["mode"] != mode
        or s["source"] != dependencies()
        or s["weights"] != digest(dest / "weights.safetensors")
        or s["export"]["sha256"] != digest(dest / "columns.onnx")
        or len(data["history"]) != s["epochs"]
        or s["chosen"] != max(data["history"], key=lambda r: valid_score(r["stats"]))["epoch"]
        or any(abs(valid_score(row["stats"]) - row["score"]) > 1e-8 for row in data["history"])
    ):
        raise ValueError("inconsistent registration result")
    print(
        mode,
        s["chosen"],
        round(data["quality"]["all"]["main"]["miou"], 5),
        round(data["quality"]["all"]["types"], 5),
        s["export"]["bytes"],
        s["export"]["changed"],
    )


def train(a):
    source = dependencies()
    dev = setup(a.device, memory_gib=a.memory_gib, threads=1)
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    fit, valid, freq, typed, bins = corpus(a.storage, a.smoke)
    model = SurfaceReadout(a.mode)
    initial = load_file(base())
    model.load_state_dict({**model.state_dict(), **initial}, strict=True)
    model.temperature.fill_(1)
    model.to(dev, memory_format=torch.channels_last)
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(
        [
            {"params": [v for name, v in model.named_parameters() if name in initial]},
            {"params": [v for name, v in model.named_parameters() if name not in initial]},
        ],
        weight_decay=0.004,
    )
    steps = 6 if a.smoke else STEPS
    epochs = 1 if a.smoke else EPOCHS
    lr = torch.optim.lr_scheduler.OneCycleLR(
        opt, [0.00055, 0.002], total_steps=steps * epochs, pct_start=0.2
    )

    def weights(f):
        return torch.tensor(
            np.clip((f.mean() / f.clip(1)) ** 0.4, 0.55, 3.4), dtype=torch.float32, device=dev
        )

    w = weights(freq)
    q = weights(typed[1:])
    best = -1.0
    chosen = 0
    history = []
    print(
        a.mode,
        len(fit),
        len(valid),
        freq.tolist(),
        typed.tolist(),
        list(map(len, bins)),
        flush=True,
    )
    for epoch in range(1, epochs + 1):
        t0 = perf_counter()
        model.train()
        running = torch.zeros((), device=dev)
        for i, rows in enumerate(schedule(rng, fit, bins, steps)):
            x, y = pack(fit, rows, dev)
            rotate = int(rng.integers(4))
            if rotate:
                x, y = (torch.rot90(v, rotate, (-2, -1)) for v in (x, y))
            if rng.random() < 0.5:
                x, y = x.flip(-1), y.flip(-1)
            if rng.random() < 0.11:
                x[:, CHANNELS:] = 0
            out = model(x.contiguous(memory_format=torch.channels_last))
            loss = objective(out, y, w, q)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3)
            opt.step()
            lr.step()
            average(ema, model, max(0.025, 1 / ((epoch - 1) * steps + i + 1)))
            running += loss.detach()
            if (i + 1) % 52 == 0:
                print(epoch, i + 1, round(float(loss.detach()), 4), used_mib(dev), flush=True)
        stats = evaluate(ema, valid, dev)
        score = valid_score(stats)
        row = dict(
            epoch=epoch,
            score=score,
            stats=stats,
            mean_loss=float(running) / steps,
            seconds=perf_counter() - t0,
            driver_mib=used_mib(dev),
        )
        history.append(row)
        print(
            "epoch",
            epoch,
            round(score, 5),
            round(stats["all"]["main"]["miou"], 5),
            round(stats["all"]["types"], 5),
            round(row["seconds"], 1),
            row["driver_mib"],
            flush=True,
        )
        if score > best:
            best = score
            chosen = epoch
            snapshot = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}
    ema.load_state_dict(snapshot)
    temperature = evaluate(ema, valid, dev, True)
    quality = evaluate(ema, valid, dev)
    if a.smoke:
        return
    dest = folder(a.mode)
    dest.mkdir(exist_ok=True, parents=True)
    weights_file = dest / "weights.safetensors"
    save_file({k: v.cpu().contiguous() for k, v in ema.state_dict().items()}, str(weights_file))
    del model, opt, lr, fit
    gc.collect()
    if dev == "mps":
        torch.mps.empty_cache()
    metadata = dict(
        mode=a.mode,
        source=source,
        fit=list(FIT),
        development=list(CALIBRATION),
        params=sum(p.numel() for p in ema.parameters()),
        seed=SEED,
        device=dev,
        memory_gib=a.memory_gib,
        torch=str(torch.__version__),
        batch=BATCH,
        steps=STEPS,
        epochs=EPOCHS,
        chosen=chosen,
        counts=freq.tolist(),
        names=typed.tolist(),
        bins=list(map(len, bins)),
        criterion="0.48 all mIoU + 0.22 last mIoU + 0.16 mean end-to-end water type IoU + 0.07 water IoU + 0.07 road IoU",
        temperature=temperature,
        weights=digest(weights_file),
        export=export(ema, valid, dest / "columns.onnx"),
    )
    (dest / "model.json").write_text(dumps(metadata) + "\n")
    (REG / (a.mode + ".json")).write_text(
        dumps(dict(model=metadata, history=history, quality=quality)) + "\n"
    )
    check(a.mode)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage", type=Path, default=Path("runs"))
    p.add_argument("--device", choices=("mps", "cpu", "cuda", "auto"), default="auto")
    p.add_argument("--memory-gib", type=float, default=1.65)
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.check:
        check(a.mode)
    else:
        train(a)


if __name__ == "__main__":
    main()
