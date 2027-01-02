"""Learn a sharper class and range head from calibrated square camera inputs.

The high-resolution student may learn from a frozen Small encoder using
training clips only. 'native' and 'pupil' have the same inference graph.
Neither needs the teacher at runtime. The separate 'small' arm is a teacher
and requires externally obtained ViT weights for its features.
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from fused_maps import CALIBRATION, FIT, KIT, digest, read
from pair_dataset import TILES
from pair_features import FILE, WIDTH, item
from safetensors.torch import load_file
from square_model import MODES, Square, losses
from square_teacher import DEST, NUM, part
from train_pair import display, quality, save, source, tensor, write

from bevflight.vision.runtime import setup, used_mib

SEED = 140728
STEPS = 240
EPOCHS = 12
CROP = 64
VAL_BATCH = 4
BASE = KIT / "paired"


def folder(mode):
    return BASE / ("square-" + mode)


def shard(root, key, mode, *, fit=False):
    def get(p):
        return np.load(p, mmap_mode="r")

    return (
        get(item(root, key)),
        get(part(root, key, "rgb")),
        get(part(root, key, "taps")) if mode == "small" else None,
        get(part(root, key, "soft")) if mode == "pupil" and fit else None,
    )


def select(shard, n, i, j, flip):
    dense, raw, taps, soft = shard
    r, c = i + CROP, j + CROP
    x = dense[n, :, i:r, j:c]
    rgb = raw[n, 5 * i : 5 * r, 5 * j : 5 * c].transpose(2, 0, 1)
    desc = taps[n, :, i // 4 : r // 4, j // 4 : c // 4] if taps is not None else None
    q = soft[n, :, i:r, j:c] if soft is not None else None
    if flip:
        x = x[:, :, ::-1].copy()
        x[38] *= -1
        rgb = rgb[:, :, ::-1]
        if desc is not None:
            desc = desc[:, :, ::-1]
        if q is not None:
            q = q[:, :, ::-1]
    return x, rgb, desc, q


def batches(root, mode, rng, count, smoke):
    """Two districts mapped per batch. At most one shard per input and district."""
    for _ in range(3):
        keys = list(rng.permutation(FIT))
        for a, b in zip(keys[::2], keys[1::2], strict=True):
            sets = [shard(root, k, mode, fit=True) for k in (a, b)]
            for _ in range(STEPS // 24):
                batch = []
                for n in range(count):
                    k = sets[n % 2]
                    ix = rng.integers(len(k[0]))
                    i, j = 4 * rng.integers(0, (96 - CROP) // 4 + 1, size=2)
                    batch.append(select(k, ix, i, j, rng.integers(2)))
                yield tuple(
                    None if arr[0] is None else np.stack(arr) for arr in zip(*batch, strict=True)
                )
                if smoke:
                    return
            del k, batch, sets


def inputs(block, dev):
    dense, rgb, desc, soft = block
    val = tensor(dense, dev)
    photo = tensor(rgb, dev) / 127.5 - 1.0
    args = (val[:, :WIDTH], photo)
    if desc is not None:
        args = (*args, tensor(desc, dev) / 32.0)
    return args, val[:, WIDTH], val[:, WIDTH + 1], tensor(soft, dev) if soft is not None else None


def validation(root, key, mode, dev, limit=NUM):
    x, rgb, t, _ = shard(root, key, mode)
    for i in range(0, limit, VAL_BATCH):
        span = slice(i, i + VAL_BATCH)
        frame = (
            x[span],
            rgb[span].transpose(0, 3, 1, 2),
            t[span] if t is not None else None,
            None,
        )
        yield i, inputs(frame, dev)


@torch.inference_mode()
def evaluate(net, root, mode, device, smoke=False):
    net.eval()
    cm = np.zeros((2, 2, 7, 7), np.int64)
    error = np.zeros((2, 2, 5), np.float64)
    cal = np.zeros((2, 2, 10, 3), np.float64)
    for key in CALIBRATION:
        for i, (a, z, y, _) in validation(root, key, mode, device, 4 if smoke else NUM):
            logits, d, _, good = net(*a)
            labels = logits.argmax(1).cpu().numpy()
            metrics = (
                torch.stack(
                    [
                        z,
                        y,
                        d[:, 0],
                        a[0][:, 37],
                        torch.linalg.vector_norm(a[0][:, 14:17], dim=1),
                        good[:, 0].sigmoid(),
                    ],
                    1,
                )
                .cpu()
                .numpy()
            )
            if not np.isfinite(metrics).all():
                raise ValueError("invalid estimated depth or confidence")
            for j, (truth, kind, estimated, sample, scale, reliable) in enumerate(metrics):
                u = (i + j) % 2
                v = int(((i + j) // 10) % 3 != 0)
                ids = (7 * kind.astype(np.int32) + labels[j]).ravel()
                cm[u, v] += np.bincount(ids, minlength=49).reshape(7, 7)
                valid = (truth > 0) & (sample < 0.5)
                err = np.abs(estimated - truth)[valid]
                error[u, v] += [
                    valid.sum(),
                    (err / truth[valid]).sum(dtype=float),
                    err.sum(dtype=float),
                    (err <= 5).sum(),
                    (labels[j][valid] == 6).sum(),
                ]
                p = reliable[valid]
                index = np.minimum(9, (10 * p).astype(np.int32))
                for n, weights in enumerate((None, p, err * scale[valid] <= 5)):
                    cal[u, v, :, n] += np.bincount(index, weights=weights, minlength=10)
    result = {}
    for name, s, t in (
        ("all", slice(None), slice(None)),
        ("front", 0, slice(None)),
        ("down", 1, slice(None)),
        ("clean", slice(None), 0),
        ("perturbed", slice(None), 1),
    ):
        counts = cm[s, t].reshape(-1, 7, 7).sum(0)
        e = error[s, t].reshape(-1, 5).sum(0)
        c = cal[s, t].reshape(-1, 10, 3).sum(0)
        result[name] = dict(
            **quality(counts),
            **display(e),
            bins=c.tolist(),
            within_5m_xyz=c[:, 2].sum() / max(1, e[0]),
            xyz_ece=np.abs(c[:, 1] - c[:, 2]).sum() / max(1, e[0]),
        )
    return result


@torch.inference_mode()
def soft_labels(net, root, dev):
    """No soft supervision is computed on the dev, review or transfer geographies."""
    logs = {}
    for key in FIT:
        path = part(root, key, "soft")
        y = np.lib.format.open_memmap(
            path.with_suffix(".tmp"), "w+", dtype=np.float16, shape=(NUM, 8, 96, 96)
        )
        for i, (args, *_) in validation(root, key, "small", dev):
            logits, d, *_ = net(*args)
            values = torch.cat([logits, d], 1).cpu().numpy()
            if not np.isfinite(values).all():
                raise ValueError("invalid soft targets")
            y[i : i + len(values)] = values
        y.flush()
        del y
        path.with_suffix(".tmp").replace(path)
        logs[key] = digest(path)
        print("soft", key, logs[key][:12], flush=True)
    return logs


@torch.inference_mode()
def export(net, root, mode, path):
    import onnxruntime as ort

    net.eval()
    names = ["features", "rgb"] + (["tokens"] if net.external else [])
    a = next(validation(root, CALIBRATION[0], mode, "cpu"))[1][0]
    torch.onnx.export(
        net,
        tuple(t[:2].contiguous() for t in a),
        str(path),
        input_names=names,
        output_names=["logits", "optical_z", "scale", "within_5_logit"],
        dynamo=False,
        opset_version=17,
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    n = flips = 0
    err = np.zeros(4)
    for key in CALIBRATION:
        # Every fifth clip across the three development tiles.
        x, rgb, t, _ = shard(root, key, mode)
        for i in range(0, NUM, 50):
            interval = slice(i, i + 2)
            batch = (
                x[interval],
                rgb[interval].transpose(0, 3, 1, 2),
                t[interval] if t is not None else None,
                None,
            )
            args = inputs(batch, "cpu")[0]
            ref = [v.numpy() for v in net(*args)]
            out = session.run(None, dict(zip(names, (v.numpy() for v in args), strict=True)))
            err = np.maximum(
                err, [float(np.abs(q - v).max()) for q, v in zip(ref, out, strict=True)]
            )
            n += ref[0].shape[0] * 96 * 96
            flips += int((ref[0].argmax(1) != out[0].argmax(1)).sum())
    if flips * 10000 > n or err.max() > 0.03:
        raise ValueError((n, flips, err))
    return dict(
        sha256=digest(path),
        bytes=path.stat().st_size,
        pixels=n,
        flips=flips,
        max_abs_logit_depth_scale_quality=err.tolist(),
    )


def check(mode):
    dest = folder(mode)
    info = read(dest / "model.json")
    report = read(DEST / (mode + ".json"))
    if (
        info != report["model"]
        or info["source"] != digest(FILE)
        or info["captures"] != digest(DEST / "rgb.json")
        or info["learned"] != digest(dest / "head.safetensors")
        or info["export"]["sha256"] != digest(dest / "head.onnx")
        or info["chosen"] != max(report["history"], key=lambda r: r["score"])["epoch"]
        or info["fit"] != list(FIT)
        or info["development"] != list(CALIBRATION)
        or (mode == "pupil" and info["teacher"] != digest(DEST / "small.json"))
        or (
            mode == "small"
            and (set(report["soft"]) != set(FIT) or info["teacher"] != digest(DEST / "taps.json"))
        )
    ):
        raise ValueError("unaligned model card")
    print("checked", mode, info["chosen"], info["export"]["bytes"])


def fit(a):
    root = a.storage
    mode = a.mode
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    teacher = None
    if not a.smoke:
        if mode == "small":
            teacher = digest(DEST / "taps.json")
        if mode == "pupil":
            check("small")
            teacher = digest(DEST / "small.json")
            labels = read(DEST / "small.json")["soft"]
            if any(digest(part(root, k, "soft")) != labels[k] for k in FIT):
                raise ValueError("changed soft target")
        for stage in ("rgb", "taps") if mode == "small" else ("rgb",):
            manifest = read(DEST / (stage + ".json"))
            if manifest["source"] != digest(FILE) or any(
                digest(part(root, k, stage)) != manifest["tiles"][k]["cache"] for k in TILES
            ):
                raise ValueError("changed training data")
    weights = source(root) if not a.smoke else np.ones(7)
    dev = setup(a.device, memory_gib=a.memory_gib, threads=1)
    weights = torch.tensor(weights, device=dev, dtype=torch.float32)
    net = Square(mode).to(dev, memory_format=torch.channels_last)
    nparams = sum(p.numel() for p in net.parameters())
    optim = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.019)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        optim,
        max_lr=0.002,
        epochs=EPOCHS,
        steps_per_epoch=STEPS,
        pct_start=0.12,
        div_factor=10,
        final_div_factor=20,
    )
    best = -np.inf
    history = []
    dest = folder(mode)
    if not a.smoke:
        dest.mkdir(exist_ok=True, parents=True)
    path = dest / "head.safetensors"
    for epoch in range(1, EPOCHS + 1):
        start = perf_counter()
        net.train()
        costs = []
        peak = 0
        for j, batch in enumerate(batches(root, mode, rng, a.batch, a.smoke), 1):
            args, z, y, target = inputs(batch, dev)
            optim.zero_grad(set_to_none=True)
            loss = losses(net(*args), args[0], z, y, weights, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optim.step()
            sched.step()
            costs.append(loss.detach())
            if j % 12 == 0:
                peak = max(peak, used_mib(dev))
            if j % 60 == 0:
                print(mode, epoch, j, round(float(loss.detach()), 5), peak, flush=True)
        if not a.smoke and j != STEPS:
            raise ValueError("missing optimization steps")
        stats = evaluate(net, root, mode, dev, a.smoke)
        s = stats["all"]
        value = s["miou"] - 2 * s["absrel"]
        avg = float(torch.stack(costs).mean())
        if not np.isfinite(value + avg):
            raise ValueError("nonfinite objective")
        entry = dict(
            epoch=epoch,
            stats=stats,
            score=value,
            loss=avg,
            driver_mib=max(peak, used_mib(dev)),
            seconds=round(perf_counter() - start, 3),
        )
        history.append(entry)
        print(
            "epoch",
            mode,
            epoch,
            nparams,
            round(avg, 4),
            round(s["miou"], 5),
            round(s["absrel"], 5),
            round(s["within_5m_xyz"], 5),
            entry["seconds"],
            entry["driver_mib"],
            flush=True,
        )
        if a.smoke:
            return
        if value > best:
            best = value
            save(net, path)
    pick = max(history, key=lambda r: r["score"])
    del optim, sched, args, costs
    gc.collect()
    if dev == "mps":
        torch.mps.empty_cache()
    net.load_state_dict(load_file(str(path)))
    net.eval()
    soft = soft_labels(net, root, dev) if mode == "small" else None
    del net
    gc.collect()
    if dev == "mps":
        torch.mps.empty_cache()
    model = Square(mode).eval()
    model.load_state_dict(load_file(str(path)))
    exported = export(model, root, mode, dest / "head.onnx")
    metadata = dict(
        mode=mode,
        seed=SEED,
        fit=list(FIT),
        development=list(CALIBRATION),
        source=digest(FILE),
        captures=digest(DEST / "rgb.json"),
        teacher=teacher,
        teacher_input_at_inference=(mode == "small"),
        trainable_parameters=nparams,
        epochs=EPOCHS,
        steps=STEPS,
        batch=a.batch,
        device=dev,
        torch=str(torch.__version__),
        limit_gib=a.memory_gib,
        chosen=pick["epoch"],
        choice="Max development six-class mIoU minus twice depth AbsRel",
        learned=digest(path),
        export=exported,
    )
    write(dest / "model.json", metadata)
    write(DEST / (mode + ".json"), dict(model=metadata, history=history, soft=soft))
    print("selected", mode, pick["epoch"], pick["score"], exported, flush=True)
    check(mode)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage", type=Path, required=True)
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--memory-gib", type=float, default=2.1)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.batch < 2 or a.batch > 12:
        p.error("use 2-12 views per batch")
    if a.check:
        check(a.mode)
    else:
        fit(a)


if __name__ == "__main__":
    main()
