"""Fine-tune the square camera on general flights and small-surface strips.

Both corpora use the same sixteen training tiles. Inputs are grouped by
tile to limit file-backed pages. The three separate development tiles
choose the checkpoint. Evaluation flight records are never loaded here.
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from air_pairs import KIT, OUT, digest, read
from fit_square import folder as start
from fused_maps import CALIBRATION, FIT
from pair_dataset import TILES
from safetensors.torch import load_file
from square_teacher import DEST, NUM, part
from surface_camera import SurfaceCamera, objective
from target_descriptors import OUT as DESCRIPTORS
from target_descriptors import tokens
from train_pair import display, quality, save, source, tensor, write
from train_surface_names import WIDTH, paths, sources, stats, validate_data

from bevflight.vision.runtime import setup, used_mib

EPOCHS = 12
STEPS = 256
CROP = 64
BATCH = 4
SEED = 1237419
BASE = OUT / "surfaces"


def folder(variant):
    return KIT / "surfaces" / variant


def locations(root, k, extra):
    return (*paths(root, k, extra), tokens(root, k) if extra else part(root, k, "taps"))


def tutor(root, k, extra):
    return root / "paired/surfaces" / k / ("target.npy" if extra else "general.npy")


def arrays(root, k, extra, variant, train):
    loc = locations(root, k, extra)
    need = loc if variant == "small" else loc[:3]
    add = (tutor(root, k, extra),) if variant == "pupil" and train else ()
    return [np.load(f, mmap_mode="r", allow_pickle=False) for f in need + add]


def inputs(arrays, frames, variant, dev):
    x, rgb, labels = arrays[:3]
    h = tensor(x[frames], dev)
    photo = tensor(rgb[frames].transpose(0, 3, 1, 2), dev) / 127.5 - 1.0
    s = torch.tensor(labels[frames].astype(np.int64), device=dev)
    args = (h[:, :WIDTH], photo)
    if variant == "small":
        args = (*args, tensor(arrays[3][frames], dev) / 32.0)
    return args, h[:, WIDTH], h[:, WIDTH + 1], s


def batches(root, variant, rng, smoke):
    # Per step sample both cameras and two tiles. The strip source
    # alternates between the two tiles, independent of turn outcomes.
    for _ in range(4):
        keys = rng.permutation(FIT)
        for ka, kb in zip(keys[::2], keys[1::2], strict=True):
            a = bool(rng.integers(2))
            b = not a
            sets = [arrays(root, k, extra, variant, True) for k, extra in ((ka, a), (kb, b))]
            for _ in range(STEPS // 32):
                group = []
                for ix in rng.permutation(BATCH):
                    which = ix // 2
                    feature, raw, names, context = sets[which]
                    frame = int(2 * rng.integers(NUM // 2) + ix % 2)
                    i, j = 4 * rng.integers(0, (96 - CROP) // 4 + 1, size=2)
                    v, u = slice(i, i + CROP), slice(j, j + CROP)
                    x = feature[frame, :, v, u]
                    im = raw[frame, 5 * i : 5 * (i + CROP), 5 * j : 5 * (j + CROP)].transpose(
                        2, 0, 1
                    )
                    y = names[frame, v, u]
                    if variant == "small":
                        c = context[frame, :, i // 4 : (i + CROP) // 4, j // 4 : (j + CROP) // 4]
                    else:
                        c = context[frame, :, v, u]
                    if rng.integers(2):
                        x = x[:, :, ::-1].copy()
                        x[38] *= -1
                        im, y, c = im[:, :, ::-1], y[:, ::-1], c[:, :, ::-1]
                    group.append((x, im, y, c))
                yield tuple(np.stack(q) for q in zip(*group, strict=True))
                if smoke:
                    return
                del x, im, y, c, feature, raw, names, context, group
            del sets


def train_data(batch, variant, dev):
    data, rgb, names, features = batch
    v = tensor(data, dev)
    args = (v[:, :WIDTH], tensor(rgb, dev) / 127.5 - 1)
    aux = tensor(features, dev)
    if variant == "small":
        args = (*args, aux / 32.0)
        aux = None
    return (
        args,
        v[:, WIDTH],
        v[:, WIDTH + 1],
        torch.tensor(names.astype(np.int64), device=dev),
        aux,
    )


@torch.inference_mode()
def evaluate(model, root, variant, dev, smoke=False):
    model.eval()
    six = np.zeros((2, 2, 2, 7, 7), np.int64)
    names = np.zeros((2, 2, 2, 4, 4), np.int64)
    errors = np.zeros((2, 2, 2, 6), np.float64)
    for extra in (0, 1):
        for k in (FIT[0],) if smoke else CALIBRATION:
            shots = arrays(root, k, extra, variant, False)
            for n in range(0, 4 if smoke else NUM, 4):
                args, z, y, lab = inputs(shots, slice(n, n + 4), variant, dev)
                logits, d, _, _, sub, _ = model(*args)
                pixel = (7 * y.long() + logits.argmax(1)).cpu().numpy()
                label = (4 * lab + sub.argmax(1)).cpu().numpy()
                x = args[0]
                q = (
                    torch.stack(
                        (z, d[:, 0], x[:, 37], torch.linalg.vector_norm(x[:, 14:17], dim=1)), 1
                    )
                    .cpu()
                    .numpy()
                )
                if not np.isfinite(q).all():
                    raise ValueError("invalid depth")
                for j, (original, predicted, anchor, scale) in enumerate(q):
                    ix = extra, (n + j) % 2, int(((n + j) // 10) % 3 != 0)
                    six[ix] += np.bincount(pixel[j].ravel(), minlength=49).reshape(7, 7)
                    names[ix] += np.bincount(label[j].ravel(), minlength=16).reshape(4, 4)
                    valid = (original > 0) & (anchor < 0.5)
                    delta = abs(predicted - original)[valid]
                    errors[ix] += [
                        valid.sum(),
                        (delta / original[valid]).sum(dtype=float),
                        delta.sum(dtype=float),
                        (delta <= 5).sum(),
                        (pixel[j][valid] % 7 == 6).sum(),
                        (delta * scale[valid] <= 5).sum(),
                    ]
            del shots

    def report(i=slice(None), j=slice(None), k=slice(None)):
        c = six[i, j, k].reshape(-1, 7, 7).sum(0)
        t = names[i, j, k].reshape(-1, 4, 4).sum(0)
        e = errors[i, j, k].reshape(-1, 6).sum(0)
        return dict(
            **quality(c),
            **display(e[:5]),
            within_5m_xyz=float(e[-1] / max(1, e[0])),
            types=stats(t),
        )

    return dict(
        all=report(),
        natural=report(0),
        targeted=report(1),
        front=report(j=0),
        down=report(j=1),
        clean=report(k=0),
        perturbed=report(k=1),
    )


def objective_value(r):
    q = r["all"]
    return (
        0.55 * r["natural"]["miou"]
        + 0.45 * r["targeted"]["miou"]
        - 2 * q["absrel"]
        + 0.20 * q["types"]["miou_types"]
        + 0.10 * (q["iou"][3] + q["iou"][4])
    )


@torch.inference_mode()
def soft(model, root, dev):
    model.eval()
    details = {}
    for k in FIT:
        for extra in (0, 1):
            shots = arrays(root, k, extra, "small", False)
            dst = tutor(root, k, extra)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(".tmp")
            out = np.lib.format.open_memmap(tmp, "w+", dtype=np.float16, shape=(NUM, 11, 96, 96))
            for n in range(0, NUM, 4):
                sl = slice(n, n + 4)
                src = inputs(shots, sl, "small", dev)[0]
                result = model(*src)
                code = torch.cat((result[0], result[4]), 1).cpu().numpy().astype(np.float16)
                if not np.isfinite(code).all():
                    raise ValueError("bad teacher response")
                out[sl] = code
            out.flush()
            del out, shots
            tmp.replace(dst)
            details[f"{k}/{extra}"] = digest(dst)
        print("teacher", k, flush=True)
    return details


@torch.inference_mode()
def export(net, root, variant, path):
    import onnxruntime as ort

    net.eval()
    names = ["features", "rgb"] + (["tokens"] if net.external else [])
    data = arrays(root, CALIBRATION[0], False, variant, False)
    example = inputs(data, slice(0, 2), variant, "cpu")[0]
    torch.onnx.export(
        net,
        tuple(t.contiguous() for t in example),
        str(path),
        input_names=names,
        output_names=["logits", "optical_z", "scale", "within_5_logit", "types", "wet"],
        dynamo=False,
        opset_version=17,
    )
    del data
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    err = np.zeros(6)
    count = flips = subtype = 0
    for k in CALIBRATION:
        for extra in (0, 1):
            shots = arrays(root, k, extra, variant, False)
            for n in range(0, NUM, 50):
                args = inputs(shots, slice(n, n + 2), variant, "cpu")[0]
                ref = [r.numpy() for r in net(*args)]
                actual = sess.run(None, dict(zip(names, (r.numpy() for r in args), strict=True)))
                err = np.maximum(
                    err, [float(np.max(abs(x - y))) for x, y in zip(ref, actual, strict=True)]
                )
                count += 2 * 96 * 96
                flips += int((ref[0].argmax(1) != actual[0].argmax(1)).sum())
                subtype += int((ref[4].argmax(1) != actual[4].argmax(1)).sum())
            del shots
    if not np.isfinite(err).all() or err.max() > 0.03 or max(flips, subtype) * 10000 > count:
        raise ValueError("camera export drift")
    return dict(
        bytes=path.stat().st_size,
        sha256=digest(path),
        pixels=count,
        classes=flips,
        names=subtype,
        max_abs=err.tolist(),
    )


def parent(variant):
    data = sources()
    data["initial"] = digest(DEST / (variant + ".json"))
    data["targeted"] = digest(DESCRIPTORS)
    data["natural"] = digest(DEST / "taps.json")
    if variant == "pupil":
        data["teacher"] = digest(BASE / "small.json")
    return data


def verify(root, variant):
    weights = source(root)
    counts = validate_data(root)
    if variant == "small":
        docs = [read(DEST / "taps.json"), read(DESCRIPTORS)]
        for k in TILES:
            for i in (0, 1):
                if digest(locations(root, k, i)[-1]) != docs[i]["tiles"][k]["cache"]:
                    raise ValueError("changed frozen features")
    else:
        teacher = read(BASE / "small.json")["soft"]
        for k in FIT:
            for i in (0, 1):
                if digest(tutor(root, k, i)) != teacher[f"{k}/{i}"]:
                    raise ValueError("inconsistent teacher")
    if (
        digest(start(variant) / "head.safetensors")
        != read(DEST / (variant + ".json"))["model"]["learned"]
    ):
        raise ValueError("upstream model changed")
    return weights, counts


def check(variant):
    dest = folder(variant)
    data = read(BASE / (variant + ".json"))
    info = data["model"]
    if (
        read(dest / "model.json") != info
        or info["source"] != parent(variant)
        or info["weights"] != digest(dest / "head.safetensors")
        or info["export"]["sha256"] != digest(dest / "head.onnx")
        or info["chosen"]
        != max(data["history"], key=lambda x: objective_value(x["stats"]))["epoch"]
        or info["fit"] != list(FIT)
        or info["development"] != list(CALIBRATION)
        or len(data["history"]) != info["epochs"]
        or any(abs(row["score"] - objective_value(row["stats"])) > 1e-9 for row in data["history"])
    ):
        raise ValueError("camera report changed")
    print("checked", variant, info["chosen"], info["export"]["bytes"])


def train(a):
    root = a.storage
    v = a.variant
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    weights, counts = (np.ones(7), None) if a.smoke else verify(root, v)
    dev = setup(a.device, memory_gib=a.memory_gib, threads=1)
    net = SurfaceCamera(v)
    net.initial.load_state_dict(load_file(str(start(v) / "head.safetensors")))
    net.to(dev, memory_format=torch.channels_last)
    count = sum(p.numel() for p in net.parameters())
    weights = torch.tensor(weights, device=dev, dtype=torch.float32)
    subtype = torch.tensor([1.0, 3.0, 4.0, 8.0], device=dev)
    rates = [0.00032, 0.00125]
    new = [p for name, p in net.named_parameters() if not name.startswith("initial.")]
    opt = torch.optim.AdamW(
        [{"params": net.initial.parameters()}, {"params": new}], weight_decay=0.015
    )
    lr = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=rates,
        epochs=EPOCHS,
        steps_per_epoch=STEPS,
        pct_start=0.1,
        div_factor=12,
        final_div_factor=12,
    )
    dest = folder(v)
    if not a.smoke:
        dest.mkdir(parents=True, exist_ok=True)
    path = dest / "head.safetensors"
    history = []
    best = -np.inf
    for epoch in range(1, EPOCHS + 1):
        net.train()
        t = perf_counter()
        peak = 0
        costs = []
        for j, b in enumerate(batches(root, v, rng, a.smoke), 1):
            args, z, y, labels, soft_values = train_data(b, v, dev)
            opt.zero_grad(set_to_none=True)
            result = net(*args)
            loss = objective(result, args[0], z, y, labels, weights, subtype, soft_values)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            lr.step()
            costs.append(loss.detach())
            if j % 8 == 0:
                peak = max(peak, used_mib(dev))
            if j % 64 == 0:
                print(v, epoch, j, round(float(loss.detach()), 4), peak, flush=True)
        if not a.smoke and j != STEPS:
            raise ValueError("unexpected number of batches")
        s = evaluate(net, root, v, dev, a.smoke)
        value = objective_value(s)
        avg = float(torch.stack(costs).mean())
        if not np.isfinite(avg + value):
            raise ValueError("bad training loss")
        row = dict(
            epoch=epoch,
            stats=s,
            score=value,
            loss=avg,
            driver_mib=max(peak, used_mib(dev)),
            seconds=round(perf_counter() - t, 3),
        )
        history.append(row)
        q = s["all"]
        print(
            "epoch",
            v,
            epoch,
            count,
            round(avg, 4),
            *[
                round(x, 5)
                for x in (
                    s["natural"]["miou"],
                    s["targeted"]["miou"],
                    q["absrel"],
                    q["iou"][3],
                    q["iou"][4],
                    q["types"]["miou_types"],
                    value,
                )
            ],
            row["seconds"],
            row["driver_mib"],
            flush=True,
        )
        if a.smoke:
            return
        if value > best:
            best = value
            save(net, path)
    pick = max(history, key=lambda r: r["score"])
    del opt, lr, args, costs, loss, result
    gc.collect()
    if dev == "mps":
        torch.mps.empty_cache()
    net.load_state_dict(load_file(str(path)))
    responses = soft(net, root, dev) if v == "small" else None
    del net
    gc.collect()
    if dev == "mps":
        torch.mps.empty_cache()
    net = SurfaceCamera(v).eval()
    net.load_state_dict(load_file(str(path)))
    exported = export(net, root, v, dest / "head.onnx")
    info = dict(
        variant=v,
        source=parent(v),
        fit=list(FIT),
        development=list(CALIBRATION),
        seed=SEED,
        external_image_encoder=v == "small",
        parameters=count,
        trainable=count,
        epochs=EPOCHS,
        steps=STEPS,
        batch=BATCH,
        device=dev,
        torch=str(torch.__version__),
        limit_gib=a.memory_gib,
        draws=EPOCHS * STEPS * BATCH,
        chosen=pick["epoch"],
        choice="0.55 general + 0.45 targeted six-class mIoU - 2 AbsRel + 0.20 subtype mIoU + 0.10 (road + water IoU) on three development tiles",
        weights=digest(path),
        export=exported,
    )
    write(dest / "model.json", info)
    write(BASE / (v + ".json"), dict(model=info, history=history, examples=counts, soft=responses))
    check(v)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage", type=Path)
    p.add_argument("--variant", choices=("small", "pupil"), required=True)
    p.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    p.add_argument("--memory-gib", type=float, default=2.15)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.check:
        check(a.variant)
    elif a.storage is None:
        p.error("supply --storage")
    else:
        train(a)
