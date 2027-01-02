"""Fit a survey teacher, then test supervision, extra RGB and distillation.

All gradients use just sixteen geographic tiles. The three development
tiles select an epoch, scalar temperature, and teacher size. No training
step can read the subsequent route labels. Use independent readouts for
map quality and closed-loop navigation.
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from fused_maps import CALIBRATION, DEST, FIT, KIT, ROOT, TILES, VIEW, WIDTH, digest, read
from patrol_branch import BASE, BASIN, DIMS, SOFT, STUDENTS, VISUAL, Broad, Combined, side_input
from patrol_tokens import OUT, SIZES, description
from safetensors.torch import load_file, save_file
from sweep_inputs import appearance, load_capture
from torch import nn
from train_alignment import fit_temperature, load_inputs, weights
from train_chart import confusion, stats
from train_sweep import loss as supervised

from bevflight.report import dumps
from bevflight.vision.runtime import setup, used_mib

FOLDER = KIT / "distil"
SEED = 702783
BATCH = 6
CROP = 36
STEPS = 36
R = 200


def token_info(root, mode, keys=TILES):
    from bevflight.vision.transfer import SOURCES

    info = {}
    for k in keys:
        folder = root / "tokens" / mode
        m = read(folder / (k + ".json"))
        if (
            m["spec"]["model"] != mode
            or m["spec"]["dims"] != DIMS[mode]
            or m["spec"]["upstream"] != SOURCES[mode][-1]
            or list(m["files"]) != list(VIEW)
        ):
            raise ValueError("wrong teacher")
        for v in VIEW:
            if digest(description(folder, k, v)) != m["files"][v]:
                raise ValueError("features have changed")
        info[k] = m
    return info


def texture_cache(root, source, key, stamp):
    folder = root / "tokens/rgb"
    folder.mkdir(parents=True, exist_ok=True)
    if stamp != digest(source / key / "mosaic.jpg"):
        raise ValueError("wrong RGB capture")
    card = folder / (key + ".json")
    rec = read(card) if card.exists() else {}
    if rec.get("capture") == stamp and all(
        description(folder, key, v).is_file()
        and digest(description(folder, key, v)) == rec["files"][v]
        for v in VIEW
    ):
        return
    rgb, _, _ = load_capture(source, key)
    rec = dict(capture=stamp, files={})
    for v in VIEW:
        path = description(folder, key, v)
        # The raw camera mosaic is north-up, the feature grid increases northward.
        np.save(path, np.ascontiguousarray(appearance(rgb, key, v)[::-1]), allow_pickle=False)
        rec["files"][v] = digest(path)
    card.write_text(dumps(rec) + "\n")


def get_extra(root, k, v, m, i=0, j=0, h=200, w=200):
    if m not in (*VISUAL, *SIZES):
        return None
    tokens = m in SIZES
    folder = root / "tokens" / (m if tokens else "rgb")
    path = description(folder, k, VIEW[v])
    x = np.load(path, allow_pickle=False, mmap_mode="r")
    scale = 1 if tokens else 10
    if (
        x.shape != (R * scale, R * scale, DIMS[m] if tokens else 3)
        or x.dtype != (np.int8 if tokens else np.uint8)
        or i < 0
        or j < 0
        or i + h > R
        or j + w > R
    ):
        raise ValueError("wrong auxiliary shape")
    return side_input(m, x[scale * i : scale * (i + h), scale * j : scale * (j + w)])


def dataset(root, m, teacher):
    bundle, count = load_inputs(root / "alignment/train")
    samples = read(DEST / "train-features.json")["inputs"]
    notes = {}
    if m in SIZES:
        notes = token_info(root, m)
        if any(samples[k]["rgb"] != notes[k]["rgb"] for k in TILES):
            raise ValueError("unpaired teacher and flight input")
    if m in VISUAL:
        for k in TILES:
            texture_cache(root, root / samples[k]["source"], k, samples[k]["rgb"])
    targets = {}
    if m in SOFT:
        record = read(OUT / (teacher + "-soft.json"))
        if record["teacher"] != digest(FOLDER / teacher / "model.json") or set(
            record["files"]
        ) != set(FIT):
            raise ValueError("different teacher or geography")
        for k in FIT:
            path = root / "tokens" / teacher / (k + "-soft.npy")
            if digest(path) != record["files"][k]:
                raise ValueError("mismatched teacher")
            z = np.load(path, allow_pickle=False)
            if z.shape != (3, 6, R, R) or not np.isfinite(z).all():
                raise ValueError("invalid teacher logits")
            targets[k] = z
    return bundle, count, notes, targets


def schedule(rng, bundle):
    # This schedule and all geometry transforms are identical across arms.
    sequence = np.tile(FIT, int(np.ceil(STEPS * BATCH / len(FIT))))
    rng.shuffle(sequence)
    for n, k in enumerate(sequence[: STEPS * BATCH]):
        _, y, groups = bundle[k]
        if n % BATCH < 2:
            r, c = rng.integers(0, R - CROP + 1, 2)
        else:
            cloud = (
                np.argwhere(y[5])
                if n % BATCH == 2 and y[5].any()
                else groups[rng.integers(len(groups))]
            )
            centre = cloud[rng.integers(len(cloud))]
            r, c = np.clip(centre - rng.integers(CROP // 4, 3 * CROP // 4, 2), 0, R - CROP)
        view = int(rng.choice(3, p=(0.5, 0.25, 0.25)))
        yield str(k), view, int(r), int(c), int(rng.integers(4)), int(rng.choice([-1, 1]))


def tensor(x, dev):
    return (
        torch.from_numpy(np.ascontiguousarray(x))
        .permute(0, 3, 1, 2)
        .to(dev, torch.float32, memory_format=torch.channels_last)
    )


def batches(root, bundle, targets, rng, m, dev):
    seq = iter(schedule(rng, bundle))
    for _ in range(STEPS):
        x = np.empty((BATCH, CROP, CROP, WIDTH), np.float32)
        y = np.empty((BATCH, CROP, CROP, 9), np.float32)
        soft = np.empty((BATCH, CROP, CROP, 6), np.float32) if targets else None
        extra = None
        for n in range(BATCH):
            k, v, r, c, q, h = next(seq)
            views, truth, _ = bundle[k]

            def apply(a, q=q, h=h):
                return np.rot90(a, q, (0, 1))[:, ::h]

            def crop(a, r=r, c=c, rot=apply):
                return rot(a[:, r : r + CROP, c : c + CROP].transpose(1, 2, 0))

            x[n] = crop(views[v])
            y[n] = crop(truth[:9])
            if targets:
                soft[n] = crop(targets[k][v])
            e = get_extra(root, k, v, m, r, c, CROP, CROP)
            if e is not None:
                if extra is None:
                    extra = np.empty((BATCH, *e.shape), np.float32)
                extra[n] = apply(e)
        yield [tensor(a, dev) if a is not None else None for a in (x, extra, y, soft)]


def objective(out, y, w, source):
    hard = supervised(out, y, w)
    if source is None:
        return hard
    # Teacher values are already divided by its calibration temperature.
    # Keep hard labels dominant and never distil into an unobserved cell.
    t = 2.0
    q = (source / t).softmax(1)
    kl = (q * ((source / t).log_softmax(1) - (out[0] / t).log_softmax(1))).sum(1, keepdim=True)
    mask = y[:, :6].sum(1, keepdim=True)
    return hard + 0.19 * (t * t) * (kl * mask).sum() / mask.sum().clamp_min(1)


@torch.inference_mode()
def streamed(net, root, m, k, v, features, dev):
    # The teacher's first two convolutions are pointwise. After projection,
    # retain just 32 channels per cell. Do not tile spatial gates or norms in
    # training mode. This avoids a 625 MiB full image staging tensor for Large.
    if net.training or m not in SIZES:
        raise ValueError("stream only an evaluation teacher")
    first = net.stem(tensor(features[None].transpose(0, 2, 3, 1), dev))
    stripes = []
    for i in range(0, R, 20):
        x = get_extra(root, k, v, m, i, 0, 20, R)
        stripes.append(net.extra.encode(tensor(x[None], dev)))
        del x
    z = net.extra.join(first, torch.cat(stripes, dim=2))
    result = net.predict(z)[0][0].cpu().numpy()
    if result.shape != (6, R, R) or not np.isfinite(result).all():
        raise ValueError("invalid streamed teacher output")
    return result


@torch.inference_mode()
def infer(net, root, m, k, v, features, dev):
    if m in ("base", "large"):
        return streamed(net, root, m, k, v, features, dev)
    # A 28-cell overlap exceeds the receptive-field radius. Vertical
    # boundaries align with the strided feature lattice.
    parts = []
    step = 50 if m in SIZES else R
    for i in range(0, R, step):
        a, b = max(0, i - 28), min(R, i + step + 28)
        x = tensor(features[None, :, a:b].transpose(0, 2, 3, 1), dev)
        aux = get_extra(root, k, v, m, a, 0, b - a, R)
        extra = tensor(aux[None], dev) if aux is not None else None
        out = net(x, extra)[0]
        parts.append(out[0, :, i - a : i + step - a].cpu().numpy().copy())
        del x, extra, aux, out
    result = np.concatenate(parts, axis=1)
    if result.shape != (6, R, R) or not np.isfinite(result).all():
        raise ValueError("invalid teacher output")
    return result


def evaluate(net, root, m, data, dev):
    net.eval()
    results = {}
    clean = []
    for i, view in enumerate(VIEW):
        cm = np.zeros((6, 6), np.int64)
        for k in CALIBRATION:
            inputs, truth, _ = data[k]
            z = infer(net, root, m, k, i, inputs[i], dev)
            valid = truth[:6].any(0)
            y = truth[:6].argmax(0)[valid]
            q = z.transpose(1, 2, 0)[valid]
            cm += confusion(y, q.argmax(1))
            if i == 0:
                clean.append((q, y))
        results[view] = stats(cm)
    return (
        float(np.mean([v["miou"] for v in results.values()])),
        results,
        [np.concatenate(z) for z in zip(*clean, strict=True)],
    )


def soft_labels(a, net, data, dev, meta):
    files = {}
    for i, k in enumerate(FIT, 1):
        x = data[k][0]
        result = np.stack([infer(net, a.storage, a.mode, k, v, x[v], dev) for v in range(3)])
        out = a.storage / "tokens" / a.mode / (k + "-soft.npy")
        np.save(
            out,
            (result / meta["calibration"]["temperature"]).astype(np.float16),
            allow_pickle=False,
        )
        files[k] = digest(out)
        print("soft", a.mode, i, used_mib(dev), flush=True)
    rec = dict(teacher=digest(FOLDER / a.mode / "model.json"), files=files)
    (OUT / (a.mode + "-soft.json")).write_text(dumps(rec) + "\n")


def fit(a):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    mode = a.mode
    run = FOLDER / mode
    run.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    device = setup(a.device, memory_gib=a.memory_gib, threads=1)
    data, count, notes, targets = dataset(a.storage, mode, a.teacher)
    net = Broad(mode, warm=True).to(device, memory_format=torch.channels_last)
    base = [p for k, p in net.named_parameters() if not k.startswith("extra.")]
    groups = [dict(params=base, lr=0.0009)]
    if net.extra is not None:
        groups.append(dict(params=net.extra.parameters(), lr=0.0035))
    opt = torch.optim.AdamW(groups, weight_decay=0.011)
    cadence = torch.optim.lr_scheduler.OneCycleLR(
        opt, [g["lr"] for g in groups], epochs=a.epochs, steps_per_epoch=STEPS, pct_start=0.12
    )
    w = weights(count[:6], device)
    best = -1
    history = []
    start = perf_counter()
    for e in range(a.epochs):
        net.train()
        terms = []
        for x, extra, truth, soft in batches(a.storage, data, targets, rng, mode, device):
            opt.zero_grad(set_to_none=True)
            value = objective(net(x, extra), truth, w, soft)
            value.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.5)
            opt.step()
            cadence.step()
            terms.append(value.detach())
        mean = float(torch.stack(terms).mean().item())
        if not np.isfinite(mean):
            raise ValueError("nonfinite training loss")
        if device == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()
        score, report, samples = evaluate(net, a.storage, mode, data, device)
        entry = dict(
            epoch=e + 1,
            loss=mean,
            mean=score,
            miou={v: r["miou"] for v, r in report.items()},
            road=report["clean"]["iou"][4],
            field=report["clean"]["iou"][5],
            driver_mib=used_mib(device),
        )
        history.append(entry)
        if score > best:
            selected = e + 1
            best = score
            calibration = fit_temperature(*samples)
            quality = report
            state = {k: v.detach().cpu().contiguous().clone() for k, v in net.state_dict().items()}
        print(
            mode,
            device,
            e + 1,
            round(mean, 4),
            round(score, 4),
            round(entry["road"], 4),
            round(entry["field"], 4),
            entry["driver_mib"],
            flush=True,
        )
        if device == "mps":
            torch.mps.empty_cache()
    elapsed = perf_counter() - start
    file = run / "model.safetensors"
    save_file(state, str(file))
    record = dict(
        mode=mode,
        seed=SEED,
        fit=list(FIT),
        dev=list(CALIBRATION),
        views=VIEW,
        inputs=digest(DEST / "train-features.json"),
        init=digest(BASE / "model.safetensors"),
        teacher=digest(FOLDER / a.teacher / "model.json") if targets else None,
        teacher_size=a.teacher if targets else None,
        counts=count[:6].tolist(),
        epoch=selected,
        epochs=a.epochs,
        calibration=calibration,
        dev_scores=quality,
        dev_mean=best,
        weights_sha256=digest(file),
        parameters=sum(x.numel() for x in net.parameters()),
        schedule=dict(batch=BATCH, crop=CROP, steps=STEPS, flips=True, rotate=True),
        selection="Mean six-class mIoU over clean, dim and bright development captures. Calibrate temperature on the clean development split only.",
        branch="The teacher reads four frozen Depth Anything V2 taps and the 44 regular survey channels. The student does not need any teacher features at inference."
        if mode in SIZES
        else "The compact model consumes 44 calibrated survey channels. Patch models also read the RGB mosaic.",
    )
    if notes:
        record["descriptors"] = next(iter(notes.values()))["spec"]
    (run / "model.json").write_text(dumps(record) + "\n")
    (OUT / (mode + "-training.json")).write_text(
        dumps(
            dict(
                model=record,
                device=device,
                history=history,
                seconds=round(elapsed, 4),
                descriptors=notes,
            )
        )
        + "\n"
    )
    del opt, cadence, groups
    gc.collect()
    net.load_state_dict(state)
    net.eval()
    print(mode, "selected", selected, round(best, 4), round(elapsed, 3), flush=True)
    if mode in SIZES:
        soft_labels(a, net, data, device, record)
    else:
        export(mode, data, record, a.storage)


def export(mode, data, meta, storage):
    import onnxruntime as ort

    if mode not in STUDENTS:
        raise ValueError("only export the compact arm")
    folder = FOLDER / mode
    net = Broad(mode)
    net.load_state_dict(load_file(folder / "model.safetensors"))
    model = Combined(net, meta["calibration"]["temperature"]).eval()
    x = torch.zeros(1, WIDTH, R, R)
    args = (x, torch.zeros(1, 3, 10 * R, 10 * R)) if mode in VISUAL else (x,)
    names = ["features", "rgb"] if mode in VISUAL else ["features"]
    file = folder / "prob.onnx"
    torch.onnx.export(
        model,
        args,
        str(file),
        input_names=names,
        output_names=["classes", "types"],
        dynamo=False,
        opset_version=17,
    )
    config = ort.SessionOptions()
    config.intra_op_num_threads = config.inter_op_num_threads = 1
    session = ort.InferenceSession(str(file), config, providers=["CPUExecutionProvider"])
    error = 0.0
    decisions = 0
    for k in CALIBRATION:
        for v in range(len(VIEW)):
            x = np.ascontiguousarray(data[k][0][v : v + 1], np.float32)
            rgb = get_extra(storage, k, v, mode)
            pack = dict(features=x)
            if rgb is not None:
                pack["rgb"] = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])
            outputs = session.run(None, pack)
            with torch.inference_mode():
                native = model(*(torch.from_numpy(i) for i in pack.values()))
            for p, q in zip(outputs, native, strict=True):
                error = max(error, float(np.max(abs(p - q.numpy()))))
            decisions += int(np.sum(outputs[0].argmax(1) != native[0].numpy().argmax(1)))
    if error > 1e-4 or decisions > 15:
        raise ValueError(f"unmatched export {error} {decisions}")
    doc = dict(
        model=digest(folder / "model.json"),
        specialist=digest(BASIN / "water.safetensors"),
        inputs=names,
        onnx_sha256=digest(file),
        bytes=file.stat().st_size,
        parameters=sum(p.numel() for p in model.parameters()),
        max_error=error,
        changed=decisions,
        cells=3 * 3 * R**2,
    )
    (folder / "export.json").write_text(dumps(doc) + "\n")
    print(mode, doc["bytes"], error, decisions, flush=True)


def check(a):
    m = a.mode
    meta = read(FOLDER / m / "model.json")
    r = read(OUT / (m + "-training.json"))
    selected = max(r["history"], key=lambda v: v["mean"])
    if (
        meta != r["model"]
        or meta["mode"] != m
        or meta["fit"] != list(FIT)
        or meta["dev"] != list(CALIBRATION)
        or meta["inputs"] != digest(DEST / "train-features.json")
        or meta["init"] != digest(BASE / "model.safetensors")
        or meta["epoch"] != selected["epoch"]
        or meta["dev_mean"] != selected["mean"]
        or meta["weights_sha256"] != digest(FOLDER / m / "model.safetensors")
        or len(r["history"]) != meta["epochs"]
        or (m in SOFT and meta["teacher"] != digest(FOLDER / meta["teacher_size"] / "model.json"))
    ):
        raise ValueError("invalid training record")
    if m in STUDENTS:
        export_info = read(FOLDER / m / "export.json")
        if (
            export_info["onnx_sha256"] != digest(FOLDER / m / "prob.onnx")
            or export_info["model"] != digest(FOLDER / m / "model.json")
            or export_info["specialist"] != digest(BASIN / "water.safetensors")
        ):
            raise ValueError("changed student export")
    else:
        soft = read(OUT / (m + "-soft.json"))
        if set(soft["files"]) != set(FIT) or soft["teacher"] != digest(FOLDER / m / "model.json"):
            raise ValueError("unexpected distillation split")
    print(m, meta["epoch"], meta["dev_mean"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage", type=Path, default=ROOT / "runs")
    p.add_argument("--mode", choices=(*SIZES, *STUDENTS), required=True)
    p.add_argument("--teacher", choices=SIZES, default="small")
    p.add_argument("--device", default="auto")
    p.add_argument("--memory-gib", type=float, default=2.3)
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if not a.check:
        fit(a)
    check(a)
