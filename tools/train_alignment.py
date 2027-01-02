"""Train a small aligned six-class map with a conditional water-type head.

Three arms see identical splits, label masks, crops, exposure variants and
class sampling. The patrol and joint arms initialise the same 37 input
channels from the earlier independent survey network and add three logits.
The canton-only control has no images and starts from scratch.
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from fused_maps import (
    CALIBRATION,
    CHANNELS,
    DEST,
    FIT,
    KIT,
    MODES,
    OUTPUT,
    ROOT,
    TILES,
    VIEW,
    WIDTH,
    design,
    digest,
    read,
)
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from train_chart import confusion, stats
from train_sweep import SurveyNet, loss, supervision

from bevflight.report import dumps
from bevflight.vision.runtime import setup, used_mib

SEED = 930182
SIDE = 200
BATCH = 8
PATCH = 72
REPEATS = 16
PARENT = KIT / "sweeps/relief"
SLICE = {"patrol": slice(0, CHANNELS), "canton": slice(CHANNELS, WIDTH), "joint": slice(0, WIDTH)}
N = 6
TYPED = 3


def channels(mode):
    s = SLICE[mode]
    return s.stop - s.start


class Hierarchy(SurveyNet):
    def __init__(self, mode):
        super().__init__(channels(mode))
        self.water = nn.Sequential(nn.Conv2d(64, 24, 1), nn.SiLU(), nn.Conv2d(24, TYPED, 1))

    def forward(self, x):
        x = self.stem(x)
        fine = self.fine(x)
        wide = F.interpolate(self.wide(fine), scale_factor=2, mode="bilinear", align_corners=False)
        z = self.merge(torch.cat([fine, wide], dim=1))
        full = torch.cat([x, z], dim=1)
        return self.semantic(full), self.proximity(z), self.water(full)


def initialise(net, mode):
    if mode == "canton":
        return None
    path = PARENT / "model.safetensors"
    parent = read(PARENT / "model.json")
    if (
        digest(path) != parent["sha256"]
        or set(parent["train"]) != set(FIT)
        or set(parent["dev"]) != set(CALIBRATION)
    ):
        raise ValueError("incompatible warm start")
    base = load_file(path)
    if mode == "joint":
        base["stem.0.weight"] = F.pad(base["stem.0.weight"], (0, 0, 0, 0, 0, WIDTH - CHANNELS))
    state = net.state_dict()
    if any(not k.startswith("water.") for k in set(state) - set(base)):
        raise ValueError("missing trunk weights")
    state.update(base)
    net.load_state_dict(state)
    return digest(path)


def load_inputs(folder):
    manifest = read(DEST / "train-features.json")
    if (
        len(FIT) != 16
        or len(CALIBRATION) != 3
        or set(FIT) & set(CALIBRATION)
        or set(manifest["inputs"]) != set(TILES)
    ):
        raise ValueError("training region changed")
    data = {}
    count = np.zeros(N + TYPED, np.int64)
    for key in TILES:
        path = folder / (key + ".npz")
        row = manifest["inputs"][key]
        if digest(path) != row["file"]:
            raise ValueError("unexpected cache")
        with np.load(path, allow_pickle=False) as sample:
            x, y, seen, sub = (sample[k] for k in ("x", "y", "seen", "sub"))
        if (
            x.shape != (len(VIEW), WIDTH, SIDE, SIDE)
            or x.dtype != np.float16
            or not np.isfinite(x).all()
            or not np.array_equal(y != 255, seen)
            or np.any((sub > 0) & (y != 3))
            or not np.array_equal(np.bincount(y[seen], minlength=N), row["counts"])
        ):
            raise ValueError("invalid survey tensor")
        labels = np.concatenate([supervision(y), np.stack([sub == i + 1 for i in range(TYPED)])])
        groups = [np.argwhere(m) for m in [*labels[:N], *labels[-TYPED:]]]
        if key in FIT:
            count += np.asarray(list(map(len, groups)))
        data[key] = (x, labels, [p for p in groups if len(p)])
    if min(count) <= 0:
        raise ValueError("a class is absent")
    return data, count


def batches(data, mode, rng, dev):
    keys = np.repeat(FIT, REPEATS)
    rng.shuffle(keys)
    for start in range(0, len(keys), BATCH):
        x = np.empty((BATCH, channels(mode), PATCH, PATCH), np.float32)
        truth = np.empty((BATCH, N + 3 + TYPED, PATCH, PATCH), np.float32)
        for j, key in enumerate(keys[start : start + BATCH]):
            views, labels, groups = data[key]
            if j % 2 or j == 2:
                q = groups[rng.integers(len(groups))]
                focus = q[rng.integers(len(q))]
                r, c = np.clip(
                    focus - rng.integers(PATCH // 4, 3 * PATCH // 4, size=2), 0, SIDE - PATCH
                )
            else:
                r, c = rng.integers(0, SIDE - PATCH + 1, size=2)
            variant = rng.choice(3, p=[0.5, 0.25, 0.25])
            angle, sign = rng.integers(4), rng.choice((-1, 1))

            def apply(t, r=r, c=c, angle=angle, sign=sign):
                return np.rot90(t[:, r : r + PATCH, c : c + PATCH], angle, axes=(1, 2))[
                    :, :, ::sign
                ]

            x[j] = apply(views[variant, SLICE[mode]])
            truth[j] = apply(labels)
        yield [torch.from_numpy(x).to(dev, memory_format=torch.channels_last) for x in (x, truth)]


def weights(counts, dev):
    w = np.minimum(3.0, np.sqrt(counts.mean() / counts.clip(1)))
    return torch.tensor(w, dtype=torch.float32, device=dev)[None, :, None, None]


def objective(out, truth, primary, subtype):
    core = loss(out[:2], truth[:, : N + 3], primary)
    w = truth[:, -TYPED:] * subtype
    ce = -(w * out[2].log_softmax(dim=1)).sum() / w.sum().clamp_min(1.0)
    return core + 0.16 * ce


@torch.no_grad()
def validate(net, data, mode, dev):
    net.eval()
    rows = {}
    samples = [([], []), ([], [])]
    for i, view in enumerate(VIEW):
        cm = np.zeros((N, N), np.int64)
        sub = np.zeros((TYPED, TYPED), np.int64)
        for k in CALIBRATION:
            views, targets, _ = data[k]
            x = torch.from_numpy(views[i : i + 1, SLICE[mode]]).to(
                dev, torch.float32, memory_format=torch.channels_last
            )
            z, _, w = net(x)
            for n, cls in enumerate((targets[:N], targets[-TYPED:])):
                visible = cls.any(axis=0)
                y = cls.argmax(0)[visible]
                logits = (z if n == 0 else w)[0].permute(1, 2, 0).cpu().numpy()[visible]
                if not np.isfinite(logits).all():
                    raise ValueError("nonfinite output")
                pred = logits.argmax(1)
                if n == 0:
                    cm += confusion(y, pred)
                else:
                    sub += np.bincount(y * TYPED + pred, minlength=TYPED**2).reshape(TYPED, TYPED)
                if i == 0:
                    samples[n][0].append(logits)
                    samples[n][1].append(y)
        rows[view] = dict(main=stats(cm), on_water=stats(sub))
    value = float(
        np.mean([0.90 * r["main"]["miou"] + 0.10 * r["on_water"]["miou"] for r in rows.values()])
    )
    return value, rows, [(np.concatenate(x), np.concatenate(y)) for x, y in samples]


def fit_temperature(z, y):
    loss = F.cross_entropy
    z, y = torch.from_numpy(z), torch.from_numpy(y).long()
    grid = np.geomspace(0.3, 4.0, 65)
    values = [loss(z / float(t), y).item() for t in grid]
    i = int(np.argmin(values))
    return dict(temperature=float(grid[i]), nll=values[i], raw=loss(z, y).item())


class Export(nn.Module):
    def __init__(self, net, temp):
        super().__init__()
        self.net = net
        self.temp = [q["temperature"] for q in temp]

    def forward(self, x):
        s, _, w = self.net(x)
        p = torch.softmax(s / self.temp[0], dim=1)
        # Typed water mass can never exceed the broad-water mass.
        return p, p[:, 3:4] * torch.softmax(w / self.temp[1], dim=1)


def export(mode, state, temp, out, data):
    import onnxruntime as ort

    net = Hierarchy(mode)
    net.load_state_dict(state)
    primary = Export(net, temp).eval()
    out.mkdir(exist_ok=True, parents=True)
    path = out / "prob.onnx"
    ckpt = out / "model.safetensors"
    save_file(state, ckpt)
    samples = [
        torch.from_numpy(data[k][0][i : i + 1, SLICE[mode]]).float()
        for k in CALIBRATION
        for i in range(len(VIEW))
    ]
    torch.onnx.export(
        primary,
        samples[0],
        str(path),
        input_names=["features"],
        output_names=["prob", "typed"],
        opset_version=17,
        dynamo=False,
    )
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = settings.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), settings, providers=["CPUExecutionProvider"])
    errors = [0.0, 0.0]
    flips = [0, 0]
    with torch.inference_mode():
        for x in samples:
            pred = session.run(None, {"features": x.numpy()})
            for i, (python, onnx) in enumerate(zip(primary(x), pred, strict=True)):
                y = python.numpy()
                errors[i] = max(errors[i], float(abs(onnx - y).max()))
                flips[i] += int(np.count_nonzero(y.argmax(1) != onnx.argmax(1)))
            if not np.allclose(pred[0][:, 3], pred[1].sum(1), atol=3e-6, rtol=0):
                raise ValueError("inconsistent hierarchy")
    if max(errors) > 1.0e-4 or flips[0] > 10:
        raise ValueError("ONNX precision regression")
    return dict(
        weights_sha256=digest(ckpt),
        onnx_sha256=digest(path),
        onnx_bytes=path.stat().st_size,
        parameters=sum(p.numel() for p in net.parameters()),
        draws=len(samples),
        max_error=errors,
        flips=flips,
    )


def fit(a, mode, inputs):
    data, count = inputs
    start = perf_counter()
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    dev = setup(a.device, memory_gib=a.memory_gib, threads=1)
    net = Hierarchy(mode)
    init = initialise(net, mode)
    net.to(dev, memory_format=torch.channels_last)
    primary, sub = weights(count[:N], dev), weights(count[N:], dev)
    lr = 0.003 if mode == "canton" else 0.0018
    optim = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.012)
    cadence = torch.optim.lr_scheduler.OneCycleLR(
        optim, lr, epochs=a.epochs, steps_per_epoch=len(FIT) * REPEATS // BATCH, pct_start=0.14
    )
    best = -np.inf
    history = []
    for epoch in range(a.epochs):
        net.train()
        terms = []
        for x, target in batches(data, mode, rng, dev):
            optim.zero_grad(set_to_none=True)
            current = objective(net(x), target, primary, sub)
            current.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            optim.step()
            cadence.step()
            terms.append(current.detach())
        mean = float(torch.stack(terms).mean().item())
        if not np.isfinite(mean):
            raise ValueError("diverged")
        score, quality, samples = validate(net, data, mode, dev)
        if score > best:
            best, choice = score, epoch + 1
            evaluation = quality
            temperature = [fit_temperature(x, y) for x, y in samples]
            state = {k: v.detach().cpu().contiguous().clone() for k, v in net.state_dict().items()}
        progress = dict(
            epoch=epoch + 1,
            loss=mean,
            score=score,
            miou={k: r["main"]["miou"] for k, r in quality.items()},
            on_water={k: r["on_water"]["miou"] for k, r in quality.items()},
            driver_mib=used_mib(dev),
        )
        history.append(progress)
        print(
            mode,
            dev,
            epoch + 1,
            round(mean, 4),
            round(score, 4),
            [round(v, 4) for v in progress["miou"].values()],
            progress["driver_mib"],
            flush=True,
        )
    export_info = export(mode, state, temperature, a.out / mode, data)
    model = dict(
        mode=mode,
        design=design(),
        channels=channels(mode),
        seed=SEED,
        init=init,
        count=count.tolist(),
        selection="0.9 six-class mIoU + 0.1 conditional water-type mIoU averaged over exposure views",
        calibration=temperature,
        epoch=choice,
        dev_score=evaluation,
        **export_info,
    )
    (a.out / mode / "model.json").write_text(dumps(model) + "\n")
    report = dict(
        model=model,
        features_sha256=digest(DEST / "train-features.json"),
        epochs=a.epochs,
        history=history,
        device=dev,
        batch=BATCH,
        draws_per_epoch=len(FIT) * REPEATS,
        driver_sample_max_mib=max(r["driver_mib"] for r in history),
        elapsed_s=round(perf_counter() - start, 3),
    )
    if a.out == OUTPUT:
        (DEST / (mode + "-training.json")).write_text(dumps(report) + "\n")
    print(mode, "export", export_info, flush=True)


def check(mode, out):
    path = out / mode
    model = read(path / "model.json")
    info = read(DEST / (mode + "-training.json"))
    if (
        info["model"] != model
        or model["onnx_sha256"] != digest(path / "prob.onnx")
        or model["weights_sha256"] != digest(path / "model.safetensors")
        or info["features_sha256"] != digest(DEST / "train-features.json")
        or max(info["history"], key=lambda r: r["score"])["epoch"] != model["epoch"]
    ):
        raise ValueError("training mismatch")
    print(
        mode,
        info["device"],
        info["epochs"],
        model["epoch"],
        model["parameters"],
        model["onnx_bytes"],
        info["driver_sample_max_mib"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=ROOT / "runs/alignment")
    p.add_argument("--out", type=Path, default=OUTPUT)
    p.add_argument("--device", default="auto")
    p.add_argument("--memory-gib", type=float, default=3.0)
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--mode", choices=MODES, nargs="+", default=MODES)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.check:
        for mode in a.mode:
            check(mode, a.out)
        return
    inputs = load_inputs(a.cache / "train")
    for mode in a.mode:
        fit(a, mode, inputs)
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
