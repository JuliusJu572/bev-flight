"""Water specialists for a frozen 44-channel survey model.

A large footprint can otherwise account for most positive pixels. Draw a
body before choosing a cell, rather than drawing proportionally to area.
Only the 16 fit tiles can supply gradient updates. Epoch and temperature
selection see three calibration tiles. This follow-up was motivated by
review of the original held-out results and must be called development.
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
    OUTPUT,
    ROOT,
    TILES,
    TYPES,
    VIEW,
    WIDTH,
    digest,
    read,
)
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from train_alignment import Hierarchy
from train_chart import stats

from bevflight.report import dumps
from bevflight.vision.runtime import setup, used_mib
from bevflight.vision.urban_model import Gate, conv

BATCH = 8
SIZE = 64
STEPS = 36
SEED = 618031
PARENT = OUTPUT / "joint"
ARMS = ("pixels", "objects", "context")
PREDICTORS = WIDTH - CHANNELS


def components(labels, code, mode):
    import cv2

    if not np.any(labels == code):
        return []
    if mode == "pixels":
        return [np.argwhere(labels == code)]
    count, index = cv2.connectedComponents((labels == code).astype(np.uint8), connectivity=8)
    return [np.argwhere(index == i) for i in range(1, count)]


def load(cache, mode):
    card = read(DEST / "train-features.json")
    rows = {}
    parts = [[], [], []]
    if set(card["inputs"]) != set(TILES) or set(FIT) & set(CALIBRATION):
        raise ValueError("different supervision")
    for k in TILES:
        path = cache / "train" / (k + ".npz")
        if digest(path) != card["inputs"][k]["file"]:
            raise ValueError("training data changed")
        with np.load(path, allow_pickle=False) as f:
            x = f["x"] if mode == "context" or k in CALIBRATION else f["x"][:1, CHANNELS:]
            sub, y = f["sub"], f["y"]
        if not np.array_equal(y == 3, sub > 0) or np.any(sub > 3):
            raise ValueError("wrong parent label")
        valid = (y != 255)[None]
        hot = (sub[None] == np.arange(4)[:, None, None]) & valid
        rows[k] = x, hot
        if k in FIT:
            for i in range(3):
                parts[i].extend((k, value) for value in components(sub, i + 1, mode))
    if not all(parts):
        raise ValueError("at least one water body of each type is needed")
    return rows, parts


def batches(mode, data, rng, dev):
    rows, parts = data
    channels = WIDTH if mode == "context" else PREDICTORS
    limits = [
        np.cumsum([len(vals) if mode == "pixels" else 1 for k, vals in group]) for group in parts
    ]
    for step in range(STEPS):
        a = np.empty((BATCH, channels, SIZE, SIZE), np.float32)
        b = np.empty((BATCH, 4, SIZE, SIZE), np.float32)
        for i in range(BATCH):
            # Three uniform spatial crops and a rotation through five type-centred crops.
            if i < 3:
                k = FIT[rng.integers(len(FIT))]
                y, x = rng.integers(0, 201 - SIZE, size=2)
            else:
                kind = (step + i) % 3
                sizes = limits[kind]
                group = np.searchsorted(sizes, rng.integers(sizes[-1]), side="right")
                k, q = parts[kind][group]
                y, x = np.clip(
                    q[rng.integers(len(q))] - rng.integers(8, SIZE - 8, size=2), 0, 200 - SIZE
                )
            if k not in FIT:
                raise ValueError("validation patch in training")
            feat, hot = rows[k]
            v = rng.choice(3, p=[0.5, 0.25, 0.25]) if mode == "context" else 0
            r = rng.integers(4)
            d = rng.choice((-1, 1))
            for dest, raw in ((a, feat[v]), (b, hot)):
                patch = raw[:, y : y + SIZE, x : x + SIZE]
                dest[i] = np.rot90(patch, r, axes=(1, 2))[:, :, ::d]
            if mode == "context" and rng.random() < 0.33:
                a[i, :CHANNELS] = 0
        yield [torch.from_numpy(x).to(dev, memory_format=torch.channels_last) for x in (a, b)]


class Shore(nn.Module):
    """A direct per-cell survey path plus a learned gate on adjacent context."""

    def __init__(self, mode):
        super().__init__()
        self.context = mode == "context"
        self.local = nn.Sequential(nn.Conv2d(7, 16, 1, bias=False), nn.BatchNorm2d(16), nn.SiLU())
        self.gis = nn.Sequential(conv(16, 16), Gate(16), Gate(16, 2))
        if self.context:
            self.colour = nn.Sequential(
                nn.Conv2d(CHANNELS, 16, 1, bias=False), nn.BatchNorm2d(16), nn.SiLU(), Gate(16)
            )
            self.mix = nn.Conv2d(32, 16, 1)
        self.skip = nn.Conv2d(7, 4, 1)
        self.predict = nn.Sequential(nn.Conv2d(32, 16, 1), nn.SiLU(), nn.Conv2d(16, 4, 1))

    def forward(self, x):
        cover = x[:, -7:]
        fine = self.local(cover)
        wide = self.gis(fine)
        if self.context:
            colour = self.colour(x[:, :CHANNELS])
            alpha = torch.sigmoid(self.mix(torch.cat((colour, wide), dim=1)))
            wide = wide + alpha * colour
        return self.skip(cover) + self.predict(torch.cat((fine, wide), dim=1))


def objective(logit, truth, w):
    weighted = truth * w
    ce = -(weighted * logit.log_softmax(1)).sum() / weighted.sum().clamp_min(1)
    axes = (0, 2, 3)
    p = logit.softmax(1) * truth.sum(1, keepdim=True)
    dice = (2 * (p * truth).sum(axes) + 1) / ((p + truth).sum(axes) + 1)
    return ce + 0.52 * (1 - dice[1:].mean())


def scores(logits, y):
    k = 4
    pred = logits.argmax(1)
    matrix = np.bincount(k * y.astype(int) + pred, minlength=k * k).reshape(k, k)
    return stats(matrix)


@torch.no_grad()
def validate(net, data, device):
    rows, _ = data
    result = []
    net.eval()
    for k in CALIBRATION:
        x, labels = rows[k]
        visible = labels.any(0)
        for i in range(len(VIEW) if net.context else 1):
            ready = x[i : i + 1] if net.context else x[i : i + 1, CHANNELS:]
            sample = torch.from_numpy(ready).to(
                device, torch.float32, memory_format=torch.channels_last
            )
            output = net(sample)[0].permute(1, 2, 0).cpu().numpy()
            result.append((output[visible], labels.argmax(0)[visible]))
    z, y = [np.concatenate(a) for a in zip(*result, strict=True)]
    if not np.isfinite(z).all():
        raise ValueError("invalid dev logits")
    return scores(z, y), z, y


def calibrate(z, y):
    # Bounded scalar temperature chosen by calibration NLL in float64.
    shifted = z.astype(float) - z.max(1, keepdims=True)
    values = np.geomspace(0.45, 3.5, 45)

    def nll(t):
        x = shifted / t
        return float(np.mean(np.log(np.exp(x).sum(1)) - x[np.arange(len(y)), y]))

    loss = [nll(t) for t in values]
    i = int(np.argmin(loss))
    return dict(temperature=float(values[i]), raw=nll(1.0), nll=loss[i])


class ShoreForecast(nn.Module):
    def __init__(self, mode, state, temperature):
        super().__init__()
        self.land = Hierarchy("joint")
        self.wet = Shore(mode)
        self.wet.load_state_dict(state)
        parent = read(PARENT / "model.json")
        if digest(PARENT / "model.safetensors") != parent["weights_sha256"]:
            raise ValueError("warm start mismatch")
        self.land.load_state_dict(load_file(PARENT / "model.safetensors"))
        self.land_t = parent["calibration"][0]["temperature"]
        self.wet_t = temperature

    def forward(self, x):
        main = self.land(x)[0]
        unscaled = self.wet(x if self.wet.context else x[:, CHANNELS:])
        water = F.softmax(unscaled / self.wet_t, dim=1)
        # The broad model ranks land classes. All mass reserved for water is
        # shared exactly between the three types from the specialist.
        land = (
            F.softmax(torch.cat((main[:, :3], main[:, 4:]), 1) / self.land_t, dim=1) * water[:, :1]
        )
        typed = water[:, 1:]
        return torch.cat((land[:, :3], typed.sum(1, keepdim=True), land[:, 3:]), 1), typed


def export(folder, mode, state, t, data):
    import onnxruntime as ort

    net = ShoreForecast(mode, state, t).eval()
    path = folder / "prob.onnx"
    ckpt = folder / "water.safetensors"
    save_file(state, ckpt)
    sample = torch.from_numpy(data[0][CALIBRATION[0]][0][:1]).float()
    torch.onnx.export(
        net,
        sample,
        str(path),
        input_names=["features"],
        output_names=["prob", "typed"],
        opset_version=17,
        dynamo=False,
    )
    op = ort.SessionOptions()
    op.intra_op_num_threads = op.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), op, providers=["CPUExecutionProvider"])
    err = np.zeros(2)
    flips = np.zeros(2, np.int64)
    with torch.inference_mode():
        for k in CALIBRATION:
            x = data[0][k][0].astype(np.float32)
            for view in x:
                output = session.run(None, {"features": view[None]})
                for i, (a, b) in enumerate(
                    zip(net(torch.from_numpy(view[None])), output, strict=True)
                ):
                    err[i] = max(err[i], float(np.abs(a.numpy() - b).max()))
                    flips[i] += np.count_nonzero(a.numpy().argmax(1) != b.argmax(1))
    if err.max() > 1e-4 or flips[0] > 10:
        raise ValueError("runtime changed the forecast")
    import onnx

    model = onnx.load(path)
    return dict(
        onnx_sha256=digest(path),
        onnx_bytes=path.stat().st_size,
        weights_sha256=digest(ckpt),
        parent=digest(PARENT / "model.safetensors"),
        parameters=sum(t.numel() for t in net.wet.parameters()),
        graph_elements=sum(int(np.prod(t.dims)) for t in model.graph.initializer),
        max_error=err.tolist(),
        flips=flips.tolist(),
    )


def fit(a, mode):
    tic = perf_counter()
    device = setup(a.device, memory_gib=a.memory_gib, threads=1)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    data = load(a.cache, mode)
    rows, groups = data
    # Cap relative weights, since crop selection has already oversampled pools.
    count = np.sum([rows[k][1].sum((1, 2)) for k in FIT], axis=0)
    ratio = np.minimum(2.35, (count[0] / count) ** 0.20)
    w = torch.tensor(ratio, dtype=torch.float32, device=device)[None, :, None, None]
    model = Shore(mode).to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.01)
    plan = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.004, epochs=a.epochs, steps_per_epoch=STEPS, pct_start=0.15
    )
    best = -np.inf
    history = []
    snapshots = None
    for epoch in range(1, a.epochs + 1):
        model.train()
        losses = []
        for x, y in batches(mode, data, rng, device):
            opt.zero_grad(set_to_none=True)
            loss = objective(model(x), y, w)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3)
            opt.step()
            plan.step()
            losses.append(loss.detach())
        mean = float(torch.stack(losses).mean().item())
        quality, z, y = validate(model, data, device)
        score = float(np.mean(quality["iou"][1:]))
        used = used_mib(device)
        if not np.isfinite(mean) or not np.isfinite(score):
            raise ValueError("diverged")
        if score > best:
            best = score
            snapshots = (
                {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()},
                epoch,
                z,
                y,
            )
        history.append(dict(epoch=epoch, quality=quality, loss=mean, score=score, driver_mib=used))
        print(
            mode,
            device,
            epoch,
            round(mean, 5),
            [round(i, 4) for i in quality["iou"][1:]],
            used,
            flush=True,
        )
    state, epoch, z, y = snapshots
    temperature = calibrate(z, y)
    folder = OUTPUT / mode
    folder.mkdir(parents=True, exist_ok=True)
    extra = export(folder, mode, state, temperature["temperature"], data)
    model_card = dict(
        mode=mode,
        fit=list(FIT),
        dev=list(CALIBRATION),
        views=list(VIEW),
        seed=SEED,
        sample_groups=list(map(len, groups)),
        labels=["land", *TYPES],
        counts=count.tolist(),
        calibration=temperature,
        epoch=epoch,
        **extra,
        selection="Mean river, lake and pool IoU against all observed dev cells, including land false positives. Context uses all three exposures.",
        sampling="Rotate evenly through the three water types. Pixels draws uniformly over all class cells. Objects and context select a within-tile component uniformly, then select a cell. Three uniform and five targeted crops per step.",
        caveat="Development follow-up after examining the earlier 55-tile results. The supervised sources may share geographic provenance.",
    )
    report = dict(
        model=model_card,
        batch=BATCH,
        crop=SIZE,
        steps=STEPS,
        epochs=a.epochs,
        training=digest(DEST / "train-features.json"),
        history=history,
        device=device,
        driver_sample_max_mib=max(r["driver_mib"] for r in history),
        elapsed_s=round(perf_counter() - tic, 3),
    )
    (folder / "model.json").write_text(dumps(model_card) + "\n")
    (DEST / (mode + "-training.json")).write_text(dumps(report) + "\n")
    print(mode, epoch, extra["onnx_bytes"], extra["parameters"], best, flush=True)


def check(mode):
    report = read(DEST / (mode + "-training.json"))
    folder = OUTPUT / mode
    meta = read(folder / "model.json")
    if (
        report["model"] != meta
        or meta["onnx_sha256"] != digest(folder / "prob.onnx")
        or meta["weights_sha256"] != digest(folder / "water.safetensors")
        or meta["parent"] != digest(PARENT / "model.safetensors")
        or meta["epoch"] != max(report["history"], key=lambda x: x["score"])["epoch"]
        or meta["fit"] != list(FIT)
        or meta["dev"] != list(CALIBRATION)
        or report["training"] != digest(DEST / "train-features.json")
    ):
        raise ValueError("check failed for " + mode)
    print(
        mode,
        meta["sample_groups"],
        meta["epoch"],
        meta["parameters"],
        report["driver_sample_max_mib"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=ROOT / "runs/alignment")
    p.add_argument("--device", default="auto")
    p.add_argument("--memory-gib", type=float, default=2.3)
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--mode", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    for mode in a.mode:
        if a.check:
            check(mode)
        else:
            fit(a, mode)
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
