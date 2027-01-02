"""Fit a decoder to frozen aerial RGB tokens, then rasterise soft class priors.

The training phase never opens a validation geography from the flight studies.
Keep score() separate: only it can compare a completed chart with survey labels.
Used off-board, without exposing image embeddings to the online planner.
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
import torch.nn as nn
import torch.nn.functional as F
from chart_features import FIT, TILES
from east_panel import area
from safetensors.torch import load_file, save_file

from bevflight.vision.runtime import setup, used_mib
from bevflight.vision.urban_model import Gate
from bevflight.zurich import BLIND, HELD, IDS, INDEX
from bevflight.zurich_splits import EXTENT, RESERVE

# These three are within the original 19 fit tiles, with all six classes.
DEV = ("2685-1252", "2681-1248", "2684-1248")
TRAIN = tuple(t for t in FIT if t not in DEV)
SPLITS = {
    "fit": TRAIN,
    "calibration": DEV,
    "development": HELD,
    "blind": BLIND,
    "extension": EXTENT,
    "reserve": RESERVE,
    "outside_fit": (*HELD, *BLIND, *EXTENT, *RESERVE),
}
SEED = 405117
SIDE = 25
LENGTH = 200
K = len(IDS)


def write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def descriptor(root, key):
    meta = json.loads((root / (key + ".json")).read_text())
    if meta["spec"]["tile"] != key:
        raise ValueError("feature file mix-up")
    arr = np.load(root / (key + ".npy"), mmap_mode="r", allow_pickle=False)
    if arr.shape[:2] != (200, 200) or arr.dtype != np.int8:
        raise ValueError("unexpected descriptor type")
    return arr, meta


class Pair:
    """Slice mapped tokens before casting, keeping both feature sets sparse in RAM."""

    def __init__(self, context, texture):
        self.context = context
        self.texture = texture
        self.shape = (*context.shape[:2], context.shape[-1] + texture.shape[-1])

    def __getitem__(self, part):
        return np.concatenate([self.context[part], self.texture[part]], axis=-1)


def inputs(a, key, mode):
    if mode == "texture":
        return descriptor(a.texture, key)
    x, meta = descriptor(a.features, key)
    if mode == "joint":
        texture, other = descriptor(a.texture, key)
        if meta["spec"]["rgb_sha256"] != other["spec"]["rgb_sha256"]:
            raise ValueError("unpaired aerial sources")
        meta["seconds"] += other["seconds"]
        return Pair(x, texture), meta
    return x, meta


def labels(root, key):
    # Same 5 m surfaces as the simulator, used here as weak supervision.
    with np.load(root / key / "reference.npz", allow_pickle=False) as r:
        result = INDEX[r["land"]]
    with np.load(root / key / "collision.npz", allow_pickle=False) as r:
        result[r["roofs"]] = 1
    return result


def stats(cm):
    total = cm.sum(1)
    diag = cm.diagonal()
    union = total + cm.sum(0) - diag
    iou = diag / np.maximum(1, union)
    return dict(
        confusion=cm.tolist(),
        support=total.tolist(),
        iou=iou.tolist(),
        miou=float(iou[total > 0].mean()),
        accuracy=float(diag.sum() / max(cm.sum(), 1)),
    )


def confusion(y, cls):
    return np.bincount((y.astype(int) * K + cls).ravel(), minlength=K * K).reshape(K, K)


class Decoder(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.unit = nn.Sequential(
            nn.BatchNorm2d(dims),
            nn.Conv2d(dims, 64, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            Gate(64),
            Gate(64, 2),
            Gate(64),
            Gate(64, 3),
            nn.Dropout2d(0.10),
            nn.Conv2d(64, K, 1),
        )

    def forward(self, x):
        return self.unit(x)


class MultiScale(nn.Module):
    """Fine texture stream and optional frozen representation, with spatial context."""

    def __init__(self, dims):
        super().__init__()
        self.texture = nn.Sequential(
            nn.BatchNorm2d(28),
            nn.Conv2d(28, 24, 1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(),
            Gate(24),
        )
        self.context = (
            nn.Sequential(
                nn.BatchNorm2d(dims - 28),
                nn.Conv2d(dims - 28, 40, 1, bias=False),
                nn.BatchNorm2d(40),
                nn.SiLU(),
            )
            if dims > 28
            else None
        )
        self.join = nn.Sequential(
            nn.Conv2d(64 if self.context else 24, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            Gate(64),
            Gate(64, 2),
        )
        self.wide = nn.Sequential(
            nn.AvgPool2d(3, 1, 1, count_include_pad=False), Gate(64, 2), Gate(64, 3)
        )
        self.mix = nn.Sequential(
            nn.Conv2d(128, 64, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            Gate(64),
            nn.Dropout2d(0.1),
            nn.Conv2d(64, K, 1),
        )

    def forward(self, x):
        fine = self.texture(x[:, -28:])
        if self.context is not None:
            fine = torch.cat([fine, self.context(x[:, :-28])], dim=1)
        a = self.join(fine)
        return self.mix(torch.cat([a, self.wide(a)], dim=1))


def network(mode, dims):
    if mode == "ridge":
        return nn.Conv2d(dims, K, 1)
    if mode == "gated":
        return Decoder(dims)
    return MultiScale(dims)


def ridge(x, y, w, dims):
    """One in four cells per fit tile. Bounded accumulation, free intercept."""
    rng = np.random.default_rng(SEED)
    a = np.zeros((dims + 1, dims + 1), np.float64)
    b = np.zeros((dims + 1, K), np.float64)
    for key in TRAIN:
        idx = rng.permutation(LENGTH**2)[: LENGTH**2 // 4]
        for batch in np.array_split(idx, 4):
            part = x[key].reshape(-1, dims)[batch].astype(np.float32) / 32.0
            target = y[key].ravel()[batch]
            weight = np.sqrt(w[target, None]).astype(np.float32)
            xx = np.column_stack((part, np.ones(len(batch), dtype=np.float32))) * weight
            yy = np.eye(K, dtype=np.float32)[target] * weight
            a += xx.T @ xx
            b += xx.T @ yy
        print("fit", key, flush=True)
    scale = 0.035 * a.diagonal()[:-1].mean()
    a[:-1, :-1] += scale * np.eye(dims)
    coeff = np.linalg.solve(a, b).astype(np.float32)
    model = nn.Conv2d(dims, K, 1)
    with torch.no_grad():
        model.weight.copy_(torch.from_numpy(coeff[:-1].T[:, :, None, None]))
        model.bias.copy_(torch.from_numpy(coeff[-1]))
    return model


@torch.inference_mode()
def logits(model, x, device):
    # 200² × 1,536 float cells need 234 MiB. Use overlapping row stripes.
    model.eval()
    output = []
    for start in range(0, LENGTH, 40):
        a, b = max(0, start - 14), min(LENGTH, start + 40 + 14)
        xx = torch.from_numpy(x[a:b].copy()).permute(2, 0, 1).unsqueeze(0)
        z = model(xx.to(device, dtype=torch.float32) / 32.0)
        output.append(z[0, :, start - a : start - a + 40].permute(1, 2, 0).cpu().numpy())
    return np.concatenate(output)


def validation(model, x, y, dev):
    value = np.stack([logits(model, x[k], dev) for k in DEV])
    truth = np.stack([y[k] for k in DEV])
    cm = confusion(truth, value.argmax(-1))
    return value, truth, stats(cm)


def learn(a, x, y, scale, dims, device):
    rng = np.random.default_rng(SEED)
    weight = torch.tensor(scale, dtype=torch.float32, device=device)
    model = network(a.model, dims).to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    steps = (len(TRAIN) * (LENGTH // SIDE) ** 2 + a.batch - 1) // a.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.002, total_steps=steps * a.epochs, pct_start=0.15
    )
    best, peak = -1.0, 0
    records = []
    for epoch in range(a.epochs):
        t = perf_counter()
        model.train()
        loss_sum = torch.zeros((), device=device)
        pieces = []
        for key in TRAIN:
            # Shift crop boundaries between epochs, covering the outer edge.
            for j in range(0, LENGTH, SIDE):
                for i in range(0, LENGTH, SIDE):
                    u, v = rng.integers(-8, 9, 2)
                    p, q = np.clip([j + u, i + v], 0, LENGTH - SIDE)
                    pieces.append((key, np.s_[p : p + SIDE, q : q + SIDE]))
        rng.shuffle(pieces)
        for i in range(0, len(pieces), a.batch):
            batch = pieces[i : i + a.batch]
            data = np.stack([x[k][sl] for k, sl in batch])
            target = np.stack([y[k][sl] for k, sl in batch])
            turn = int(rng.integers(4))
            data, target = (np.rot90(arr, turn, axes=(1, 2)) for arr in (data, target))
            if rng.integers(2):
                data, target = data[:, ::-1], target[:, ::-1]
            xx = (
                torch.from_numpy(np.ascontiguousarray(data))
                .permute(0, 3, 1, 2)
                .to(device, dtype=torch.float32)
                / 32.0
            )
            yy = torch.from_numpy(np.ascontiguousarray(target)).to(device, dtype=torch.long)
            opt.zero_grad(set_to_none=True)
            scores = model(xx)
            loss = F.cross_entropy(scores, yy, weight=weight, label_smoothing=0.012)
            if a.model in ("texture", "joint"):
                # Per-class overlap stabilises sparse pitches and narrow roads.
                hot = F.one_hot(yy, num_classes=K).permute(0, 3, 1, 2).float()
                pred = scores.softmax(dim=1)
                dim = (0, 2, 3)
                dice = (2 * (pred * hot).sum(dim) + 1.0) / ((pred + hot).sum(dim) + 1.0)
                loss = loss + 0.35 * (1.0 - dice).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_sum += loss.detach()
        _, _, record = validation(model, x, y, device)
        peak = max(peak, used_mib(device))
        record.update(
            epoch=epoch + 1,
            loss=float(loss_sum.cpu()) / steps,
            seconds=round(perf_counter() - t, 3),
            peak_mib=peak,
        )
        records.append(record)
        print(
            record["epoch"],
            round(record["miou"], 5),
            np.round(record["iou"], 3),
            round(record["seconds"], 2),
            peak,
            flush=True,
        )
        if record["miou"] > best:
            best = record["miou"]
            state = copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    return model, records


def calibrate(z, y):
    # One scalar temperature fitted to all 120,000 internal development cells.
    logits = torch.from_numpy(z.reshape(-1, K))
    target = torch.from_numpy(y.ravel()).long()
    options = np.geomspace(0.045, 3.0, 65)
    losses = [F.cross_entropy(logits / float(t), target).item() for t in options]
    idx = int(np.argmin(losses))
    return dict(
        temperature=float(options[idx]),
        nll=losses[idx],
        uncalibrated=F.cross_entropy(logits, target).item(),
    )


def fit(a, dev):
    t = perf_counter()
    x = {}
    y = {}
    digests = set()
    for key in FIT:
        x[key], meta = inputs(a, key, a.model)
        digests.add(meta["spec"]["encoder_sha256"])
        y[key] = labels(a.map_root, key)
    if len(digests) != 1:
        raise ValueError("encoder mismatch")
    dims = x[TRAIN[0]].shape[-1]
    n = sum(np.bincount(y[k].ravel(), minlength=K) for k in TRAIN)
    weights = np.clip((n.mean() / n) ** 0.5, 0.6, 3.0)
    torch.manual_seed(SEED)
    if a.model == "ridge":
        model = ridge(x, y, weights, dims).to(dev)
        log = []
    else:
        model, log = learn(a, x, y, weights, dims, dev)
    z, truth, result = validation(model, x, y, dev)
    calibration = calibrate(z, truth)
    path = a.out / "decoder.safetensors"
    save_file({k: v.cpu().contiguous() for k, v in model.state_dict().items()}, path)
    spec = dict(
        seed=SEED,
        model=a.model,
        encoder_sha256=digests.pop(),
        train=TRAIN,
        dev=DEV,
        class_ids=IDS.tolist(),
        class_counts=n.tolist(),
        class_weights=weights.tolist(),
        dims=dims,
        calibration=calibration,
        validation=result,
        log=log,
        device=dev,
        batch=a.batch if log else None,
        params=sum(p.numel() for p in model.parameters()),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        seconds=round(perf_counter() - t, 3),
        peak_driver_mib=used_mib(dev),
    )
    write(a.out / "model.json", spec)
    print(a.model, round(result["miou"], 4), calibration, spec["seconds"], flush=True)


def project(a, dev):
    model = json.loads((a.out / "model.json").read_text())
    dims = model["dims"]
    net = network(model["model"], dims)
    path = a.out / "decoder.safetensors"
    if hashlib.sha256(path.read_bytes()).hexdigest() != model["sha256"]:
        raise ValueError("model digest mismatch")
    net.load_state_dict(load_file(str(path)))
    net.to(dev)
    target = {
        "source": "aerial RGB alone",
        "class_ids": model["class_ids"],
        "model_sha256": model["sha256"],
        "tiles": {},
    }
    for key in a.panel or a.only or TILES:
        t = perf_counter()
        x, info = inputs(a, key, model["model"])
        if info["spec"]["encoder_sha256"] != model["encoder_sha256"]:
            raise ValueError("encoder mismatch")
        z = logits(net, x, dev) / model["calibration"]["temperature"]
        score = torch.from_numpy(z).softmax(dim=-1).numpy()
        if not np.isfinite(score).all():
            raise ValueError("invalid posterior")
        packed = np.rint(255 * score).astype(np.uint8)
        path = a.out / (key + ".npz")
        np.savez_compressed(path, prob=packed)
        target["tiles"][key] = dict(
            seconds=round(perf_counter() - t, 4),
            bytes=path.stat().st_size,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            rgb_sha256=info["spec"]["rgb_sha256"],
            encoder_s=info["seconds"],
        )
        print("projected", key, flush=True)
    write(a.out / "tiles.json", target)


def score(a):
    meta = json.loads((a.out / "tiles.json").read_text())
    scope = a.panel or TILES
    groups = {"outside_fit": a.panel} if a.panel else SPLITS
    if set(meta["tiles"]) != set(scope):
        raise ValueError("need the entire survey for scoring")
    cm = {}
    for key in scope:
        path = a.out / (key + ".npz")
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta["tiles"][key]["sha256"]:
            raise ValueError("prediction digest mismatch")
        with np.load(path, allow_pickle=False) as f:
            pred = f["prob"].argmax(-1)
        cm[key] = confusion(labels(a.map_root, key), pred)
    splits = {k: stats(sum(cm[i] for i in keys)) for k, keys in groups.items()}
    report = dict(
        model_sha256=meta["model_sha256"],
        counts={k: len(v) for k, v in groups.items()},
        splits=splits,
        tiles={key: stats(v) for key, v in cm.items()},
        class_ids=IDS.tolist(),
    )
    write(a.report, report)
    print("outside", splits["outside_fit"]["miou"], splits["outside_fit"]["iou"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", type=Path)
    p.add_argument("--texture", type=Path)
    p.add_argument("--map-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", choices=("gated", "ridge", "joint", "texture"), default="gated")
    p.add_argument("--device", default="auto")
    p.add_argument("--memory-gib", type=float, default=3.0)
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--project", action="store_true")
    p.add_argument("--only", nargs="+", choices=TILES)
    p.add_argument("--report", type=Path)
    p.add_argument(
        "--field", action="store_true", help="independent eight-tile test with an existing decoder"
    )
    p.add_argument("--outer", action="store_true", help="new eight-tile transfer area")
    p.add_argument("--east", action="store_true", help="Zürich east transfer panel")
    p.add_argument("--valley", action="store_true", help="Limmat valley transfer panel")
    a = p.parse_args()
    a.panel = (
        area(a.field, a.outer, a.valley, a.east)
        if a.field or a.outer or a.valley or a.east
        else None
    )
    if a.panel and (a.fit or a.only):
        p.error("the field panel is assessment only")
    if a.panel and a.project and (a.out / "tiles.json").exists():
        old = json.loads((a.out / "tiles.json").read_text())
        if set(old["tiles"]) != set(a.panel):
            p.error("copy model.json and decoder.safetensors to a fresh --out first")
    if not (a.fit or a.project or a.report):
        p.error("choose --fit, --project and/or --report PATH")
    a.out.mkdir(exist_ok=True, parents=True)
    dev = setup(a.device, memory_gib=a.memory_gib)
    if a.fit or a.project:
        mode = a.model if a.fit else json.loads((a.out / "model.json").read_text())["model"]
        if mode in ("texture", "joint") and not a.texture:
            p.error("provide --texture features")
        if mode != "texture" and not a.features:
            p.error("provide --features from the frozen backbone")
    if a.fit:
        fit(a, dev)
    if a.project:
        project(a, dev)
    if a.report:
        score(a)


if __name__ == "__main__":
    main()
