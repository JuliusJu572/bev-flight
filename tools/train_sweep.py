"""Train small class estimators from simulation survey flights.

Each epoch draws the same coordinates and the same photometric variants for
both arms. One receives RGB texture descriptors, one also receives local
relief statistics formed from noisy sensor returns. The optional inspection
teacher is never used by either. No global position or route enters the net.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import save_file
from sweep_flights import BASE, ROOT, TILES, digest, read
from sweep_inputs import CALIBRATION, CHANNELS, RGB_CHANNELS, SIDE, VIEW
from torch import nn
from torch.nn import functional as F
from train_chart import calibrate, confusion, stats, write

from bevflight.model import Land
from bevflight.vision.runtime import setup, used_mib
from bevflight.vision.urban_model import Gate, conv
from bevflight.zurich import IDS, INDEX

FIT = tuple(k for k in TILES if k not in CALIBRATION)
MODES = {"rgb": RGB_CHANNELS, "relief": CHANNELS}
DEFAULT = ROOT / "examples/zurich/sweeps"
SEED = 702414
BATCH = 8
PATCH = 72
N = len(IDS)
FOLLOW = (int(INDEX[Land.ROAD]), int(INDEX[Land.WATER]))


class SurveyNet(nn.Module):
    """Keep a fine path for small roads beside a gated, larger receptive field."""

    def __init__(self, channels):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(channels, 32, 1, bias=False), nn.BatchNorm2d(32), nn.SiLU(), Gate(32)
        )
        self.fine = nn.Sequential(conv(32, 32), Gate(32), Gate(32, 2))
        self.wide = nn.Sequential(conv(32, 48, 2), Gate(48), Gate(48, 2), Gate(48, 3), Gate(48))
        self.merge = nn.Sequential(conv(80, 32), Gate(32), nn.Dropout2d(0.07))
        self.semantic = nn.Sequential(nn.Conv2d(64, 32, 1), nn.SiLU(), nn.Conv2d(32, N, 1))
        self.proximity = nn.Conv2d(32, len(FOLLOW), 1)

    def forward(self, x):
        x = self.stem(x)
        fine = self.fine(x)
        wide = F.interpolate(self.wide(fine), scale_factor=2, mode="bilinear", align_corners=False)
        z = self.merge(torch.cat([fine, wide], dim=1))
        return self.semantic(torch.cat([x, z], dim=1)), self.proximity(z)


def supervision(y):
    """Distance labels are untrusted when a missing neighbour could change them."""
    import cv2

    dy, dx = np.mgrid[-2:3, -2:3]
    disk = (dx**2 + dy**2 <= 4).astype(np.uint8)
    mask = y != 255
    if (y[mask] >= N).any():
        raise ValueError("bad class index")
    onehot = np.equal(y[None], np.arange(N)[:, None, None]).astype(np.uint8)
    near = [cv2.dilate(onehot[c], disk) for c in FOLLOW]
    full = cv2.erode(mask.astype(np.uint8), disk, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return np.concatenate([onehot, np.stack(near), full[None]])


def check_inputs(meta, manifest):
    if len(FIT) != 16 or len(CALIBRATION) != 3 or set(FIT) & set(CALIBRATION):
        raise ValueError("geographic holdout changed")
    if set(meta) != set(TILES) or set(manifest) != set(TILES):
        raise ValueError("fit geography changed")
    for k in TILES:
        s = meta[k]["settings"]
        if (
            s["split"] != ("fit" if k in FIT else "calibration")
            or s["rgb"] != manifest[k]["rgb_sha256"]
            or s["returns"] != manifest[k]["range_sha256"]
            or s["views"] != list(VIEW)
            or sum(meta[k]["counts"]) != manifest[k]["observed"]
        ):
            raise ValueError("unexpected capture or split " + k)


def load(root):
    meta = read(root / "manifest.json")
    check_inputs(meta, read(BASE / "train.json"))
    x, y, points = {}, {}, {}
    count = np.zeros(N, np.int64)
    for k in TILES:
        p = root / (k + ".npz")
        if digest(p) != meta[k]["sha256"]:
            raise ValueError("input digest mismatch " + k)
        with np.load(p, allow_pickle=False) as f:
            row, truth, seen = f["x"], f["y"], f["seen"]
        if not (
            np.array_equal(seen, truth != 255)
            and row.shape == (len(VIEW), CHANNELS, SIDE, SIDE)
            and row.dtype == np.float16
            and np.isfinite(row).all()
            and not np.any(row[:, :, ~seen])
        ):
            raise ValueError("invalid features")
        x[k] = row
        y[k] = truth
        if k in FIT:
            count += np.bincount(truth[seen], minlength=N)
            points[k] = [np.argwhere(truth == c) for c in range(N)]
    return x, y, points, count


def batches(x, y, points, channels, rng, dev):
    # Half uniform, half centred on a uniformly sampled non-empty class.
    schedule = np.repeat(FIT, 16)
    rng.shuffle(schedule)
    for offset in range(0, len(schedule), BATCH):
        features = np.empty((BATCH, channels, PATCH, PATCH), np.float32)
        target = np.empty((BATCH, N + 3, PATCH, PATCH), np.float32)
        for j, k in enumerate(schedule[offset : offset + BATCH]):
            if j % 2:
                options = [q for q in points[k] if len(q)]
                cloud = options[rng.integers(len(options))]
                focus = cloud[rng.integers(len(cloud))]
                a, b = np.clip(
                    focus - rng.integers(PATCH // 4, 3 * PATCH // 4, 2), 0, SIDE - PATCH
                )
            else:
                a, b = rng.integers(0, SIDE - PATCH + 1, 2)
            view = rng.choice(len(VIEW), p=(0.50, 0.25, 0.25))
            turns = rng.integers(4)
            sign = rng.choice([-1, 1])

            def augment(t, a=a, b=b, turns=turns, sign=sign):
                crop = t[:, a : a + PATCH, b : b + PATCH]
                return np.rot90(crop, turns, (1, 2))[:, :, ::sign]

            features[j] = augment(x[k][view, :channels])
            target[j] = augment(y[k])
        yield (
            torch.from_numpy(t).to(dev, memory_format=torch.channels_last)
            for t in (features, target)
        )


def loss(output, target, weight):
    logits, near = output
    hot = target[:, :N]
    known = hot.sum(1, keepdim=True)
    weighted = hot * weight
    ce = -(weighted * F.log_softmax(logits, dim=1)).sum() / weighted.sum().clamp_min(1)
    prob = logits.softmax(1) * known
    axes = (0, 2, 3)
    overlap = 2 * (prob * hot).sum(axes)
    dice = 1 - ((overlap + 1) / ((prob + hot).sum(axes) + 1)).mean()
    aux = F.binary_cross_entropy_with_logits(near, target[:, N : N + 2], reduction="none")
    trust = target[:, N + 2 : N + 3]
    return ce + 0.48 * dice + 0.20 * (aux * trust).sum() / (2 * trust.sum()).clamp_min(1)


@torch.no_grad()
def validate(net, x, y, channels, dev):
    net.eval()
    clean = []
    targets = []
    scores = {}
    for i, name in enumerate(VIEW):
        cm = np.zeros((N, N), np.int64)
        for k in CALIBRATION:
            features = torch.from_numpy(x[k][i, :channels]).unsqueeze(0)
            features = features.to(dev, torch.float32, memory_format=torch.channels_last)
            pred = net(features)[0][0].permute(1, 2, 0).cpu().numpy()
            seen = y[k] != 255
            truth = y[k][seen]
            logits = pred[seen]
            if not np.isfinite(logits).all():
                raise ValueError("nonfinite estimate")
            if i == 0:
                clean.append(logits)
                targets.append(truth)
            cm += confusion(truth, logits.argmax(-1))
        scores[name] = stats(cm)
    criterion = float(np.mean([s["miou"] for s in scores.values()]))
    return criterion, scores, np.concatenate(clean), np.concatenate(targets)


class ForDeployment(nn.Module):
    def __init__(self, net, temp):
        super().__init__()
        self.net = net
        self.temp = temp

    def forward(self, x):
        return torch.softmax(self.net(x)[0] / self.temp, 1)


def export(state, channels, temp, x, out):
    import onnxruntime as ort

    net = SurveyNet(channels)
    net.load_state_dict(state)
    net.eval()
    saved = out / "model.safetensors"
    save_file(net.state_dict(), saved)
    primary = ForDeployment(net, temp).eval()
    path = out / "prob.onnx"
    samples = [
        torch.from_numpy(x[k][i : i + 1, :channels]).float()
        for k in CALIBRATION
        for i in range(len(VIEW))
    ]
    torch.onnx.export(
        primary,
        samples[0],
        str(path),
        input_names=["features"],
        output_names=["prob"],
        opset_version=17,
        dynamo=False,
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    ort_net = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    delta = changed = 0
    with torch.inference_mode():
        for item in samples:
            python = primary(item).numpy()
            infer = ort_net.run(None, {"features": item.numpy()})[0]
            delta = max(delta, float(np.max(np.abs(python - infer))))
            changed += int(np.count_nonzero(python.argmax(1) != infer.argmax(1)))
    if delta > 1e-4 or changed > 10:
        raise ValueError("ONNX did not preserve semantic predictions")
    return dict(
        sha256=digest(saved),
        onnx_sha256=digest(path),
        bytes=path.stat().st_size,
        parameters=sum(
            p.numel() for n, p in net.named_parameters() if not n.startswith("proximity.")
        ),
        parity_max_abs=delta,
        parity_changed=changed,
        parity_cells=SIDE * SIDE * len(samples),
    )


def fit(a, mode, data):
    x, y, points, count = data
    channels = MODES[mode]
    start = perf_counter()
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    dev = setup(a.device, memory_gib=a.memory_gib)
    net = SurveyNet(channels).to(dev, memory_format=torch.channels_last)
    weight = np.minimum(3.0, np.sqrt(count.mean() / count.clip(1)))
    coeff = torch.tensor(weight, dtype=torch.float32, device=dev)[None, :, None, None]
    train_labels = {k: supervision(y[k]) for k in FIT}
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.012)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, 0.003, epochs=a.epochs, steps_per_epoch=len(FIT) * 16 // BATCH, pct_start=0.13
    )
    best = -1
    history = []
    for i in range(a.epochs):
        net.train()
        losses = []
        for samples, truth in batches(x, train_labels, points, channels, rng, dev):
            optimizer.zero_grad(set_to_none=True)
            cur = loss(net(samples), truth, coeff)
            cur.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            optimizer.step()
            schedule.step()
            losses.append(cur.detach())
        value, scores, logits, truth = validate(net, x, y, channels, dev)
        row = dict(
            epoch=i + 1,
            loss=float(torch.stack(losses).mean().item()),
            selection=value,
            miou={k: s["miou"] for k, s in scores.items()},
            driver_mib=used_mib(dev),
        )
        if not np.isfinite(row["loss"]):
            raise RuntimeError("nonfinite training loss")
        if value > best:
            best = value
            step = i + 1
            best_scores = scores
            state = {k: v.detach().cpu().contiguous().clone() for k, v in net.state_dict().items()}
            clean, labels = logits, truth
        print(
            mode, dev, i + 1, round(row["loss"], 4), round(value, 5), row["driver_mib"], flush=True
        )
        history.append(row)
    out = a.out / mode
    out.mkdir(exist_ok=True, parents=True)
    calibration = calibrate(clean, labels)
    saved = export(state, channels, calibration["temperature"], x, out)
    model = dict(
        mode=mode,
        channels=channels,
        seed=SEED,
        class_ids=IDS.tolist(),
        train=list(FIT),
        dev=list(CALIBRATION),
        counts=count.tolist(),
        weights=weight.tolist(),
        calibration=calibration,
        epoch=step,
        score=best_scores,
        **saved,
    )
    write(out / "model.json", model)
    report = dict(
        model=model,
        device=dev,
        epoch_draws=len(FIT) * 16,
        patch=PATCH,
        batch=BATCH,
        history=history,
        selection="mean of observed-cell mIoU on calibration clean, dim and bright",
        driver_sample_max_mib=max(row["driver_mib"] for row in history),
        elapsed_s=round(perf_counter() - start, 3),
        features_sha256=digest(a.features / "manifest.json"),
    )
    if a.out == DEFAULT:
        write(BASE / (mode + "-training.json"), report)
    write(out / "fit.json" if a.out != DEFAULT else a.features / (mode + "-fit.json"), report)


def check(mode, out):
    folder = out / mode
    report = (
        read(BASE / (mode + "-training.json")) if out == DEFAULT else read(folder / "fit.json")
    )
    model = read(folder / "model.json")
    curve = report["history"]
    selected = max(curve, key=lambda r: r["selection"])
    if (
        model != report["model"]
        or model["epoch"] != selected["epoch"]
        or model["train"] != list(FIT)
        or model["dev"] != list(CALIBRATION)
        or digest(folder / "prob.onnx") != model["onnx_sha256"]
        or digest(folder / "model.safetensors") != model["sha256"]
        or model["class_ids"] != IDS.tolist()
        or model["channels"] != MODES[mode]
        or model["parity_cells"] != len(CALIBRATION) * len(VIEW) * SIDE * SIDE
    ):
        raise ValueError("unmatched training run or checkpoint")
    for name, s in model["score"].items():
        if stats(np.asarray(s["confusion"])) != s or s["miou"] != selected["miou"][name]:
            raise ValueError("bad calibration score")
    print(mode, model["epoch"], model["parameters"], selected["miou"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", type=Path, default=ROOT / "runs/sweep-features")
    p.add_argument("--out", type=Path, default=DEFAULT)
    p.add_argument("--mode", choices=tuple(MODES), nargs="+", default=list(MODES))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--device", default="auto")
    p.add_argument("--memory-gib", type=float, default=3)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.epochs <= 0:
        p.error("need at least one epoch")
    data = None if a.check else load(a.features)
    for mode in a.mode:
        if not a.check:
            fit(a, mode, data)
        check(mode, a.out)


if __name__ == "__main__":
    main()
