"""Compare crop training statistics with full-frame training statistics.

No model gradient and no development or evaluation sample enters the
BatchNorm update. Every batch has one simultaneous front/down exposure
from each of two different training tiles, one ordinary and one targeted.
Report both versions, including regressions.
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np
import torch
from air_pairs import digest, read
from fit_surface_camera import (
    BASE,
    CALIBRATION,
    FIT,
    NUM,
    arrays,
    check,
    evaluate,
    export,
    folder,
    inputs,
    objective_value,
)
from safetensors.torch import load_file
from surface_camera import SurfaceCamera
from train_pair import save, write

from bevflight.vision.runtime import setup, used_mib

SEED = 41725
REPEATS = 8


def path(v):
    return folder(v + "-frames")


def plan():
    if len(FIT) != 16 or set(FIT) & set(CALIBRATION):
        raise ValueError("check training tiles")
    rng = np.random.default_rng(SEED)
    keys = rng.permutation(FIT).tolist()
    for i, k in enumerate(keys):
        j = keys[(i + len(keys) // 2) % len(keys)]
        for _ in range(REPEATS):
            yield (k, j), tuple(int(2 * n) for n in rng.integers(0, NUM // 2, size=2))


@torch.inference_mode()
def update(net, root, v, dev):
    net.eval()
    norms = [m for m in net.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    if not norms:
        raise ValueError("model has no running statistics")
    for layer in norms:
        layer.reset_running_stats()
        layer.momentum = None
        layer.train()
    last = None
    for keys, rows in plan():
        if keys != last:
            pair = [arrays(root, key, i, v, False) for i, key in enumerate(keys)]
            last = keys
        data = [inputs(pair[i], slice(j, j + 2), v, dev)[0] for i, j in enumerate(rows)]
        args = [torch.cat(xs) for xs in zip(*data, strict=True)]
        net(*args)
    net.eval()
    if any(int(m.num_batches_tracked) != REPEATS * len(FIT) for m in norms):
        raise ValueError("not all layers saw each batch")
    return len(norms)


def provenance(v):
    return dict(
        variant=v,
        source=digest(BASE / (v + ".json")),
        seed=SEED,
        passes=REPEATS,
        poses=len(FIT) * REPEATS * 2,
        train=list(FIT),
        evaluation=list(CALIBRATION),
    )


def validate(v):
    check(v)
    report = read(BASE / (v + "-frames.json"))
    dest = path(v)
    if (
        report["config"] != provenance(v)
        or report["before"] != read(BASE / (v + ".json"))["history"][report["epoch"] - 1]["stats"]
        or report["weights"] != digest(dest / "head.safetensors")
        or report["export"]["sha256"] != digest(dest / "head.onnx")
        or report["change"] != objective_value(report["after"]) - objective_value(report["before"])
        or read(dest / "model.json") != report
    ):
        raise ValueError("inconsistent recalibration")
    for k in ("before", "after"):
        t = report[k]
        print(
            v,
            k,
            *[
                round(q, 6)
                for q in (
                    t["natural"]["miou"],
                    t["targeted"]["miou"],
                    t["all"]["absrel"],
                    t["all"]["types"]["miou_types"],
                    objective_value(t),
                )
            ],
        )


def measure(a):
    v = a.variant
    check(v)
    info = read(BASE / (v + ".json"))
    dev = setup(a.device, memory_gib=a.memory_gib, threads=1)
    source = load_file(str(folder(v) / "head.safetensors"))
    net = SurfaceCamera(v)
    net.load_state_dict(source)
    net.to(dev, memory_format=torch.channels_last)
    layers = update(net, a.storage, v, dev)
    if any(not torch.equal(p.cpu(), source[k]) for k, p in net.named_parameters()):
        raise ValueError("unexpected weight update")
    after = evaluate(net, a.storage, v, dev)
    peak = used_mib(dev)
    dest = path(v)
    dest.mkdir(parents=True, exist_ok=True)
    save(net, dest / "head.safetensors")
    del net
    gc.collect()
    if dev == "mps":
        torch.mps.empty_cache()
    net = SurfaceCamera(v).eval()
    net.load_state_dict(load_file(str(dest / "head.safetensors")))
    exported = export(net, a.storage, v, dest / "head.onnx")
    epoch = info["model"]["chosen"]
    before = info["history"][epoch - 1]["stats"]
    report = dict(
        config=provenance(v),
        epoch=epoch,
        normalization_layers=layers,
        weights=digest(dest / "head.safetensors"),
        export=exported,
        before=before,
        after=after,
        peak_driver_mib=peak,
        change=objective_value(after) - objective_value(before),
    )
    write(dest / "model.json", report)
    write(BASE / (v + "-frames.json"), report)
    validate(v)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", required=True, choices=("small", "pupil"))
    p.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
    p.add_argument("--memory-gib", type=float, default=1.95)
    p.add_argument("--storage", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.check:
        validate(a.variant)
    elif not a.storage:
        p.error("need --storage")
    else:
        measure(a)
