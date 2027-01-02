"""Measure the cost of keeping the ViT on the previous survey instead of distilling.

One 200 x 200 tile and one exposure at a time. No fitting, threshold updates
or third-party weights in the repository. GIS-ZH fractions and the same
survey mosaic are provided to all teachers. No command image enters here.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
from city_survey import settings
from forecast_alignment import load_input
from fused_maps import CALIBRATION, KIT, ROOT, VIEW, digest, read
from patrol_tokens import SIZES
from transfer_alignment import DESIGNS, record, source, storage

BASE = KIT / "distil"


def model_info(size):
    p = BASE / size
    info = read(p / "model.json")
    if info["mode"] != size or info["weights_sha256"] != digest(p / "model.safetensors"):
        raise ValueError("changed teacher")
    return info


def hashes(size):
    files = [
        Path(__file__).resolve(),
        ROOT / "tools/patrol_branch.py",
        ROOT / "tools/chart_features.py",
        ROOT / "src/bevflight/vision/transfer.py",
        BASE / size / "model.json",
        BASE / size / "model.safetensors",
        KIT / "alignment/context/water.safetensors",
        KIT / "alignment/context/model.json",
    ]
    return {str(f.relative_to(ROOT)): digest(f) for f in files}


def decoder(size, dev):
    import torch
    from patrol_branch import Broad, Combined
    from safetensors.torch import load_file

    info = model_info(size)
    model = Broad(size)
    model.load_state_dict(load_file(str(BASE / size / "model.safetensors")))
    model = Combined(model, info["calibration"]["temperature"]).eval()
    model.to(dev, memory_format=torch.channels_last)
    return model


def stripes(model, x, aux, dev, step=20):
    """Project before concatenating. No full floating-point 4096-channel tile."""
    import torch
    from train_distil import tensor

    if model.training or aux.dtype != np.int8 or aux.shape[:2] != (200, 200):
        raise ValueError("unexpected tile")
    net = model.net
    x = tensor(x[None].transpose(0, 2, 3, 1), dev)
    first = net.stem(x)
    projected = []
    for start in range(0, 200, step):
        sample = np.ascontiguousarray(aux[start : start + step], dtype=np.float32)
        sample *= 1.0 / 32
        projected.append(net.extra.encode(tensor(sample[None], dev)))
    scores = net.predict(net.extra.join(first, torch.cat(projected, dim=2)))[0]
    other = model.wet(x)
    names = (other / model.wet_t).softmax(dim=1)
    wet = names[:, 1:]
    land = (torch.cat([scores[:, :3], scores[:, 4:]], dim=1) / model.land_t).softmax(
        dim=1
    ) * names[:, :1]
    complete = torch.cat((land[:, :3], wet.sum(1, keepdim=True), land[:, 3:], wet), dim=1)
    y = complete[0].permute(1, 2, 0).cpu().numpy().copy()
    if (
        y.shape != (200, 200, 9)
        or not np.isfinite(y).all()
        or np.abs(y[..., :6].sum(-1) - 1).max() > 2e-6
    ):
        raise ValueError("invalid class probabilities")
    return y


def parity(a):
    """Make a full-precision reference on small independent spatial windows."""
    import torch
    from patrol_tokens import description
    from train_alignment import load_inputs
    from train_distil import tensor

    torch.set_num_threads(1)
    root = a.storage
    inputs = load_inputs(root / "alignment/train")[0]
    with torch.inference_mode():
        model = decoder(a.size, "cpu")
        maximum, flips = 0.0, 0
        for key in CALIBRATION:
            v = 1
            x = inputs[key][0][v]
            codes = np.load(description(root / "tokens" / a.size, key, VIEW[v]), mmap_mode="r")
            actual = stripes(model, x, codes, "cpu")
            # Split the identical tensor into a different partition.
            other = stripes(model, x, codes, "cpu", step=8)
            maximum = max(maximum, float(np.max(np.abs(actual - other))))
            flips += int((actual[..., :6].argmax(-1) != other[..., :6].argmax(-1)).sum())
            net_input = tensor(x[None, :, :88, :88].transpose(0, 2, 3, 1), "cpu")
            aux = tensor(codes[None, :88, :88].astype(np.float32) / 32, "cpu")
            expected = torch.cat(model(net_input, aux), 1)[0].permute(1, 2, 0).numpy()
            # The receptive field is finite. Exclude the artificial right and bottom borders.
            middle = expected[:42, :42]
            maximum = max(maximum, float(np.abs(actual[:42, :42] - middle).max()))
            print(a.size, key, maximum, flips, flush=True)
    if maximum > 0.0005 or flips > 2:
        raise ValueError("projection is not equivalent")
    result = dict(
        sizes=[8, 20],
        validation=list(CALIBRATION),
        crop=88,
        common=42,
        pixels=120000,
        flips=flips,
        max_abs=maximum,
    )
    record(DESIGNS["review"] / ("parity-" + a.size + ".json"), result, a.check)


def where(a):
    return DESIGNS[a.split] / ("teacher-" + a.size + ".json")


def predict(a):
    import torch
    from chart_features import descriptors
    from sweep_inputs import appearance, load_capture

    from bevflight.vision.runtime import setup, used_mib
    from bevflight.vision.transfer import DepthEncoder

    dev = setup(a.device, memory_gib=a.memory_gib, threads=1)
    encoder = DepthEncoder(a.encoder, 14).eval()
    if encoder.size != a.size:
        raise ValueError("wrong teacher weights")
    if dev != "cpu":
        encoder.half()
    count = sum(x.numel() for n, x in encoder.named_buffers() if n not in ("mean", "std"))
    encoder.to(dev)
    model = decoder(a.size, dev)
    root = storage(a)
    folder = root / "teachers" / a.size
    folder.mkdir(exist_ok=True, parents=True)
    meta = dict(
        inputs=digest(source(a)),
        sources=hashes(a.size),
        split=a.split,
        size=a.size,
        encoder=encoder.digest,
        encoder_elements=count,
        device=dev,
        limit_gib=a.memory_gib,
        batch=a.batch,
        fp16_features=dev != "cpu",
        levels=list(encoder.indices),
        torch=str(torch.__version__),
    )
    manifest = read(source(a))["inputs"]
    ledger = {}
    with torch.inference_mode():
        for j, (key, item) in enumerate(manifest.items(), 1):
            file = folder / (key + ".npz")
            summary = file.with_suffix(".json")
            if not (
                a.resume and file.exists() and summary.exists() and read(summary)["model"] == meta
            ):
                path = a.storage / item["source"]
                if digest(path / key / "mosaic.jpg") != item["rgb"]:
                    raise ValueError("different flight")
                rgb = load_capture(path, key)[0]
                x, seen = load_input(root, key, item)
                out = []
                entries = []
                for i, v in enumerate(VIEW):
                    when = perf_counter()
                    taps = descriptors(encoder, appearance(rgb, key, v), a.batch)
                    y = stripes(model, x[i], taps, dev)
                    out.append(y)
                    elapsed = perf_counter() - when
                    entries.append(
                        dict(
                            view=v,
                            seconds=round(elapsed, 5),
                            driver_mib=used_mib(dev),
                            temporary_bytes=taps.nbytes,
                            sha=hashlib.sha256(np.ascontiguousarray(taps)).hexdigest(),
                        )
                    )
                    del taps
                np.savez(file, posterior=np.stack(out), seen=seen)
                record(summary, dict(model=meta, raw=digest(file), views=entries), False)
                del out, rgb, x
                gc.collect()
            row = read(summary)
            if row.pop("model") != meta or row["raw"] != digest(file):
                raise ValueError("unexpected survey")
            ledger[key] = row
            print(
                a.split,
                a.size,
                j,
                key,
                round(sum(s["seconds"] for s in row["views"]), 3),
                max(s["driver_mib"] for s in row["views"]),
                flush=True,
            )
    record(where(a), dict(model=meta, tiles=ledger), False)


def grade(a):
    from hydrography import grids as development
    from hydrography import locations
    from score_alignment import CLASS, collapse, measure
    from transfer_reference import grids

    from bevflight.vision.city_renderer import load_mesh_tile

    archive = read(where(a))
    meta = archive["model"]
    panels = read(source(a))["inputs"]
    if (
        meta["inputs"] != digest(source(a))
        or meta["sources"] != hashes(a.size)
        or set(panels) != set(archive["tiles"])
    ):
        raise ValueError("changed evaluation")
    root = storage(a)
    path = root / "teachers" / a.size
    water = grids() if a.split == "transfer" else development()
    results = {v: [] for v in VIEW}
    detail = {}
    for k, item in panels.items():
        raw = path / (k + ".npz")
        if digest(raw) != archive["tiles"][k]["raw"]:
            raise ValueError("changed prediction")
        _, common = load_input(root, k, item)
        with np.load(raw, allow_pickle=False) as t:
            y, seen = t["posterior"], t["seen"]
        if not np.array_equal(seen, common):
            raise ValueError("different columns scored")
        maps = a.maps if a.split == "transfer" else getattr(a, locations()[k][0])
        truth = CLASS[load_mesh_tile(maps, k, render=False).semantic]
        detail[k] = {}
        for v, z in zip(VIEW, y, strict=True):
            metrics = measure(truth[seen], water[k][seen], z, seen)
            results[v].append(metrics)
            detail[k][v] = metrics["main"]["cm"].tolist()
    summary = {v: collapse(values) for v, values in results.items()}
    timing = [r for s in archive["tiles"].values() for r in s["views"]]
    evaluation = dict(
        forecast=digest(where(a)),
        metrics=summary,
        per_tile=detail,
        tiles=len(panels),
        device=meta["device"],
        median_s=float(np.median([t["seconds"] for t in timing])),
        peak_driver_mib=max(r["driver_mib"] for r in timing),
    )
    record(where(a).with_name("teacher-" + a.size + "-quality.json"), evaluation, a.check)
    print(
        a.size,
        [round(v["main"]["miou"], 6) for v in summary.values()],
        summary["clean"]["end_to_end"]["miou"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    settings(p)
    p.add_argument("--split", choices=DESIGNS, default="review")
    p.add_argument("--size", choices=SIZES, required=True)
    p.add_argument("--stage", choices=("parity", "predict", "score"), required=True)
    p.add_argument("--maps", type=Path)
    p.add_argument("--encoder", type=Path)
    p.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    p.add_argument("--memory-gib", type=float, default=2.3)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.split == "transfer":
        from transfer_lock import frozen

        frozen()
    if a.stage == "predict" and (a.check or not a.encoder):
        p.error("supply a local checkpoint. Use --stage score --check to validate")
    if not 1 <= a.batch <= 4:
        p.error("use a bounded batch")
    {"parity": parity, "predict": predict, "score": grade}[a.stage](a)
