"""Recover depth-backbone descriptors from a simulated survey, without labels.

A token represents one 5 m cell. The same 19 tiles and the same exposure
changes as the compact survey network are used for fitting and calibration.
Quantised taps are a temporary cache. No upstream tensor is distributed.
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
from time import perf_counter

import numpy as np
from city_survey import all_records
from fused_maps import DEST, ROOT, TILES, VIEW, digest, read
from PIL import Image
from sweep_inputs import appearance

from bevflight.report import dumps

OUT = DEST / "distil"
SPLITS = ("training", "review", "transfer")
SIZES = ("small", "base", "large")


def sources(a):
    if a.split == "transfer":
        from transfer_lock import frozen
        from transfer_survey import OUT as LOG

        frozen()
        rows = read(LOG)
        return {k: (a.storage / "transfer/survey", row) for k, row in rows.items()}
    records = all_records()
    return {
        k: (a.storage / folder, row)
        for k, (folder, row) in sorted(records.items())
        if (k in TILES) == (a.split == "training")
    }


def description(folder, tile, view):
    return folder / (tile + "-" + view + ".npy")


def cache(a):
    from chart_features import descriptors

    from bevflight.vision.runtime import setup, used_mib
    from bevflight.vision.transfer import DepthEncoder

    dev = setup(a.device, memory_gib=a.memory_gib)
    encoder = DepthEncoder(a.encoder, 14).eval()
    if a.size != encoder.size:
        raise ValueError("unmatched upstream checkpoint")
    if not a.full:
        encoder.half()
    encoder.to(dev)
    folder = a.storage / "tokens" / a.size
    folder.mkdir(exist_ok=True, parents=True)
    spec = dict(
        upstream=encoder.digest,
        model=a.size,
        device=dev,
        layers=list(encoder.indices),
        dims=encoder.dim * 4,
        fp16=not a.full,
        batch=a.batch,
        views=list(VIEW),
        note="Depth Anything V2 descriptors from RGB-only survey mosaic. Four taps, grid aligned. Temporary local cache.",
    )
    records = sources(a)
    if len(records) != dict(training=19, review=55, transfer=24)[a.split]:
        raise ValueError("split drift")
    for i, (tile, (source, row)) in enumerate(records.items(), 1):
        image = source / tile / "mosaic.jpg"
        if row["rgb_sha256"] != digest(image):
            raise ValueError("wrong captured image")
        with Image.open(image) as im:
            rgb = np.asarray(im.convert("RGB"))
        if rgb.shape != (2000, 2000, 3):
            raise ValueError("unexpected scale")
        card = folder / (tile + ".json")
        data = dict(spec=spec, rgb=row["rgb_sha256"], files={}, seconds={}, memory_mib={})
        past = read(card) if card.is_file() and a.resume else None
        for view in VIEW:
            path = description(folder, tile, view)
            if (
                past
                and past["spec"] == spec
                and past["rgb"] == data["rgb"]
                and view in past["files"]
                and path.is_file()
                and digest(path) == past["files"][view]
            ):
                for name in ("files", "seconds", "memory_mib"):
                    data[name][view] = past[name][view]
                continue
            start = perf_counter()
            taps = descriptors(encoder, appearance(rgb, tile, view), a.batch)
            if taps.shape != (200, 200, spec["dims"]) or taps.dtype != np.int8:
                raise ValueError("unexpected descriptor layout")
            np.save(path, np.ascontiguousarray(taps), allow_pickle=False)
            del taps
            data["files"][view] = digest(path)
            data["seconds"][view] = round(perf_counter() - start, 4)
            data["memory_mib"][view] = used_mib(dev)
            card.write_text(dumps(data) + "\n")
        print(
            i,
            a.split,
            a.size,
            dev,
            tile,
            round(sum(data["seconds"].values()), 2),
            max(data["memory_mib"].values()),
            flush=True,
        )
        del rgb
        gc.collect()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage", type=Path, default=ROOT / "runs")
    p.add_argument("--encoder", type=Path, required=True)
    p.add_argument("--split", choices=SPLITS, required=True)
    p.add_argument("--size", choices=SIZES, required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--memory-gib", type=float, default=2.4)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--full", action="store_true")
    p.add_argument("--resume", action="store_true")
    cache(p.parse_args())
