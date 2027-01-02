"""Blind pass over the 55 survey flights excluded from alignment training.

The only data inputs are the registered flight tensors. There is no path for
a reference layer or a downstream task. Scoring is a separate command.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from fused_maps import (
    CHANNELS,
    DEST,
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
from hydrography import locations

from bevflight.report import dumps
from bevflight.vision.alignment import FORMAT, NAMES, AlignedMap, pack_typed
from bevflight.zurich import IDS

ARMS = ("relief", *MODES)
CUTS = {
    "relief": slice(0, CHANNELS),
    "patrol": slice(0, CHANNELS),
    "canton": slice(CHANNELS, WIDTH),
    "joint": slice(0, WIDTH),
}
INDEX = DEST / "forecasts.json"
MANIFEST = DEST / "evaluation-features.json"


def model_file(mode):
    folder = KIT / "sweeps" if mode == "relief" else OUTPUT
    return folder / mode / "prob.onnx"


def predictor(mode):
    import onnxruntime as ort

    graph = model_file(mode)
    model = read(graph.with_name("model.json"))
    if digest(graph) != model["onnx_sha256"]:
        raise ValueError("unregistered model")
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = settings.inter_op_num_threads = 1
    runtime = ort.InferenceSession(str(graph), settings, providers=["CPUExecutionProvider"])
    crop = CUTS[mode]

    def predict(features):
        result = []
        for view in features[: 1 if mode == "canton" else len(VIEW)]:
            batch = np.ascontiguousarray(view[None, crop], dtype=np.float32)
            out = runtime.run(None, {"features": batch})
            expected = 1 if mode == "relief" else 2
            if len(out) != expected or not all(np.isfinite(x).all() for x in out):
                raise ValueError("invalid forecast")
            result.append(np.concatenate(out, axis=1)[0].transpose(1, 2, 0))
        if mode == "canton":
            result *= len(VIEW)
        return np.stack(result)

    return predict


def load_input(cache, key, record):
    source = cache / "evaluation" / (key + ".npz")
    if digest(source) != record["file"]:
        raise ValueError("changed evaluation flight")
    with np.load(source, allow_pickle=False) as f:
        if set(f.files) != {"x", "seen"}:
            raise ValueError("unexpected input tensors")
        features, seen = f["x"], f["seen"]
    if (
        features.shape != (len(VIEW), WIDTH, 200, 200)
        or features.dtype != np.float16
        or not np.isfinite(features).all()
        or seen.shape != (200, 200)
        or seen.dtype != bool
        or int(seen.sum()) != record["observed"]
        or not np.all(features[:, CHANNELS:] == features[0, CHANNELS:])
    ):
        raise ValueError("invalid patrol features")
    return features, seen


def predictions(cache, *, check=False, verify=False):
    source = read(MANIFEST)
    keys = sorted(set(locations()) - set(TILES))
    if (
        len(keys) != 55
        or sorted(source["inputs"]) != keys
        or source["design"] != json.loads(dumps(design()))
    ):
        raise ValueError("changed study areas")
    meta = dict(
        evaluation_sha256=digest(MANIFEST),
        design=design(),
        predictions={},
        packs={},
    )
    if check:
        old = read(INDEX)
    for mode in ARMS:
        graph = model_file(mode)
        model_id = digest(graph)
        meta["predictions"][mode] = batch = dict(onnx_sha256=model_id, tiles={})
        folder = cache / "predicted" / mode
        shared = OUTPUT / mode / "maps"
        typed = mode in MODES
        if not check or verify:
            run = predictor(mode)
        if not check:
            folder.mkdir(exist_ok=True, parents=True)
            if typed:
                shared.mkdir(exist_ok=True, parents=True)
        archive = dict(
            format=FORMAT,
            mode=mode,
            class_ids=IDS.tolist(),
            subtypes=list(NAMES),
            view=VIEW[0],
            onnx_sha256=model_id,
            source_sha256=digest(MANIFEST),
            tiles={},
        )
        for i, key in enumerate(keys, 1):
            record = source["inputs"][key]
            raw = folder / (key + ".npz")
            path = shared / (key + ".npz")
            if check and not verify:
                entry = old["predictions"][mode]["tiles"][key]
            else:
                x, seen = load_input(cache, key, record)
                forecasts = run(x)
                if check:
                    with np.load(raw, allow_pickle=False) as f:
                        if not np.array_equal(forecasts, f["posterior"]) or not np.array_equal(
                            seen, f["seen"]
                        ):
                            raise ValueError("forecast changed on rerun")
                else:
                    np.savez(raw, posterior=forecasts, seen=seen)
                entry = dict(sha256=digest(raw), observed=int(seen.sum()))
                if typed:
                    p = forecasts[0]
                    data = pack_typed(p[..., :6], p[..., 6:], seen)
                    if check:
                        with np.load(path, allow_pickle=False) as f:
                            if not np.array_equal(data, f["data"]):
                                raise ValueError("archive changed on rerun")
                    else:
                        np.savez_compressed(path, data=data)
            if entry["observed"] != record["observed"]:
                raise ValueError("unequal observation masks")
            batch["tiles"][key] = entry
            if typed:
                archive["tiles"][key] = dict(
                    sha256=digest(path), bytes=path.stat().st_size, observed=record["observed"]
                )
            if i % 10 == 0 or i == len(keys):
                print(mode, i, flush=True)
        if typed:
            if not check:
                (shared / "tiles.json").write_text(dumps(archive) + "\n")
            reader = AlignedMap(shared)
            if reader.meta != archive:
                raise ValueError("invalid pack")
            for key, card in archive["tiles"].items():
                if card["observed"] != int(reader.read(key)[2].sum()):
                    raise ValueError("invalid survey mask")
            meta["packs"][mode] = dict(
                sha256=reader.digest, bytes=sum(f["bytes"] for f in archive["tiles"].values())
            )
    if check:
        if old != json.loads(dumps(meta)):
            raise ValueError("inconsistent alignment records")
    else:
        INDEX.write_text(dumps(meta) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "runs/alignment")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    predictions(args.cache, check=args.check, verify=args.verify)
