"""Freeze calibrated urban predictions before any reference labels are loaded."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from forecast_alignment import MANIFEST, load_input
from fused_maps import DEST, OUTPUT, ROOT, TILES, VIEW, digest, read
from hydrography import locations
from score_alignment import SUMMARY, stats

from bevflight.report import dumps
from bevflight.vision.alignment import FORMAT, NAMES, pack_typed
from bevflight.vision.shore import SPECIALISTS, ShoreMap
from bevflight.zurich import IDS

DIR = DEST / "shore"
INDEX = DIR / "forecasts.json"


def predictor(file):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    engine = ort.InferenceSession(str(file), opts, providers=["CPUExecutionProvider"])

    def run(x):
        if (
            x.shape != (len(VIEW), 44, 200, 200)
            or x.dtype != np.float16
            or not np.isfinite(x).all()
        ):
            raise ValueError("wrong flight input")
        rows = []
        for view in x:
            outputs = engine.run(None, {"features": view[None].astype(np.float32)})
            pred = np.concatenate(outputs, axis=1)[0].transpose(1, 2, 0)
            if not np.isfinite(pred).all() or pred.shape != (200, 200, 9):
                raise ValueError("invalid probability")
            rows.append(pred)
        return np.stack(rows)

    return run


def select():
    # Mean 3-class IoU on the separate calibration area, before scoring.
    # Pixel and object heads do not depend on image exposure at all.
    table = {}
    for mode in SPECIALISTS:
        report = read(DEST / (mode + "-training.json"))
        row = report["history"][report["model"]["epoch"] - 1]
        quality = stats(row["quality"]["confusion"])
        score = float(np.mean(quality["iou"][1:]))
        if not np.isclose(row["score"], score):
            raise ValueError("selection changed")
        table[mode] = score
    return dict(score=table, chosen=max(table, key=table.get))


def forecast(cache, check=False, verify=False):
    manifest = read(MANIFEST)
    group = sorted(set(locations()) - set(TILES))
    if len(group) != 55 or sorted(manifest["inputs"]) != group:
        raise ValueError("wrong assessment group")
    summary = dict(
        source=digest(MANIFEST),
        earlier=digest(SUMMARY),
        note="Same 55 tiles and existing evidence. This development pass follows inspection of errors on earlier versions.",
        selection=select(),
        samples={},
    )
    if check:
        old = read(INDEX)
    else:
        DIR.mkdir(exist_ok=True, parents=True)
    for mode in SPECIALISTS:
        folder = OUTPUT / mode
        exported = folder / "maps"
        path = cache / "predicted" / mode
        graph = folder / "prob.onnx"
        model = read(folder / "model.json")
        if (
            model["onnx_sha256"] != digest(graph)
            or model != read(DEST / (mode + "-training.json"))["model"]
        ):
            raise ValueError("different model")
        base = dict(
            format=FORMAT,
            mode=mode,
            class_ids=IDS.tolist(),
            subtypes=list(NAMES),
            view=VIEW[0],
            onnx_sha256=digest(graph),
            source_sha256=digest(MANIFEST),
            tiles={},
        )
        records = {}
        if not check:
            path.mkdir(parents=True, exist_ok=True)
            exported.mkdir(parents=True, exist_ok=True)
        if not check or verify:
            run = predictor(graph)
        for i, key in enumerate(group, 1):
            source = manifest["inputs"][key]
            raw = path / (key + ".npz")
            share = exported / (key + ".npz")
            if not check or verify:
                x, seen = load_input(cache, key, source)
                forecast = run(x)
                saved = pack_typed(forecast[0, ..., :6], forecast[0, ..., 6:], seen)
                if not check:
                    np.savez(raw, posterior=forecast, seen=seen)
                    np.savez_compressed(share, data=saved)
                else:
                    with np.load(raw, allow_pickle=False) as tensors:
                        np.testing.assert_array_equal(forecast, tensors["posterior"])
                        np.testing.assert_array_equal(seen, tensors["seen"])
                    with np.load(share, allow_pickle=False) as tensors:
                        np.testing.assert_array_equal(saved, tensors["data"])
                records[key] = digest(raw)
            else:
                records[key] = old["samples"][mode]["logs"][key]
            base["tiles"][key] = dict(
                sha256=digest(share), bytes=share.stat().st_size, observed=source["observed"]
            )
            if i % 10 == 0 or i == len(group):
                print(mode, i, flush=True)
        if not check:
            (exported / "tiles.json").write_text(dumps(base) + "\n")
        prior = ShoreMap(exported)
        if prior.meta != base:
            raise ValueError("invalid specialist prior")
        for key, row in base["tiles"].items():
            if int(prior.read(key)[2].sum()) != row["observed"]:
                raise ValueError("observations missing")
        summary["samples"][mode] = dict(
            model=digest(folder / "model.json"),
            map=prior.digest,
            logs=records,
            bytes=sum(q["bytes"] for q in base["tiles"].values()),
        )
    if check:
        if old != json.loads(dumps(summary)):
            raise ValueError("different registered predictions")
    else:
        INDEX.write_text(dumps(summary) + "\n")
    print(summary["selection"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--cache", type=Path, default=ROOT / "runs/alignment")
    args = parser.parse_args()
    forecast(args.cache, args.check, args.verify)
