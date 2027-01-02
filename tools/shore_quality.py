"""Score full 8-way predictions, including small components and false alarms."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict

import numpy as np
from city_survey import settings
from forecast_alignment import INDEX as PREVIOUS
from fused_maps import OUT, OUTPUT, VIEW, digest, read
from hydrography import locations
from score_alignment import CLASS, LABELS, SUMMARY, collapse, measure, stats
from shore_maps import DIR, INDEX, SPECIALISTS, forecast

from bevflight.report import dumps
from bevflight.vision.alignment import AlignedMap
from bevflight.vision.shore import ShoreMap

DEST = DIR / "quality.json"
METHODS = ("patrol", "joint", "canton", *SPECIALISTS)


def fragments(geometry, matching):
    """Does each contiguous footprint touch any cell in the other mask?

    Not an object detector score. One connected prediction may span several
    marked fragments, and partial coverage can split one physical feature.
    """
    import cv2

    count, labels = cv2.connectedComponents(geometry.astype(np.uint8), connectivity=8)
    size = np.bincount(labels.ravel(), minlength=count)[1:]
    overlap = np.bincount(labels[matching].ravel(), minlength=count)[1:]
    small = size <= 12
    return Counter(
        components=len(size),
        overlap=int(np.sum(overlap > 0)),
        small=int(small.sum()),
        small_overlap=int(np.sum(small & (overlap > 0))),
        over_half=int(np.sum(2 * overlap >= size)),
    )


def mask_scores(label, pred):
    correct = int(np.sum(label & pred))
    return dict(
        target=fragments(label, pred),
        proposals=fragments(pred, label),
        cells=Counter(tp=correct, fp=int(pred.sum()) - correct, fn=int(label.sum()) - correct),
    )


def merged(values):
    counts = {k: dict(sum((v[k] for v in values), Counter())) for k in values[0]}
    tp, fp, fn = [counts["cells"].get(k, 0) for k in ("tp", "fp", "fn")]
    counts["precision"] = tp / max(1, tp + fp)
    counts["recall"] = tp / max(1, tp + fn)
    counts["iou"] = tp / max(1, tp + fp + fn)
    return counts


def score(a):
    from bevflight.vision.city_renderer import load_mesh_tile

    meta = read(INDEX)
    parent = read(SUMMARY)
    inputs = read(PREVIOUS)
    locations_by_tile = locations()
    cache = a.storage / "alignment"
    maps = {
        m: (ShoreMap if m in SPECIALISTS else AlignedMap)(OUTPUT / m / "maps") for m in METHODS
    }
    results = defaultdict(dict)
    shapes = defaultdict(list)
    tiles = {}
    with np.load(OUT / "subtypes.npz", allow_pickle=False) as raw:
        for i, (key, details) in enumerate(parent["tiles"].items(), 1):
            area, checksum = locations_by_tile[key]
            root = getattr(a, area)
            if area != details["region"] or digest(root / key / "reference.npz") != checksum:
                raise ValueError("different target")
            y = CLASS[load_mesh_tile(root, key, render=False).semantic]
            sub = raw[key]
            if not np.array_equal(y == 3, sub > 0):
                raise ValueError("incomplete subtype reference")
            tiles[key] = {}
            observed = None
            for method in METHODS:
                main, typed, seen = maps[method].read(key)
                if observed is None:
                    observed = seen
                if not np.array_equal(seen, observed) or seen.sum() != details["seen"]:
                    raise ValueError("unpaired reference masks")
                scores = np.concatenate([main[..., [0, 1, 2, 4, 5]], typed], axis=-1)
                prob = scores.argmax(2)
                shape = mask_scores((sub == 3) & seen, (prob == 7) & seen)
                shapes[method].append(shape)
                tiles[key][method] = dict(pool=shape["cells"])
                if method not in SPECIALISTS:
                    continue
                path = cache / "predicted" / method / (key + ".npz")
                if digest(path) != meta["samples"][method]["logs"][key]:
                    raise ValueError("input tensors changed")
                with np.load(path, allow_pickle=False) as f:
                    q = f["posterior"]
                    if not np.array_equal(seen, f["seen"]):
                        raise ValueError("unexpected visibility")
                for view, posterior in zip(VIEW, q, strict=True):
                    result = measure(y[seen], sub[seen], posterior, seen)
                    results[method, view][key] = result
                    tiles[key][method][view] = dict(
                        main=stats(result["main"]["cm"])["miou"],
                        end_to_end=stats(result["end_to_end"]["cm"])["miou"],
                    )
            if i % 10 == 0:
                print(i, key, flush=True)
    if parent["forecasts"] != digest(PREVIOUS) or not inputs["packs"]:
        raise ValueError("joint map version differs")
    groups = {
        area: {
            m: {v: collapse([results[m, v][k] for k in keys]) for v in VIEW} for m in SPECIALISTS
        }
        for area, keys in parent["areas"].items()
        if keys
    }
    return dict(
        earlier=digest(SUMMARY),
        forecasts=digest(INDEX),
        selection=meta["selection"],
        end_to_end=LABELS,
        observed=parent["observed"],
        summaries=groups,
        tiles=tiles,
        components="Within each tile over observed cells. Pool argmax in 8-way byte predictions. Overlap is at least one common cell, small is at most 12 visible cells. A component can be split by occlusion or a tile edge. Counts are not unique objects.",
        pools={m: merged(shapes[m]) for m in METHODS},
    )


def validate(report):
    if report["earlier"] != digest(SUMMARY) or report["forecasts"] != digest(INDEX):
        raise ValueError("incorrect version")
    original = read(SUMMARY)["summary"]["all"]
    for mode, stats_by_view in {**original, **report["summaries"]["all"]}.items():
        if mode not in METHODS:
            continue
        for view, row in stats_by_view.items():
            cells = row["main"]["cells"]
            if cells != report["observed"] or row["end_to_end"]["cells"] != cells:
                raise ValueError("denominator changed")
            if not np.isclose(
                row["end_to_end"]["miou"], stats(row["end_to_end"]["confusion"])["miou"]
            ):
                raise ValueError("incorrect summary")
            if view == "clean":
                if not np.isclose(row["stored_eight"]["iou"][-1], report["pools"][mode]["iou"]):
                    raise ValueError("archive disagrees with byte-level score")
                print(
                    mode,
                    *(round(row[k]["miou"], 5) for k in ("main", "on_water", "end_to_end")),
                    [round(v, 4) for v in row["end_to_end"]["iou"][-3:]],
                    report["pools"][mode]["cells"],
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    settings(parser)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    forecast(args.storage / "alignment", check=True)
    if args.check:
        report = read(DEST)
        if args.verify and json.loads(dumps(score(args))) != report:
            raise ValueError("derived metrics changed")
    else:
        report = score(args)
    validate(report)
    if not args.check:
        DEST.write_text(dumps(report) + "\n")
