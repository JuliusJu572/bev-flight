"""Read frozen posterior tensors, then open the five geographic references.

Every score uses the exact same observed columns. The conditional water
score sees only true water. The end-to-end eight-class score also counts
missed water and spurious subtypes on land. Report both. Canton-only ignores
the RGB perturbations. ECE is top-label confidence with 15 equal-width bins.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np
from city_survey import settings
from forecast_alignment import ARMS, INDEX, MANIFEST, predictions
from fused_maps import (
    CLASSES,
    DEST,
    MODES,
    OUT,
    OUTPUT,
    TILES,
    TYPES,
    VIEW,
    design,
    digest,
    read,
)
from hydrography import PANELS, locations

from bevflight.report import dumps
from bevflight.vision.alignment import WATER_INDEX, AlignedMap, pack_typed, unpack_typed
from bevflight.zurich import INDEX as CLASS

SUMMARY = DEST / "quality.json"
SIDE = 200
ORDER = [0, 1, 2, 4, 5]
LABELS = [CLASSES[i] for i in ORDER] + list(TYPES)
BINS = 15


def stats(cm):
    cm = np.asarray(cm, dtype=np.int64)
    total = cm.sum(1)
    tp = cm.diagonal()
    union = total + cm.sum(0) - tp
    iou = tp / np.maximum(1, union)
    return dict(
        confusion=cm.tolist(),
        support=total.tolist(),
        iou=[float(q) if n else None for q, n in zip(iou, total, strict=True)],
        miou=float(iou[total > 0].mean()) if total.any() else None,
        accuracy=float(tp.sum() / total.sum()) if total.any() else None,
    )


def confusion(y, q, k):
    if y.ndim != 1 or q.shape != y.shape:
        raise ValueError("inconsistent predictions")
    return np.bincount(y.astype(np.int64) * k + q, minlength=k * k).reshape(k, k)


def probability_score(y, p):
    if (
        p.shape[0] != len(y)
        or p.ndim != 2
        or not np.isfinite(p).all()
        or p.min(initial=0) < 0
        or np.abs(p.sum(-1) - 1).max(initial=0) > 2e-5
    ):
        raise ValueError("invalid probability tensor")
    pred = p.argmax(-1)
    truth = p[np.arange(len(y)), y].astype(float)
    confidence = p[np.arange(len(y)), pred].astype(float)
    bins = np.clip((BINS * confidence).astype(np.int32), 0, BINS - 1)
    return dict(
        cm=confusion(y, pred, p.shape[-1]),
        log=float(-np.log(truth.clip(1e-8)).sum()),
        brier=float(np.sum(1.0 - 2 * truth + np.square(p).sum(-1, dtype=float))),
        counts=np.bincount(bins, minlength=BINS),
        confidence=np.bincount(bins, weights=confidence, minlength=BINS),
        right=np.bincount(bins, weights=pred == y, minlength=BINS),
    )


def combined(rows):
    cm = sum(f["cm"] for f in rows)
    n = int(cm.sum())
    out = stats(cm)
    if not n:
        return {**out, "cells": 0, "nll": None, "brier": None, "ece": None}
    delta = sum(f["right"] - f["confidence"] for f in rows)
    return dict(
        **out,
        cells=n,
        nll=sum(f["log"] for f in rows) / n,
        brier=sum(f["brier"] for f in rows) / n,
        ece=float(np.sum(np.abs(delta)) / n),
        calibration={
            k: sum(f[k] for f in rows).tolist() for k in ("counts", "confidence", "right")
        },
    )


def eight(y, sub, p, types):
    water = y == WATER_INDEX
    full_y = np.where(y > WATER_INDEX, y - 1, y)
    full_y[water] = sub[water] + 4
    return full_y, np.column_stack([p[:, ORDER], types])


def measure(y, sub, q, mask):
    observed = q[mask]
    broad = observed[:, :6]
    main = probability_score(y, broad)
    if observed.shape[-1] == 6:
        return dict(main=main)
    typed = observed[:, 6:]
    water = y == WATER_INDEX
    if not np.array_equal(water, sub > 0) or sub.max(initial=0) > 3:
        raise ValueError("incomplete water references")
    total = typed[water].sum(1, keepdims=True)
    conditional = np.divide(
        typed[water], total, out=np.full_like(typed[water], 1.0 / 3), where=total > 0
    )
    on_water = probability_score(sub[water] - 1, conditional)
    full_y, full_p = eight(y, sub, broad, typed)
    end_to_end = probability_score(full_y, full_p)
    packed = pack_typed(q[..., :6], q[..., 6:], mask)
    restored, part, again = unpack_typed(packed)
    if not np.array_equal(again, mask):
        raise ValueError("archive changed the seen mask")
    p6 = restored[mask]
    _, p8 = eight(y, sub, p6, part[mask])
    changes = np.array(
        [
            np.count_nonzero(p6.argmax(1) != broad.argmax(1)),
            np.count_nonzero(p8.argmax(1) != full_p.argmax(1)),
        ]
    )
    return dict(
        main=main,
        on_water=on_water,
        end_to_end=end_to_end,
        stored=probability_score(y, p6),
        stored_eight=probability_score(full_y, p8),
        flips=changes,
    )


def collapse(items):
    result = {}
    for name in items[0]:
        if name == "flips":
            result[name] = sum(x[name] for x in items).tolist()
        else:
            result[name] = combined([x[name] for x in items])
    return result


def evaluate(a):
    from bevflight.vision.city_renderer import load_mesh_tile

    forecasts = read(INDEX)
    inputs = read(MANIFEST)
    cache = a.storage / "alignment"
    hierarchy = {mode: AlignedMap(OUTPUT / mode / "maps") for mode in MODES}
    cells = defaultdict(dict)
    split = {k: a for k, (a, _) in locations().items() if k not in TILES}
    source = OUT / "subtypes.npz"
    scores = {}
    for i, (key, region) in enumerate(sorted(split.items()), 1):
        root = getattr(a, region)
        if digest(root / key / "reference.npz") != locations()[key][1]:
            raise ValueError("reference changed")
        mesh = load_mesh_tile(root, key, render=False)
        with np.load(source, allow_pickle=False) as f:
            sub = f[key]
        y = CLASS[mesh.semantic]
        if sub.shape != (SIDE, SIDE) or y.shape != sub.shape:
            raise ValueError("bad reference window")
        target = cache / "evaluation" / (key + ".npz")
        if digest(target) != inputs["inputs"][key]["file"]:
            raise ValueError("different observed area")
        with np.load(target, allow_pickle=False) as f:
            seen = f["seen"]
        if (
            seen.dtype != bool
            or not seen.any()
            or seen.shape != sub.shape
            or seen.sum() != inputs["inputs"][key]["observed"]
        ):
            raise ValueError("unexpected observation mask")
        scores[key] = dict(region=region, seen=int(seen.sum()), scores={})
        for mode in ARMS:
            path = cache / "predicted" / mode / (key + ".npz")
            row = forecasts["predictions"][mode]["tiles"][key]
            if digest(path) != row["sha256"]:
                raise ValueError("forecast changed after inference")
            with np.load(path, allow_pickle=False) as f:
                q = f["posterior"]
                if not np.array_equal(f["seen"], seen):
                    raise ValueError("paired masks differ")
            dim = 6 if mode == "relief" else 9
            if q.shape != (len(VIEW), SIDE, SIDE, dim) or q.dtype != np.float32:
                raise ValueError("bad tensor")
            if mode in MODES:
                saved = hierarchy[mode].read(key)
                clean = unpack_typed(pack_typed(q[0, ..., :6], q[0, ..., 6:], seen))
                if not all(np.array_equal(p, v) for p, v in zip(saved, clean, strict=True)):
                    raise ValueError("inconsistent released map")
            scores[key]["scores"][mode] = {}
            for variant, prob in zip(VIEW, q, strict=True):
                m = measure(y[seen], sub[seen], prob, seen)
                cells[mode, variant][key] = m
                scores[key]["scores"][mode][variant] = {
                    name: stats(v["cm"])["miou"] for name, v in m.items() if name != "flips"
                }
        if i % 5 == 0:
            print(i, key, flush=True)
    areas = {"all": sorted(split)}
    areas.update({a: sorted(k for k, v in split.items() if v == a) for a in PANELS})
    summaries = {
        region: {
            mode: {view: collapse([cells[mode, view][k] for k in keys]) for view in VIEW}
            for mode in ARMS
        }
        for region, keys in areas.items()
        if keys
    }
    return dict(
        forecasts=digest(INDEX),
        subtypes_sha256=digest(source),
        design=design(),
        areas=areas,
        count=len(split),
        observed=sum(x["seen"] for x in scores.values()),
        classes=LABELS,
        metric="Observed cells pooled per region. mIoU over classes with positive reference support. Brier sums errors across classes per cell. ECE uses 15 equal-width top-confidence bins. NLL clips at 1e-8.",
        caveats="On_water conditions on a true water cell. End_to_end requires water detection as well as the correct type. The two geographic inventories can share provenance and dates can differ. Neither is manual truth.",
        summary=summaries,
        tiles=scores,
    )


def validate(report):
    if report["forecasts"] != digest(INDEX) or report["subtypes_sha256"] != digest(
        OUT / "subtypes.npz"
    ):
        raise ValueError("forecast or evaluation source changed")
    if set(report["tiles"]) != set(locations()) - set(TILES) or report["count"] != 55:
        raise ValueError("unexpected study group")
    for mode, views in report["summary"]["all"].items():
        for view, value in views.items():
            for name, m in value.items():
                if name == "flips":
                    continue
                if m["cells"] != report["observed"] and name != "on_water":
                    raise ValueError("inconsistent score denominator")
                if m["miou"] != stats(m["confusion"])["miou"]:
                    raise ValueError("mean differs from raw counts")
            print(
                mode,
                view,
                *(
                    round(value[k]["miou"], 5)
                    for k in ("main", "on_water", "end_to_end", "stored")
                    if k in value
                ),
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    settings(p)
    p.add_argument("--check", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    predictions(a.storage / "alignment", check=True)
    if a.check:
        report = read(SUMMARY)
        if a.verify and report != json.loads(dumps(evaluate(a))):
            raise ValueError("stored metrics differ from the new evaluation")
    else:
        report = evaluate(a)
    validate(report)
    if not a.check:
        SUMMARY.write_text(dumps(report) + "\n")


if __name__ == "__main__":
    main()
