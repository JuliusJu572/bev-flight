"""Measure high-resolution RGB heads on exactly the same neutral camera rays.

Inference is causal. Reference first intersections are opened for scoring only
after all predictions for a given shutter have been computed. The compact
control and projected support are replicated in both scripts as a check.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from air_io import Source
from air_pairs import KIT, OUT, ROOT, Request, digest, order_path, plans, read, unpack
from paired_extension import locked
from ray_benchmark import (
    CHANNELS,
    STUDENTS,
    allocate,
    model_id,
    report,
    score,
    source_id,
    student,
)
from transfer_paired import draw, pick, write

from bevflight.model import Grid
from bevflight.vision.ground_pair import project
from bevflight.vision.pixel_head import features
from bevflight.vision.rig_pair import CausalRig, body_lift, full_rig
from bevflight.vision.square_head import load
from bevflight.vision.urban import Networks

EXTRA = ("square-native", "square-pupil")
MODES = ("compact", *STUDENTS, *EXTRA)
SEED = 24019
N = 4000


def infer(folder, key, spec, model, heads, stamp, path):
    request = Request.from_json(spec)
    source = Source(folder, key, spec)
    grid = Grid(**source.index["grid"])
    encoder = CausalRig(model, grid)
    arr = allocate(1 + len(heads))
    for frame in source.index["frames"]:
        pose = unpack(frame["pose"])
        packet = source(pose, frame["t"])
        boxes = source.predict(packet.rgb)
        pred = encoder.update(pose, frame["t"], packet)
        clouds = project(grid, pose, pred, boxes, request.order.cue, pull=True)
        predictions = [(pred.probability.argmax(1), pred.depth)]
        x = features(grid, pose, packet, pred)
        for net in heads:
            p, z, _ = net.predict(x, packet, pred.enabled)
            predictions.append((p.argmax(1), z))
        reference = folder / "reference" / key / frame["shutter"]
        if digest(reference) != frame["audit"]:
            raise ValueError("unrecognised reference")
        with np.load(reference, allow_pickle=False) as raw:
            z, kind = raw["z"], raw["kind"]
        for c, cam in enumerate(full_rig(pose)):
            ray = clouds[c]
            xy, d = cam.project(ray.world)
            if not (
                np.allclose(xy, ray.pixel)
                and np.allclose(d, ray.mixed_z)
                and np.allclose(body_lift(pose, cam, ray.pixel, d), ray.body)
            ):
                raise ValueError("failed camera round trip")
            score(arr, c, cam, z[c], kind[c], request.order.cue, boxes[c], ray, predictions)
    temp = path.with_suffix(".partial.npz")
    np.savez_compressed(temp, stamp=stamp, **arr)
    temp.replace(path)
    return arr


def checked(path, signature, n):
    result = allocate(n)
    with np.load(path, allow_pickle=False) as raw:
        if str(raw["stamp"]) != signature:
            raise ValueError("changed weights or frames " + str(path))
        for k in result:
            v = raw[k]
            if v.shape != result[k].shape or v.dtype != result[k].dtype:
                raise ValueError("unexpected histogram shape")
            result[k] = v
    return result


def join(original, extra):
    """Require identical counts, compact control and hard pull in the two passes."""
    for s in ("counts", "confusion", "stats", "distance"):
        x, y = original[s], extra[s]
        if s == "counts":
            identical = np.array_equal(x, y)
        elif s == "confusion":
            identical = np.array_equal(x[:, 0], y[:, 0])
        else:
            identical = np.array_equal(x[:, :, [0, -1]], y[:, :, [0, -1]])
        if not identical:
            raise ValueError("different evaluation pixels: " + s)
    both = {"counts": original["counts"]}
    for s in ("stats", "distance"):
        both[s] = np.concatenate((original[s][:, :, :-1], extra[s][:, :, 1:]), axis=2)
    both["confusion"] = np.concatenate((original["confusion"], extra["confusion"][:, 1:]), axis=1)
    return both


def ratios(stats, cm):
    """Evaluate grouped point estimates or batches of bootstrap replicates."""
    diag = np.diagonal(cm, axis1=-2, axis2=-1)
    iou = diag / np.maximum(1, cm.sum(-2) + cm.sum(-1) - diag)
    out = {"miou": iou[..., :6].mean(-1)}
    for g, name in enumerate(CHANNELS):
        n = stats[..., g, :, 0]
        for i, field in ((1, "absrel"), (3, "mae_3d"), (5, "within_5")):
            num = stats[..., g, :, i]
            out[name + "." + field] = np.divide(num, n, out=np.full_like(num, np.nan), where=n > 0)
    return out


def cluster_stats(grouped, winner):
    """Resample whole 1 km launch tiles. Never call adjacent rays independent."""
    groups = sorted(grouped)
    if len(groups) < 2:
        raise ValueError("need at least two tiles")
    stats = np.stack([grouped[k][0] for k in groups])
    cm = np.stack([grouped[k][1] for k in groups])
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), N)
    marginal = ratios(stats.sum(0), cm.sum(0))
    sampled = ratios(
        np.einsum("bt,tmij->bmij", weights, stats), np.einsum("bt,tijk->bijk", weights, cm)
    )
    per_tile = ratios(stats, cm)
    comparisons = [
        ("compact", "range"),
        ("image", "range"),
        ("range", winner),
        EXTRA,
        ("compact", winner),
    ]
    out = {}
    for a, b in comparisons:
        i, j = MODES.index(a), MODES.index(b)
        rows = {}
        for name, all_values in marginal.items():
            raw = sampled[name][:, j] - sampled[name][:, i]
            raw = raw[np.isfinite(raw)]
            change = per_tile[name][:, j] - per_tile[name][:, i]
            change = change[np.isfinite(change)]
            if not len(raw):
                rows[name] = {"n": 0}
                continue
            rows[name] = dict(
                delta=float(all_values[j] - all_values[i]),
                p025_p975=np.percentile(raw, (2.5, 97.5)).tolist(),
                resamples=len(raw),
                contributing_tiles=len(change),
                improved_tiles=int(
                    np.sum(change > 0 if name.endswith(("miou", "within_5")) else change < 0)
                ),
            )
        out[b + " minus " + a] = rows
    return dict(
        tiles=groups,
        seed=SEED,
        draws=N,
        contrasts=out,
        unit="Paired, percentile bootstrap of whole 1 km launch tiles, recomputing pooled metrics. Drop empty denominators only. Neighbouring tiles can still be correlated.",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage", type=Path, required=True)
    p.add_argument("--split", choices=("pilot", "review", "transfer"), required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--capture-only", action="store_true")
    a = p.parse_args()
    if a.split == "transfer":
        from transfer_lock import frozen

        frozen()
    version = locked("square")
    cases = draw() if a.split == "transfer" else plans(a.split)
    folder = order_path(a.storage, a.split)
    previous = model_id(STUDENTS)
    base = model_id(EXTRA)
    files = [Path(__file__).resolve(), ROOT / "src/bevflight/vision/square_head.py"]
    base.update({str(f.relative_to(ROOT)): digest(f) for f in files})
    path = folder / "square-accuracy"
    path.mkdir(exist_ok=True, parents=True)
    if not a.check:
        net = Networks(KIT / "compact")
        models = [load(student(k)) for k in EXTRA]
    total = allocate(len(MODES))
    by_tile = defaultdict(
        lambda: [np.zeros_like(total["stats"][0, :, :-1]), np.zeros_like(total["confusion"][0])]
    )
    rows = {}
    for i, (k, spec) in enumerate(cases.items(), 1):
        signatures = [
            k,
            spec,
            digest(folder / "index" / (k + ".json")),
            digest(folder / "boxes-mps" / (k + ".json")),
        ]
        fn = path / (k + ".npz")
        stamp = source_id([base, *signatures])
        if a.check or (a.resume and fn.exists()):
            new = checked(fn, stamp, len(EXTRA) + 1)
        else:
            new = infer(folder, k, spec, net, models, stamp, fn)
        if a.capture_only:
            print(a.split, i, k, "capture", flush=True)
            continue
        first = source_id([previous, *signatures])
        orig = checked(folder / "ray-accuracy" / fn.name, first, len(STUDENTS) + 1)
        x = join(orig, new)
        metrics = report(x, MODES)["both"]
        for name in total:
            total[name] += x[name]
        tile = spec["tile"]
        tiles = by_tile[tile]
        tiles[0] += x["stats"][:, :, :-1].sum(0)
        tiles[1] += x["confusion"].sum(0)
        rows[k] = dict(
            tile=tile,
            repeat=stamp,
            original=first,
            frames=metrics["views"] // 2,
            n=metrics["all"]["compact"]["n"],
            matched=metrics["matched"]["compact"]["n"],
        )
        print(a.split, i, k, rows[k]["matched"], flush=True)
    if a.capture_only:
        return
    baseline = read(OUT / (a.split + "-rays.json"))
    joined = report(total, MODES)
    import json

    from bevflight.report import dumps

    clean = json.loads(dumps(joined))
    for cam, values in baseline["metrics"].items():
        for field, v in values.items():
            if isinstance(v, dict):
                if any(clean[cam][field][j] != data for j, data in v.items()):
                    raise ValueError("changed control measurements")
            elif v != clean[cam][field]:
                raise ValueError("changed exposure counts")
    winner = pick()[1]
    result = dict(
        split=a.split,
        protocol=version,
        student=winner,
        inputs=base,
        cases=rows,
        metrics=joined,
        estimates=cluster_stats(by_tile, winner),
        definitions={
            k: baseline[k] for k in ("all", "boxed", "matched", "labels", "centres", "distance")
        },
        observation="mIoU includes the full 96x96 label plane. Depth and 3-D errors exclude sparse anchor pixels.",
    )
    write(OUT / (a.split + "-depth.json"), result, a.check)
    for key, v in joined["both"]["labels"].items():
        r = joined["both"]["all"][key]
        u = joined["both"]["matched"][key]
        print(
            key,
            *(
                round(x, 5)
                for x in (v["miou"], r["absrel"], r["mae_3d"], u["mae_3d"], u["within_5"])
            ),
        )


if __name__ == "__main__":
    main()
