"""Score the same independent, non-anchor pixels through every depth model.

The full neutral scan is always scored, including frames after a hypothetical
turn. This measures camera geometry. It does not measure navigation success.
The matched subset holds the compact model's support fixed, including under
a counterfactual hard attraction to the first predicted height column.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from air_io import Source
from air_pairs import KIT, OUT, ROOT, Request, digest, order_path, plans, read, unpack

from bevflight.model import Grid
from bevflight.report import dumps
from bevflight.vision.ground_pair import paint, project
from bevflight.vision.pixel_head import Residual, features
from bevflight.vision.rig_pair import CROPS, CausalRig, body_lift, full_rig
from bevflight.vision.urban import Networks
from bevflight.zurich import INDEX

STUDENTS = ("image", "range", "attention")
METHODS = ("compact", *STUDENTS)
PHYSICAL = (*METHODS, "pull")
CHANNELS = ("all", "boxed", "matched")
# An overflow bin above 300 m rarely affects the quantiles. Never clip the MAE.
BINS = 12001
PER_M = 40


def source_id(data):
    return hashlib.sha256(dumps(data, compact=True).encode()).hexdigest()


def student(k):
    return KIT / "paired" / k / "head.onnx"


def model_id(modes):
    files = [student(k) for k in modes] + sorted((KIT / "compact").glob("*.onnx"))
    files += [
        Path(__file__).resolve(),
        ROOT / "tools/air_io.py",
        ROOT / "tools/pair_boxes.py",
        ROOT / "src/bevflight/vision/ground_pair.py",
        ROOT / "src/bevflight/vision/rig_pair.py",
        ROOT / "src/bevflight/vision/pixel_head.py",
    ]
    return {str(f.relative_to(ROOT)): digest(f) for f in files}


def allocate(n):
    return {
        "confusion": np.zeros((2, n, 7, 7), np.int64),
        "stats": np.zeros((2, 3, n + 1, 7), np.float64),
        "distance": np.zeros((2, 3, n + 1, BINS), np.int64),
        "counts": np.zeros((2, 10), np.int64),
    }


def include(arr, cam, group, k, dz, scale, z):
    if not len(z):
        return
    err = dz * scale
    if not np.isfinite(err).all() or not np.all(z > 0):
        raise ValueError("invalid camera depth")
    arr["stats"][cam, group, k] += [
        len(z),
        np.sum(dz / z, dtype=float),
        np.sum(dz, dtype=float),
        np.sum(err, dtype=float),
        np.sum(err <= 2.5),
        np.sum(err <= 5.0),
        np.sum(err <= 10.0),
    ]
    ids = np.minimum(np.rint(err * PER_M).astype(int), BINS - 1)
    arr["distance"][cam, group, k] += np.bincount(ids, minlength=BINS)


def score(arr, c, cam, z, raw_kind, cue, boxes, cloud, predictions):
    """The reference is only used here after predictions for this pose have been fixed."""
    v, u = np.mgrid[:96, :96]
    anchor = (u % 8 == 4) & (v % 8 == 4)
    kind = np.where(z > 0, INDEX[raw_kind], 6).astype(np.int32)
    strength, _ = paint(boxes, cue)
    covered = strength >= 0.015
    visible = z > 0
    valid = visible & ~anchor
    hit = visible & (raw_kind == cue)
    boxed = covered & hit & ~anchor
    k, j = cloud.pixel.T // 5
    shared = hit[j, k] & ~anchor[j, k] & (cloud.box > 0.012) & (cloud.image_prob > 0.30)
    matched = np.zeros_like(valid)
    matched[j[shared], k[shared]] = True
    if matched.sum() != shared.sum():
        raise ValueError("repeated pixel")
    # The cameras are co-located. The Jacobian norm here equals Euclidean
    # 3-D error per metre of optical Z error in either the body or world frame.
    xy2 = (u * 5 + 2 - cam.centre[0]) ** 2 + (v * 5 + 2 - cam.centre[1]) ** 2
    scale = np.sqrt(1 + xy2 / cam.focal**2)
    centres = np.zeros_like(valid)
    for box in boxes:
        if box.kind != cue or box.score < 0.015:
            continue
        left, t, r, b = box.xyxy
        centres[min(95, int((t + b) / 10)), min(95, int((left + r) / 10))] = True
    arr["counts"][c] += [
        1,
        visible.sum(),
        valid.sum(),
        hit.sum(),
        covered.sum(),
        (covered & hit).sum(),
        boxed.sum(),
        shared.sum(),
        centres.sum(),
        (centres & hit).sum(),
    ]
    for n, (labels, depth) in enumerate(predictions):
        ids = (kind * 7 + labels[c]).ravel()
        arr["confusion"][c, n] += np.bincount(ids, minlength=49).reshape(7, 7)
        for g, mask in enumerate((valid, boxed, matched)):
            dz = np.abs(depth[c, mask].astype(float) - z[mask])
            include(arr, c, g, n, dz, scale[mask], z[mask])
    y, x = j[shared], k[shared]
    include(
        arr, c, 2, len(predictions), abs(cloud.mixed_z[shared] - z[y, x]), scale[y, x], z[y, x]
    )


def case(folder, key, spec, model, refiners, stamp, path):
    req = Request.from_json(spec)
    source = Source(folder, key, spec)
    g = Grid(**source.index["grid"])
    sense = CausalRig(model, g)
    arr = allocate(len(refiners) + 1)
    for frame in source.index["frames"]:
        t = frame["t"]
        pose = unpack(frame["pose"])
        packet = source(pose, t)
        boxes = source.predict(packet.rgb)
        pred = sense.update(pose, t, packet)
        clouds = project(g, pose, pred, boxes, req.order.cue, pull=True)
        predictions = [(pred.probability.argmax(1), pred.depth)]
        if refiners:
            x = features(g, pose, packet, pred)
            for net in refiners:
                logits, d, _ = net.infer(x)
                predictions.append((logits.argmax(1), d[:, 0]))
        reference = folder / "reference" / key / frame["shutter"]
        if digest(reference) != frame["audit"]:
            raise ValueError("changed dense check")
        with np.load(reference) as a:
            z, kind = a["z"], a["kind"]
        for i, cam in enumerate(full_rig(pose)):
            r = clouds[i]
            uv, depths = cam.project(r.world)
            if not (
                np.allclose(uv, r.pixel)
                and np.allclose(depths, r.mixed_z)
                and np.allclose(body_lift(pose, cam, r.pixel, depths), r.body)
            ):
                raise ValueError("inconsistent camera convention")
            score(arr, i, cam, z[i], kind[i], req.order.cue, boxes[i], r, predictions)
    np.savez_compressed(path, stamp=stamp, **arr)
    return arr


def metrics(x, bins):
    n, rel, dz, d, a, b, c = x
    if bins.sum() != n or not n >= b >= a >= 0 or not n >= c >= b:
        raise ValueError("inconsistent counts")
    if not n:
        return {"n": 0}
    cdf = bins.cumsum()

    def quantile(f):
        j = np.searchsorted(cdf, f * n)
        return float(j / PER_M) if j < BINS - 1 else None

    return dict(
        n=int(n),
        absrel=rel / n,
        mae_z=dz / n,
        mae_3d=d / n,
        p50=quantile(0.5),
        p90=quantile(0.9),
        within_2_5=a / n,
        within_5=b / n,
        within_10=c / n,
    )


def report(a, modes):
    result = {}
    for c, name in enumerate((*CROPS, "both")):
        counts, cm, stats, dist = (
            v[c] if c < 2 else v.sum(0)
            for v in (a["counts"], a["confusion"], a["stats"], a["distance"])
        )
        labels = {}
        for k, method in enumerate(modes):
            y = cm[k]
            diag = np.diag(y)
            scores = diag / np.maximum(1, y.sum(0) + y.sum(1) - diag)
            labels[method] = dict(confusion=y, iou=scores, miou=float(scores[:6].mean()))
            if y.sum() != counts[0] * 96 * 96:
                raise ValueError("missing labels")
        views = {}
        for i, channel in enumerate(CHANNELS):
            methods = modes if i != 2 else modes + ("pull",)
            views[channel] = {
                method: metrics(stats[i, k], dist[i, k]) for k, method in enumerate(methods)
            }
            if {q["n"] for q in views[channel].values()} != {counts[(2, 6, 7)[i]]}:
                raise ValueError("mismatched denominators")
        result[name] = dict(
            views=counts[0],
            visible=counts[1],
            eligible=counts[2],
            cue_pixels=counts[3],
            in_box=counts[4],
            correct=counts[5],
            centres=counts[8],
            correct_centres=counts[9],
            labels=labels,
            **views,
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage", type=Path, required=True)
    p.add_argument("--split", choices=("pilot", "review", "transfer"), default="pilot")
    p.add_argument("--check", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    if args.split == "transfer":
        from transfer_paired import draw

        cases = draw()
    else:
        cases = plans(args.split)
    folder = order_path(args.storage, args.split)
    if args.quick and args.split != "pilot":
        raise ValueError("development scans only")
    output = OUT / (args.split + "-rays.json")
    refiners = () if args.quick else STUDENTS
    modes = ("compact", *refiners)
    manifest = model_id(refiners)
    path = folder / ("ray-check" if args.quick else "ray-accuracy")
    path.mkdir(exist_ok=True, parents=True)
    if not args.check:
        net = Networks(KIT / "compact")
        heads = [Residual(student(k)) for k in refiners]
    total = allocate(len(modes))
    data = {}
    for i, (key, spec) in enumerate(cases.items(), 1):
        if args.quick and i > 1:
            break
        file = path / (key + ".npz")
        signature = source_id(
            [
                manifest,
                key,
                spec,
                digest(folder / "index" / (key + ".json")),
                digest(folder / "boxes-mps" / (key + ".json")),
            ]
        )
        if args.check or (args.resume and file.exists()):
            with np.load(file) as q:
                if str(q["stamp"]) != signature:
                    raise ValueError("changed measurements or weights")
                a = {k: q[k] for k in total}
        else:
            a = case(folder, key, spec, net, heads, signature, file)
        result = report(a, modes)
        data[key] = dict(stamp=signature, **{k: result[k]["matched"] for k in CROPS})
        for k in total:
            total[k] += a[k]
        print(
            i,
            key,
            result["both"]["views"],
            data[key]["front"]["compact"]["n"],
            data[key]["down"]["compact"]["n"],
            flush=True,
        )
    joined = report(total, modes)
    for cam in CROPS:
        print(cam, joined[cam]["matched"], flush=True)
    if args.quick:
        return
    content = dict(
        split=args.split,
        sources=manifest,
        cases=data,
        metrics=joined,
        distance="Euclidean metres along the ray. Quantiles rounded into 0.025 m bins.",
        all="Every first surface in the neutral scan except the sparse anchors.",
        boxed="Same true cue class, non-anchor, box weight >= 0.015, no prediction filter.",
        matched="Same cue class off-anchor, compact p > .30, box > .012, valid pulled column.",
        labels="6-class macro IoU. Unknown pixels count in false positives and negatives.",
        centres="Distinct 5-pixel centres of cue boxes scoring at least 0.015.",
    )
    if args.check:
        if read(output) != json.loads(dumps(content)):
            raise ValueError("changed report")
    else:
        output.write_text(dumps(content) + "\n")


if __name__ == "__main__":
    main()
