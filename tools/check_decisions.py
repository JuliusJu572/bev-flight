"""Audit the displayed camera rays using the Python standard library.

Pass one comparison exported by the viewer or run without arguments to
inspect all seven case files. No JavaScript is executed. This checks
internal consistency. It cannot recover a detector run or independently
establish the class of an object from a WebP preview.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from check_landmark import attitude, dot, lift, same, weighted

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "reports/paired/decisions.json"
CAMERAS = ("front", "down")


def pixel_box(frame, r):
    i = r["box"]
    if i < 0:
        if i != -1 or r["label"] or r["weight"] or r["supported"]:
            raise ValueError("box with no source")
        return
    camera = CAMERAS.index(r["camera"])
    found = [b for b in frame["boxes"][camera] if b[0] == i]
    if len(found) != 1:
        raise ValueError("missing or ambiguous detector box")
    _, word, confidence, x, y, a, b = found[0]
    u, v = r["u"], r["v"]
    if not (word == r["label"] and x <= u <= a and y <= v <= b and 0.015 <= confidence <= 1):
        raise ValueError("box does not support the selected pixel")
    dx, dy = (2 * u - x - a) / (a - x), (2 * v - y - b) / (b - y)
    expected = confidence * (1 - (dx**2 + dy**2) / 4)
    if bool(r["supported"]) != (expected >= 0.015) or not math.isclose(
        expected, r["weight"], abs_tol=1e-8, rel_tol=1e-6
    ):
        raise ValueError("incorrect box weight")


def check_arm(frames, grid, arm):
    n = arm["n"]
    if not (0 < n <= len(frames) and n == len(arm["guard"]) and len(arm["sha"]) == 64):
        raise ValueError("invalid prefix")
    for i, f in enumerate(frames[:n]):
        rec = arm["track"][5 * i]
        if abs(rec[0] - i) > 1e-6 or len(f["sha"]) != 64:
            raise ValueError("incorrect time")
        same(rec[1:4], f["pose"]["position"], "camera vs recorded pose", 1e-4)
        if abs(math.sin((rec[4] - f["pose"]["yaw"]) / 2)) > 1e-5:
            raise ValueError("camera vs recorded yaw")
    mark = arm["point"]
    if not mark:
        if arm["steps"] or arm["rays"]:
            raise ValueError("no fix but turned")
        return {"poses": 0, "rays": 0, "boxed": 0}
    series = defaultdict(dict)
    refs = []
    points = []
    for r in arm["rays"]:
        t = r["time"]
        if not (int(t) == t and n - 6 <= t < n and t >= 0):
            raise ValueError("invalid exposure")
        frame = frames[int(t)]
        cam, u, v = r["camera"], r["u"], r["v"]
        if cam in series[t] or u % 5 != 2 or v % 5 != 2:
            raise ValueError("duplicate or unsampled pixel")
        pose = frame["pose"]
        rot = attitude(pose["yaw"], pose["pitch"], pose["roll"])
        ray = lift(cam, u, v, r["z_hat"])
        same(ray, r["frd"], "body coordinates")
        xyz = tuple(
            p + dot(axis, ray)
            for p, axis in zip(pose["position"], zip(*rot, strict=True), strict=True)
        )
        same(xyz, r["xyz"], "world coordinates")
        col, row = [
            math.floor((v0 - grid[axis]) / grid["cell"] + 0.5)
            for v0, axis in zip(xyz[:2], ("x0", "y0"), strict=True)
        ]
        if not (
            0 <= col < grid["width"]
            and 0 <= row < grid["height"]
            and row * grid["width"] + col == mark["cell"]
        ):
            raise ValueError("different BEV column")
        pixel_box(frame, r)
        score = r["quality"] * (0.05 + r["image"]) * (1 + min(1.0, r["weight"] / 0.08))
        series[t][cam] = (xyz, score)
        points.append(xyz)
        if r["z"]:
            ground = lift(cam, u, v, r["z"])
            ref = tuple(
                p + dot(axis, ground)
                for p, axis in zip(pose["position"], zip(*rot, strict=True), strict=True)
            )
            same(
                [math.dist(xyz, ref), math.dist(mark["point"], ref)],
                [r["error_m"], r["estimate_error_m"]],
                "surface checks",
            )
            refs.append(int(r["reference_class"]))
    if not (len(series) >= 3 and max(series) == n - 1 == arm["steps"][0][0]):
        raise ValueError("trigger time or pose count")
    # The proposal at the centre of the 2.5 m ball may not have
    # survived selection. The retained pixels must span at most 5 m.
    if any(math.dist(p, q) > 5.00001 for p in points for q in points):
        raise ValueError("excessive spatial spread")
    centres, weights, poses = [], [], []
    for t in sorted(series):
        p = frames[int(t)]["pose"]
        if any(math.dist(p["position"][:2], q) < 3 - 1.0e-8 for q in poses):
            raise ValueError("duplicate pose")
        poses.append(p["position"][:2])
        location, support = zip(*series[t].values(), strict=True)
        centres.append(weighted(location, support))
        weights.append(max(support))
    median = tuple(statistics.median(v) for v in zip(*centres, strict=True))
    robust = [
        w / max(1.0, math.dist(c, median) / 3.0) for w, c in zip(weights, centres, strict=True)
    ]
    fixed = weighted(centres, robust)
    last = frames[n - 1]["pose"]
    delta = [x - y for x, y in zip(fixed, last["position"], strict=True)]
    body = [dot(axis, delta) for axis in attitude(last["yaw"], last["pitch"], last["roll"])]
    same(fixed, mark["point"], "fused point")
    same(body, mark["body"], "final body coordinates")
    boxed = sum(r["supported"] for r in arm["rays"])
    if (arm["mode"] in ("pair", "front", "down") and not boxed) or (
        arm["mode"] == "dense" and boxed
    ):
        raise ValueError("box policy")
    return dict(
        poses=len(series),
        rays=len(points),
        boxed=boxed,
        classes=refs,
        front=sum(r["camera"] == "front" for r in arm["rays"]),
        body=[round(x, 7) for x in body],
        at=n - 1,
        errors=[r["error_m"] for r in arm["rays"]],
        offsets=[r["estimate_error_m"] for r in arm["rays"]],
    )


def check(path: Path):
    raw = path.read_bytes()
    wrapped = path.suffix == ".js"
    if wrapped:
        if not (raw.startswith(b"addTrace(") and raw.endswith(b");\n")):
            raise ValueError("not a data record")
        data = json.loads(raw[9:-3])
        frames = data["series"]
        arms = data["arms"].items()
    else:
        data = json.loads(raw)
        frames = data["original"]
        arms = [(r["name"], r) for r in data["arms"]]
    if len(arms) != (22 if wrapped else 2):
        raise ValueError("comparison size")
    stats = {}
    for name, arm in arms:
        result = check_arm(frames, data["grid"], arm)
        stats[name] = dict(**result, status=arm["reason"], trace=arm["sha"], frames=arm["n"])
    return dict(
        key=data["key"],
        arms=stats,
        sha=hashlib.sha256(raw).hexdigest(),
        visibility=data["visibility"],
        decisions=dict(Counter(a["reason"] for _, a in arms)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?")
    parser.add_argument("--write", action="store_true", help="Record the complete audit.")
    args = parser.parse_args()
    if args.path:
        if args.write:
            parser.error("--write must inspect all seven cases")
        print(json.dumps(check(args.path), indent=2))
        return
    items = {}
    for p in sorted((ROOT / "docs/decisions").glob("new_*.js")):
        item = check(p)
        if item["key"] != p.stem:
            raise ValueError("wrong launch")
        items[p.stem] = item
    if len(items) != 7:
        raise ValueError("expected seven examples")
    arms = [a for case in items.values() for a in case["arms"].values()]
    summary = dict(
        cases=len(items),
        comparisons=len(arms),
        rays=sum(a["rays"] for a in arms),
        poses=sum(a["poses"] for a in arms),
        boxed=sum(a["boxed"] for a in arms),
    )
    report = dict(summary=summary, rows=items)
    if args.write:
        SUMMARY.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    elif json.loads(SUMMARY.read_bytes()) != report:
        raise ValueError("audit differs")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
