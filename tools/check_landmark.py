"""Independently recover a target in the aircraft frame with only Python.

    python tools/check_landmark.py runs/rig
    python tools/check_landmark.py bev-flight-onboard.zip
    python check_landmark.py . --pixels

No ML framework, map, flight code or internet access is required. Checks
the logged camera geometry, pose time, selected box and fusion arithmetic.
It cannot tell whether the camera model classified the physical object
correctly. The separate live_reprojection.py performs that simulation test.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import statistics
from pathlib import Path
from zipfile import ZipFile

CAMERAS = {"front": 12, "down": 90}
FOCAL = 240 / math.tan(math.radians(50))
INPUTS = ("command.json", "localization.json", "flight.csv")


def same(got, expected, context, tolerance=1e-5):
    if len(got) != len(expected) or not math.dist(got, expected) <= tolerance:
        raise ValueError(f"{context} differs: {got} vs {expected}")


def lift(camera, u, v, z):
    """Camera pixel and *optical* Z in metres to forward, right, down."""
    if camera not in CAMERAS or not (0 <= u < 480 and 0 <= v < 480 and 0 < z < 240):
        raise ValueError("unsupported camera or invalid image coordinate")
    theta = math.radians(CAMERAS[camera])
    cx, cy = (u - 239.5) / FOCAL, (v - 239.5) / FOCAL
    c, s = math.cos(theta), math.sin(theta)
    return (z * (c - cy * s), z * cx, z * (s + cy * c))


def attitude(yaw, pitch, roll):
    """Three body basis vectors in the east, north, up convention."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    return (
        (cp * cy, cp * sy, sp),
        (cr * sy + sr * sp * cy, -cr * cy + sr * sp * sy, -sr * cp),
        (-sr * sy + cr * sp * cy, sr * cy + cr * sp * sy, -cr * cp),
    )


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def weighted(xyz, weights):
    amount = sum(weights)
    if not amount > 0 or any(w < 0 or not math.isfinite(w) for w in weights):
        raise ValueError("invalid observation weights")
    return tuple(dot(c, weights) / amount for c in zip(*xyz, strict=True))


def corroborate(log, t, obs, u, v):
    """Validate actual reported box geometry even when its vote is weak."""
    i = obs["box_index"]
    weight = obs["box_weight"]
    if i < 0:
        if i != -1 or weight or obs["word"] is not None:
            raise ValueError("unattributed detector evidence")
        return False
    if not log["boxes"] or not t.is_integer():
        raise ValueError("box has no corresponding shutter")
    camera = ("front", "down").index(obs["camera"])
    label, confidence, x, y, a, b = log["boxes"][int(t)]["boxes"][camera][i]
    if (
        obs["word"] != log["engine"]["prompts"][label]
        or obs["conf"] != confidence
        or obs["xyxy"] != [x, y, a, b]
        or not (x <= u < a and y <= v < b)
    ):
        raise ValueError("selected pixel or class disagrees with the detector")
    dx, dy = (2 * u - x - a) / (a - x), (2 * v - y - b) / (b - y)
    expected = confidence * (1 - (dx * dx + dy * dy) / 4)
    if not math.isclose(weight, expected, rel_tol=1e-6, abs_tol=1e-8):
        raise ValueError("box weight differs")
    return weight >= 0.015


def calculate(command, log, states):
    if not command["legs"] or not log["proof"]:
        raise ValueError("no accepted location in this run")
    action = command["legs"][0]
    mark = action["landmark"]
    proof = log["proof"]
    if (
        len(proof) < 3
        or proof[-1]["time"] != action["time"]
        or proof[-1]["time"] - proof[0]["time"] > 5
    ):
        raise ValueError("incorrect confirmation window")
    centres, positions, weights, records = [], [], [], []
    previous = -1.0
    for step in proof:
        t = float(step["time"])
        if t <= previous or t not in states or step["cell"] != mark["cell"]:
            raise ValueError("unsynchronized motion or inconsistent cell")
        previous = t
        sample = states[t]
        position = tuple(float(sample[k]) for k in "xyz")
        angles = tuple(float(sample[k + "_rad"]) for k in ("yaw", "pitch", "roll"))
        same(position, step["pose"]["position"], "aircraft position")
        same(angles, [step["pose"][k] for k in ("yaw", "pitch", "roll")], "orientation")
        if any(math.dist(position[:2], old[:2]) < 3 - 1e-8 for old in positions):
            raise ValueError("poses are not independent")
        positions.append(position)
        rotation = attitude(*angles)
        seen, world, quality = set(), [], []
        for obs in step["observations"]:
            camera = obs["camera"]
            if camera in seen or obs["cell"] != mark["cell"]:
                raise ValueError("duplicate view or inconsistent projection")
            seen.add(camera)
            u, v = obs["pixel"]
            angular = lift(camera, u, v, obs["optical_z"])
            point = tuple(
                position[i] + dot(axis, angular)
                for i, axis in enumerate(zip(*rotation, strict=True))
            )
            same(angular, obs["body"], "camera lift")
            same(point, obs["world"], "world transformation")
            box = corroborate(log, t, obs, u, v)
            records.append(
                dict(
                    time=t,
                    camera=camera,
                    pixel=[u, v],
                    z=obs["optical_z"],
                    body=angular,
                    point=point,
                    box=box,
                )
            )
            world.append(point)
            quality.append(
                obs["weight"] * (0.05 + obs["image"]) * (1 + min(1.0, obs["box_weight"] / 0.08))
            )
        # The overlap is never allowed to count as a second aircraft pose.
        centres.append(weighted(world, quality))
        weights.append(max(quality))
    if any(math.dist(a["point"], b["point"]) > 5.00001 for a in records for b in records):
        raise ValueError("spatial support spread exceeds 5 m")
    middle = tuple(statistics.median(v) for v in zip(*centres, strict=True))
    robust = [
        w / max(1.0, math.dist(p, middle) / 3.0) for p, w in zip(centres, weights, strict=True)
    ]
    fixed = weighted(centres, robust)
    delta = [x - y for x, y in zip(fixed, positions[-1], strict=True)]
    frd = tuple(dot(axis, delta) for axis in rotation)
    same(fixed, mark["point"], "fused world point")
    same(frd, mark["body"], "target at the time of the turn")
    if len(proof) != mark["votes"]:
        raise ValueError("incorrect number of poses")
    return dict(
        time=previous,
        body=frd,
        point=fixed,
        poses=len(positions),
        rays=records,
        boxed=sum(r["box"] for r in records),
    )


def inspect(reader, folder, reference=None):
    root = folder + "/" if folder else ""
    data = {name: reader(root + name) for name in INPUTS}
    if reference:
        for name, blob in data.items():
            if hashlib.sha256(blob).hexdigest() != reference["hashes"][name]:
                raise ValueError("different flight log " + name)
    states = list(csv.DictReader(io.StringIO(data["flight.csv"].decode("utf8"))))
    if any(abs(float(s["time_s"]) - i / 10) > 1e-7 for i, s in enumerate(states)):
        raise ValueError("broken controller clock")
    actual = calculate(
        json.loads(data["command.json"]),
        json.loads(data["localization.json"]),
        {float(s["time_s"]): s for s in states},
    )
    if reference:
        same(actual["body"], reference["body"], "published coordinates")
        if reference["box_rays"] != actual["boxed"] or reference["votes"] != actual["poses"]:
            raise ValueError("changed support count")
    return actual


def read_bundle(reader):
    # The archive has its own report. No local source tree is used.
    records = json.loads(reader("reprojection.json"))["trials"]
    names = {
        "baseline": "rig-live-pair-mps",
        "adaptive": "live-adaptive-pair-mps",
        "adaptive-cpu": "live-adaptive-pair-cpu",
        "named": "live-named-mps",
        "dense": "demo-temporal",
    }
    return {key: inspect(reader, folder, records[key]) for key, folder in names.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--pixels", action="store_true")
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    if a.path.is_file():
        with ZipFile(a.path) as z:
            reports = read_bundle(lambda key: z.read("onboard/" + key))
    elif (a.path / "reprojection.json").exists():
        reports = read_bundle(lambda key: (a.path / key).read_bytes())
    else:
        reports = {a.path.name: inspect(lambda key: (a.path / key).read_bytes(), "")}
    if a.json:
        print(json.dumps(reports, indent=2, allow_nan=False))
        return
    for name, r in reports.items():
        print(
            f"{name} · {r['time']:g} s · {r['poses']} poses · {r['boxed']}/{len(r['rays'])} box support"
        )
        if a.pixels:
            for hit in r["rays"]:
                print(
                    f"  {hit['time']:>2g} s  {hit['camera']:5} {str(hit['pixel']):11} optical Z {hit['z']:7.2f} m  box {hit['box']}"
                )
        f, y, d = r["body"]
        print(f"  Forward {f:+.3f} m    Right {y:+.3f} m    Down {d:+.3f} m")


if __name__ == "__main__":
    main()
