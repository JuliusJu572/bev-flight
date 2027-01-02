"""Which pixels caused the first turn? Check the complete online demonstrations.

The original invocation is over before this program is run. Regenerate the
two RGB images from every logged pose during the search. Reject a different
exposure. Only now use first-hit depth and class to score the archived rays.
"""

from __future__ import annotations

import argparse
import csv
import shutil
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from air_pairs import KIT, OUT, ROOT, digest, read, tag
from build_gallery import web_previews
from build_rig_flight import recover
from extended_audit import swept
from hydrography import grids
from pair_flights import measure
from pair_protocol import approved
from transfer_alignment import record
from transfer_water import identify

from bevflight.command import Request
from bevflight.model import FlightState
from bevflight.optical_record import signature
from bevflight.paired import acquire, launch
from bevflight.report import write_player
from bevflight.vision.rig_pair import CROPS
from bevflight.water import WaterOrder
from bevflight.water_cli import grade
from bevflight.zurich_cli import atlas_replay

SITES = {"adaptive": "adaptive.html", "named": "lake.html"}
SAMPLES = {
    "baseline": "rig-live-pair-mps",
    "adaptive": "live-adaptive-pair-mps",
    "adaptive-cpu": "live-adaptive-pair-cpu",
    "named": "live-named-mps",
    "dense": "demo-temporal",
}


def connected(grid, point):
    """Size of the 4-connected same-type footprint after rasterization, clipped to one tile."""
    x, y = (int(c // 5) for c in point[:2])
    rows, columns = grid.shape
    if not (0 <= x < columns and 0 <= y < rows and grid[y, x]):
        return None
    kind = int(grid[y, x])
    pending, found = [(x, y)], set()
    while pending:
        u, v = pending.pop()
        if not (0 <= u < columns and 0 <= v < rows):
            continue
        if (u, v) in found or grid[v, u] != kind:
            continue
        found.add((u, v))
        pending.extend(((u + 1, v), (u - 1, v), (u, v + 1), (u, v - 1)))
    return dict(
        kind=kind,
        cells=len(found),
        area_m2=25 * len(found),
        touches_boundary=any(u in (0, columns - 1) or v in (0, rows - 1) for u, v in found),
    )


def readout(path, key, scratch, *, instrumented=False):
    request = read(path / "command.json")
    log = read(path / "localization.json")
    metrics = read(path / "metrics.json")
    req = Request.from_json(request["request"])
    flight = list(csv.DictReader((path / "flight.csv").open()))
    proof = log["proof"]
    engine = log["engine"]
    detector = log["mode"] != "dense" if instrumented else key != "dense"
    if instrumented:
        if len(log["inputs"]) != len(log["history"]) or bool(log["external_prior"]) != bool(
            log["provenance"]["previous"]
        ):
            raise ValueError("image / survey provenance mismatch")
        if log["noun"]:
            request["followed"] = request["broad_water_followed"]
            request["safe"] = metrics["min_gap_m"] > 0
            if log["noun"] != request["noun"] or request["prompt"] != log["launch"]["prompt"]:
                raise ValueError("different cue")
    if key == "baseline" and "detector_device" not in log:
        older = read(OUT / "live.json")["mps"]
        if (
            older["hashes"]["localization.json"] != digest(path / "localization.json")
            or int(older["driver"]) <= 0
        ):
            raise ValueError("different device baseline")
        log["detector_device"] = "mps"
    n = len(log["history"])
    if (
        not proof
        or n != round(proof[-1]["time"]) + 1
        or (not instrumented and log["external_prior"])
        or not request["followed"]
        or request.get("chart_sha256") is not None
        or len(request["legs"]) != 2
        or metrics["min_gap_m"] <= 0
        or not request.get("collision_free", True)
        or metrics["status"] != "arrived"
        or len(log["boxes"]) != (n if detector else 0)
        or bool(engine) != detector
        or log["detector_device"]
        != ("cpu" if key.endswith("-cpu") else "mps" if detector else None)
    ):
        raise ValueError("unexpected online inputs " + key)
    if key.startswith("adaptive") and log["columns"] != "adaptive":
        raise ValueError("wrong column model")
    scene = launch(KIT, key, req)
    xyz = np.array([[float(s[c]) for c in "xyz"] for s in flight])
    gap, banned, count = swept(
        scene.grid, scene.top, scene.mission.geofences(scene.grid), xyz, scene.limits.radius
    )
    if gap.min() <= 0 or banned.any() or abs(gap.min() - metrics["min_gap_m"]) > 1e-5:
        raise ValueError("failed the independent swept check")
    directory = scratch / "reference" / key
    directory.mkdir(parents=True)
    frames, boxes, rgb = [], [], []
    for i in range(n):
        sample = flight[i * 10]
        if float(sample["time_s"]) != i:
            raise ValueError("controller clock")

        def take(*names, current=sample):
            return tuple(float(current[q]) for q in names)

        pose = FlightState(
            take("x", "y", "z"), take("vx", "vy", "vz"), *take("yaw_rad", "pitch_rad", "roll_rad")
        )
        filename = str(i) + ".npz"

        def store(z, kind, file=directory / filename):
            np.savez(file, z=z, kind=kind)

        packet = acquire(scene, pose, req.seed + i * 1000, req.perturb, audit=store)
        pair = tag(packet)
        if detector and pair != log["boxes"][i]["rgb"]:
            raise ValueError(f"regenerated RGB for {key} at {i} s is different")
        if instrumented:
            raw = (path / "rgb" / f"{i:04d}.rgb").read_bytes()
            if signature(raw, i) != log["inputs"][i] or raw != packet.rgb.tobytes():
                raise ValueError(f"pair differs at {i} s")
        rgb.append(pair)
        frames.append(dict(pose=asdict(pose), shutter=filename))
        boxes.append(dict(zip(CROPS, log["boxes"][i]["boxes"], strict=True)) if detector else {})
    source = SimpleNamespace(
        index=dict(frames=frames),
        boxes=boxes,
        offset=n,
        settings=dict(grouping=engine["groups"], prompts=engine["prompts"]) if detector else {},
    )
    pilot = SimpleNamespace(
        confirmation=proof, triggers=request["legs"], grid=scene.grid, enabled=(0, 1)
    )
    checks = measure(scratch, key, source, pilot, req.order)
    water = None
    if log.get("noun") is not None:
        order = WaterOrder.from_json(dict(request["request"], prompt=request["prompt"]))
        ref = grids()[req.tile]
        water = grade(order, request, ref, absent=False)
        checks = identify(source, scratch / "reference", key, checks, order.kind, ref)
        if not water["passed"]:
            raise ValueError("wrong lake")
    leg = request["legs"][0]
    mark = leg["landmark"]
    return dict(
        tile=req.tile,
        swept_segments=count,
        mode=log["mode"],
        detector=log["detector_device"],
        n=n,
        driver_bytes=max((v["driver"] for v in log["boxes"]), default=None),
        source=mark["source"],
        body=mark["body"],
        world=mark["point"],
        time=leg["time"],
        rgb=rgb,
        box_rays=sum(q["supported"] for q in checks),
        views=sorted({q["camera"] for q in checks}),
        votes=len(proof),
        strict=approved(checks),
        supported_by_anchors=sum(q["anchor"] for q in checks),
        mean_error=float(np.mean([q["estimate_error_m"] for q in checks])),
        checks=checks,
        water=water,
        typed_footprint=connected(ref, mark["point"]) if water else None,
        metrics=metrics,
        hashes={
            p.name: digest(p) for p in sorted(path.glob("*")) if p.suffix in (".csv", ".json")
        },
    )


def assemble(a):
    with TemporaryDirectory() as directory:
        scratch = Path(directory)
        rows = {k: readout(a.storage / d, k, scratch) for k, d in SAMPLES.items()}
        for left, right in (
            ("adaptive", "adaptive-cpu"),
            ("adaptive", "baseline"),
            ("named", "dense"),
        ):
            u, v = rows[left], rows[right]
            if u["rgb"] != v["rgb"]:
                raise ValueError("different search frames")
            if right != "baseline":
                if not np.allclose(u["world"], v["world"], rtol=0, atol=0.01):
                    raise ValueError("different localization")
                for filename in (
                    "flight.csv",
                    "events.json",
                    "references.csv",
                    "comfort.csv",
                    "metrics.json",
                ):
                    if u["hashes"][filename] != v["hashes"][filename]:
                        raise ValueError("changed plant log " + filename)
        for k, filename in SITES.items():
            clip = recover(a.storage / SAMPLES[k])
            if len(clip["rig"]["frames"]) != rows[k]["n"]:
                raise ValueError("incomplete film")
            write_player(
                scratch / filename,
                atlas_replay(rows[k]["tile"], [web_previews(clip)]),
                "zh",
                share_city="atlas",
            )
            output = ROOT / "docs/onboard" / filename
            if a.check:
                if digest(output) != digest(scratch / filename):
                    raise ValueError("changed online replay")
            else:
                shutil.copyfile(scratch / filename, output)
            bundle = output.with_suffix(".bev")
            if not a.check:
                shutil.copyfile(scratch / bundle.name, bundle)
            if digest(bundle) != digest(scratch / bundle.name):
                raise ValueError("different trajectory stream")
            for library in ("player.css", "player.js"):
                if digest(output.parent / library) != digest(scratch / library):
                    raise ValueError("update the shared player first")
            rows[k]["web"] = {f.name: digest(f) for f in (output, bundle)}
        data = dict(
            definition="Recreated each synchronized exposure at the recorded pose after landing. Compare selected rays with the renderer first hit. A detector run does not imply that its boxes voted for the final point.",
            note="Baseline / adaptive share the same search images, with independent support selection. Named / dense also share images. One example per instruction. No prior chart.",
            trials=rows,
        )
        record(OUT / "reprojection.json", data, a.check)
        for k, r in rows.items():
            print(
                k,
                r["box_rays"],
                len(r["checks"]),
                r["strict"],
                r["mean_error"],
                r["body"],
                r["driver_bytes"],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    assemble(p.parse_args())
