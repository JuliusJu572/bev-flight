"""Additional paired-camera experiments. Never relabel the registered primary.

Keep the controller, start, search images, boxes and truth audit fixed.
Compare a portable student and the larger Small teacher. Then compare the
local camera history with the posterior of a previous autonomous RGB/range
patrol. The patrol has no cantonal cover or federal target layer as input.
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from air_io import Source
from air_pairs import KIT, OUT, ROOT, Request, digest, order_path, read, root_for, settings
from extended_audit import swept
from pair_flights import measure, verdict, verify
from pair_protocol import outcome
from pair_scores import summary
from paired_columns import asset
from rgb_evidence import PANEL, RESULTS, Current, cases, manifest, upstream
from score_zurich import score
from transfer_alignment import atlas
from transfer_lock import LOCK as PARENT
from transfer_lock import frozen
from transfer_paired import OUT as TRANSFER
from transfer_paired import write
from water_study import trace

from bevflight.command import readout
from bevflight.paired import fly, launch, pilot_args
from bevflight.report import dumps
from bevflight.vision.rig_fusion import ColumnPilot
from bevflight.vision.square_head import load
from bevflight.vision.temporal_grounding import RegisteredPilot
from bevflight.vision.urban import Networks

LOCK = RESULTS / "protocol.json"
ARMS = {
    "adaptive": ("pupil", False, False),
    "small": ("small", False, False),
    "registered-pupil": ("pupil", True, False),
    "registered-small": ("small", True, False),
    "patrol-pupil": ("pupil", True, True),
    "patrol-small": ("small", True, True),
}


def recipe():
    paths = [
        PARENT,
        Path(__file__).resolve(),
        ROOT / "tools/rgb_evidence.py",
        ROOT / "tools/square_teacher.py",
        ROOT / "src/bevflight/vision/temporal_grounding.py",
        ROOT / "src/bevflight/vision/transfer.py",
        OUT / "square/taps.json",
        OUT / "square/small.json",
        OUT / "square/pupil.json",
    ]
    return json.loads(
        dumps(
            dict(
                relation="Exploratory extension after review observations. All primary outcomes and protocols remain in force. No out-of-sample claim for the old review.",
                dependence="Two encoders times three camera-fusion modes on identical requests. Count requests once. The adaptive-pupil arm comes from paired_columns.py.",
                arms=ARMS,
                prior="patrol only. Previous continuous RGB/range survey. No canton coverage, no preflight class layer, no survey input to YOLO, no prior in the other four arms.",
                rule="Each location requires three physically separated poses, same location and independent post-flight first-hit audit. No exceptions for weak detections. Keep aborted flights.",
                panels=dict(review=len(cases("review")), transfer=len(cases("transfer"))),
                upstream=upstream(),
                files={str(p.relative_to(ROOT)): digest(p) for p in paths},
            )
        )
    )


def seal(create):
    frozen()
    data = recipe()
    if create:
        if LOCK.exists():
            raise FileExistsError("refusing to replace the exploratory record")
        write(LOCK, dict(utc=datetime.now(timezone.utc).isoformat(), recipe=data), False)
    if data != read(LOCK)["recipe"]:
        raise ValueError("changed optical study")
    return digest(LOCK)


def folder(split):
    return TRANSFER if split == "transfer" else OUT / split


def patrol_map(survey, request):
    if survey is None:
        return None
    full, _, seen = survey.read(request.tile)
    x, y, a, b = (k // 5 for k in request.route().crop)
    view = full[y:b, x:a].copy()
    view[~seen[y:b, x:a]] = 0.0
    return view


def inspect_tokens(source, src, key, ledger):
    record = ledger["cases"][key]
    place = src / "features-small"
    p = place / (key + ".json")
    if digest(p) != record["record"]:
        raise ValueError("different optical feature record")
    spec = read(p)
    if record["file"] != spec["hash"] or spec["source"]["acquisition"] != digest(
        src / "index" / (key + ".json")
    ):
        raise ValueError("changed optical measurements")
    return Current(place / (key + ".npy"), spec, source)


def run_one(a, net, image_head, survey, ledger, request, key, source_dir, spec, track):
    camera, register, aided = ARMS[a.design]
    source = Source(source_dir, key, spec)
    tokens = None
    if camera == "small":
        tokens = inspect_tokens(source, source_dir, key, ledger)
        image_head.encoder = tokens
    scene = launch(a.maps if a.split == "transfer" else root_for(a, spec), key, request)
    if aided != bool(survey):
        raise ValueError("unmarked patrol")
    cls = RegisteredPilot if register else ColumnPilot
    extra = dict(prior=patrol_map(survey, request)) if register else {}
    pilot = cls(
        *pilot_args(scene, request),
        model=net,
        detector=source.predict,
        head=image_head,
        mode=a.mode,
        adaptive=True,
        native=True,
        columns=asset("five"),
        **extra,
    )
    sim = fly(scene, request, net, pilot, source=source)
    if sim.chart_digest is not None or (tokens and tokens.n != source.offset):
        raise ValueError("unexpected navigation layer or optical evidence")
    if tokens:
        image_head.encoder = None
    # Everything below is post-flight. There is no reference input to the pilot.
    row = readout(sim, request)
    checks = measure(source_dir, key, source, pilot, request.order)
    xyz = np.array([q.state.position for q in sim.ticks])
    gap, banned, count = swept(
        scene.grid, scene.top, scene.mission.geofences(scene.grid), xyz, scene.limits.radius
    )
    report = trace(sim)
    report.update(
        evidence=pilot.confirmation if pilot.triggers else [],
        guard=pilot.trace,
        measurements=checks,
        motion=[
            [t.time, *t.acceleration, t.clearance, t.state.pitch, t.state.roll] for t in sim.ticks
        ],
        rgb=[f["rgb"] for f in source.index["frames"][: source.offset]],
        footprint_gap=gap.tolist(),
        fence_time=np.flatnonzero(banned).tolist(),
    )
    track.write_bytes(
        gzip.compress(dumps(report, compact=True).encode(), compresslevel=4, mtime=0)
    )
    row.update(
        key=key,
        design=a.design,
        mode=a.mode,
        camera=camera,
        prior=survey.digest if survey else None,
        registered=register,
        absent="_absent-" in key,
        track=digest(track),
        frames=source.offset,
        flight=score(sim, "fixed", request.route()),
        end=xyz[-1].tolist(),
        swept_checks=count,
        swept_contact=bool((gap <= 0).any()),
        fence=bool(banned.any()),
        checks=checks,
    )
    row["verdict"] = verdict(row)
    return json.loads(dumps(row))


def validate(a, key, spec, stamp, row, path, source):
    verify(row, key, spec, a, path)
    if (row["camera"], row["registered"], bool(row["prior"])) != ARMS[a.design] or row[
        "prior"
    ] != stamp["patrol"]:
        raise ValueError("wrong optical treatment")
    if row["legs"] and row["registered"]:
        point = row["legs"][0]["landmark"]
        if (point["patrol_probability"] is not None) != bool(row["prior"]) or not 1 <= point[
            "image_poses"
        ] <= 5:
            raise ValueError("invalid evidence source")
    if path:
        archive = json.loads(gzip.decompress(path.read_bytes()))
        idx = read(source / "index" / (key + ".json"))
        if archive["rgb"] != [f["rgb"] for f in idx["frames"][: row["frames"]]]:
            raise ValueError("different RGB frames")
        if (
            bool(archive["fence_time"]) != row["fence"]
            or (min(archive["footprint_gap"]) <= 0) != row["swept_contact"]
        ):
            raise ValueError("changed collision result")


def fly_panel(a, version):
    selected = cases(a.split)
    if a.only and a.split != "pilot":
        raise ValueError("the audit panels require every launch")
    if a.design == "adaptive" and a.split != "pilot":
        raise ValueError("use the already registered adaptive-hybrid arm in paired_columns.py")
    camera, _, prior = ARMS[a.design]
    src = order_path(a.storage, a.split)
    label = a.design + "-" + a.mode
    dest = folder(a.split) / (label + ".json")
    parent = src / "optics" / label
    parent.mkdir(parents=True, exist_ok=True)
    survey = atlas("transfer" if a.split == "transfer" else "review", "patrol") if prior else None
    ledger = read(manifest(a.split)) if camera == "small" else None
    if ledger and (ledger["encoder"] != upstream() or set(ledger["cases"]) != set(selected)):
        raise ValueError("wrong camera panel")
    net = head = None
    if not a.check:
        net = Networks(KIT / "compact")
        file = KIT / "paired" / ("square-" + camera) / "head.onnx"
        head = load(file, encoder=missing_tokens if ledger else None)
        if a.reuse:
            from reflight_cache import share

            share(head, file, src / "reused")
    old = read(dest)["rows"] if a.check else None
    rows = {}
    for i, k in enumerate(a.only or selected, 1):
        spec = selected[k]
        stamp = dict(
            method=label,
            version=version,
            image=digest(src / "index" / (k + ".json")),
            detector=digest(src / "boxes-mps" / (k + ".json")),
            teacher=ledger["cases"][k] if ledger else None,
            patrol=survey.digest if survey else None,
        )
        track = parent / (k + ".gz")
        path = track.with_suffix(".json")
        if a.check:
            row = old[k]
        elif a.resume and track.is_file() and path.is_file() and read(path)["stamp"] == stamp:
            row = read(path)["row"]
        else:
            row = run_one(
                a, net, head, survey, ledger, Request.from_json(spec), k, src, spec, track
            )
            write(path, dict(row=row, stamp=stamp), False)
        if read(path) != dict(row=row, stamp=stamp):
            raise ValueError("changed archive " + k)
        validate(a, k, spec, stamp, row, track if a.verify else None, src)
        rows[k] = row
        if not a.check:
            print(label, i, k, row["frames"], row["verdict"], outcome(row), flush=True)
    data = dict(
        version=version,
        method=label,
        n=len(rows),
        rows=rows,
        reasons=Counter(r["verdict"] for r in rows.values()),
        strict=Counter(outcome(r) for r in rows.values()),
        contacts=sum(r["swept_contact"] for r in rows.values()),
        fences=sum(r["fence"] for r in rows.values()),
    )
    if not a.only:
        write(dest, data, a.check)
    print(label, data["reasons"], data["strict"], data["contacts"], data["fences"])


def missing_tokens(rgb):
    raise ValueError("no current RGB pair")


def compare(a, version):
    dest = folder(a.split) / "optics"
    dest.mkdir(parents=True, exist_ok=True)

    class Files:
        def __truediv__(self, name):
            return (dest if name.startswith("comparison.") else folder(a.split)) / name

    names = [k + "-hybrid" for k in ARMS]
    pairs = [
        (names[i], names[j]) for i, j in ((0, 1), (0, 2), (1, 3), (2, 3), (2, 4), (3, 5), (4, 5))
    ]
    summary(Files(), names, cases(a.split), pairs, version, a.check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    settings(p)
    p.add_argument("--maps", type=Path)
    p.add_argument("--split", choices=PANEL, default="pilot")
    p.add_argument("--design", choices=ARMS)
    p.add_argument("--only", nargs="+")
    for key in ("seal", "check", "verify", "compare", "reuse", "resume"):
        p.add_argument("--" + key, action="store_true")
    opts = p.parse_args()
    opts.mode = "hybrid"
    signature = seal(opts.seal) if opts.seal or opts.split != "pilot" else recipe()["files"]
    if opts.design:
        fly_panel(opts, signature)
    elif opts.compare:
        compare(opts, signature)
    else:
        print(str(signature)[:80])
