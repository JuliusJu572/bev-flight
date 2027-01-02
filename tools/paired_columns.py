"""Matched reflight study of a single versus a five-exposure local semantic map.

The original five-frame safety estimator, pixel depth model and three-pose
turn criterion are constant. Only the history for the learned cue map
changes in the first arm. Surface correction and detector ablations have
their own separate rows.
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
from air_pairs import KIT, OUT, ROOT, Request, digest, order_path, plans, read, root_for, settings
from column_dataset import INPUT, MODES, OUTPUT
from extended_audit import swept
from pair_flights import measure, verdict, verify
from pair_scores import summary
from paired_extension import locked
from score_zurich import score
from transfer_paired import CAPTURE, draw, pick, write
from transfer_paired import OUT as TRANSFER
from water_study import trace

from bevflight.command import readout
from bevflight.paired import fly, launch, pilot_args
from bevflight.report import dumps
from bevflight.vision.rig_fusion import ColumnPilot
from bevflight.vision.square_head import load
from bevflight.vision.urban import Networks

LOCK = OUTPUT / "protocol.json"
DESIGNS = {"one": 1, "five": 5, "adaptive": 5}
ARMS = [
    ("one", "hybrid"),
    ("five", "hybrid"),
    ("adaptive", "hybrid"),
    ("adaptive", "pair"),
    ("adaptive", "dense"),
]


def asset(mode):
    return KIT / "paired" / ("columns-" + mode) / "columns.onnx"


def design():
    files = [Path(__file__).resolve(), INPUT]
    for k in MODES:
        meta = read(OUTPUT / (k + ".json"))
        model = meta["model"]
        if (
            model["source"] != digest(INPUT)
            or model["export"]["sha256"] != digest(asset(k))
            or model["chosen"] != max(meta["history"], key=lambda x: x["score"])["epoch"]
        ):
            raise ValueError("invalid temporal model")
        files.extend(
            [
                OUTPUT / (k + ".json"),
                asset(k),
                asset(k).with_name("model.json"),
                asset(k).with_name("weights.safetensors"),
            ]
        )
    files.extend(
        ROOT / "src/bevflight/vision" / (name + ".py")
        for name in ("rig_columns", "rig_fusion", "fusion", "urban", "fusion_model")
    )
    files.extend(
        ROOT / "tools" / (name + ".py")
        for name in (
            "column_dataset",
            "train_columns",
            "column_model",
            "train_fusion",
            "reflight_cache",
        )
    )
    return dict(
        baseline=locked("square"),
        optical=pick()[1],
        rules="No chart. Keep the original five-frame controller, camera head and pose votes in every arm. One versus five compares only the learned local cue map. Adaptive adds partial surface reconciliation and confidence gating.",
        arms=[d + "-" + m for d, m in ARMS],
        split="Historical review 144, geographic transfer 168. No repeated launch counts as a new task.",
        files={str(f.relative_to(ROOT)): digest(f) for f in files},
    )


def frozen(seal=False):
    d = design()
    if seal:
        with LOCK.open("x") as f:
            f.write(dumps(dict(utc=datetime.now(timezone.utc).isoformat(), recipe=d)) + "\n")
    if read(LOCK)["recipe"] != d:
        raise ValueError("changed temporal comparison")
    return digest(LOCK)


def replay(a, net, depth, src, key, spec, root, track):
    request = Request.from_json(spec)
    source = Source(src, key, spec)
    scene = launch(root, key, request)
    pilot = ColumnPilot(
        *pilot_args(scene, request),
        model=net,
        detector=source.predict,
        head=depth,
        mode=a.mode,
        frames=DESIGNS[a.design],
        adaptive=a.design == "adaptive",
        native=True,
        columns=asset("one" if a.design == "one" else "five"),
    )
    sim = fly(scene, request, net, pilot, source=source)
    if sim.chart_digest is not None:
        raise ValueError("unexpected survey")
    checks = measure(src, key, source, pilot, request.order)
    row = readout(sim, request)
    xyz = np.array([t.state.position for t in sim.ticks])
    gap, banned, n = swept(
        scene.grid, scene.top, scene.mission.geofences(scene.grid), xyz, scene.limits.radius
    )
    record = trace(sim)
    record.update(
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
        gzip.compress(dumps(record, compact=True).encode(), mtime=0, compresslevel=4)
    )
    row.update(
        key=key,
        design=a.design,
        mode=a.mode,
        absent="_absent-" in key,
        track=digest(track),
        frames=source.offset,
        flight=score(sim, "fixed", request.route()),
        end=xyz[-1].tolist(),
        swept_checks=n,
        swept_contact=bool((gap <= 0).any()),
        fence=bool(banned.any()),
        checks=checks,
        adjusted=sum(sum(r["plane_pixels"]) for r in pilot.trace),
        history=DESIGNS[a.design],
    )
    row["verdict"] = verdict(row)
    return json.loads(dumps(row))


def validate(row, key, spec, a, archive):
    verify(row, key, spec, a, archive)
    if row["history"] != DESIGNS[a.design] or (a.design != "adaptive" and row["adjusted"]):
        raise ValueError("incorrect depth mode")
    if row["legs"]:
        p = row["legs"][0]["landmark"]
        names = np.asarray(p["type_probabilities"])
        if (
            names.shape != (3,)
            or names.min() < 0
            or names.sum() > 1.00001
            or p["adaptive"] != (a.design == "adaptive")
        ):
            raise ValueError("incorrect water posterior")
    if archive:
        rec = json.loads(gzip.decompress(archive.read_bytes()))
        if (
            any(v["history"] != row["history"] for v in rec["guard"])
            or sum(sum(v["plane_pixels"]) for v in rec["guard"]) != row["adjusted"]
        ):
            raise ValueError("changed registration")
        if (min(rec["footprint_gap"]) <= 0) != row["swept_contact"] or bool(
            rec["fence_time"]
        ) != row["fence"]:
            raise ValueError("changed geometry")


def run(a, cases, version, folder):
    if (a.design, a.mode) not in ARMS:
        raise ValueError("unknown experiment")
    source = order_path(a.storage, a.split)
    name = a.design + "-" + a.mode
    out = source / "flights" / name
    file = folder / (name + ".json")
    net = depth = None
    old = read(file) if a.check else None
    if not a.check:
        out.mkdir(exist_ok=True, parents=True)
        net = Networks(KIT / "compact")
        graph = KIT / "paired" / pick()[1] / "head.onnx"
        depth = load(graph)
        if a.reuse:
            from reflight_cache import share

            share(depth, graph, source / "reused")
    ledger = read(CAPTURE)["tasks"] if a.split == "transfer" else None
    rows = {}
    for i, (key, spec) in enumerate(cases.items(), 1):
        index = digest(source / "index" / (key + ".json"))
        if ledger and index != ledger[key]["index"]:
            raise ValueError("changed geographic test capture")
        stamp = dict(
            method=name,
            protocol=version,
            camera=index,
            detector=digest(source / "boxes-mps" / (key + ".json")),
        )
        track = out / (key + ".gz")
        card = track.with_suffix(".json")
        if a.check:
            row = old["rows"][key]
        elif a.resume and track.is_file() and card.is_file() and read(card)["stamp"] == stamp:
            row = read(card)["row"]
        else:
            root = a.maps if a.split == "transfer" else root_for(a, spec)
            row = replay(a, net, depth, source, key, spec, root, track)
            write(card, dict(stamp=stamp, row=row), False)
        validate(row, key, spec, a, track if a.verify else None)
        if read(card) != dict(stamp=stamp, row=row):
            raise ValueError("different record")
        rows[key] = row
        if not a.check:
            print(
                a.split, name, i, key, row["verdict"], row["frames"], row["adjusted"], flush=True
            )
    if a.reuse and not a.check:
        print("Identical CPU graph inputs reused", depth.sess.hits, "computed", depth.sess.runs)
    data = dict(
        protocol=version,
        method=name,
        n=len(rows),
        rows=rows,
        reasons=Counter(r["verdict"] for r in rows.values()),
        contacts=sum(r["swept_contact"] for r in rows.values()),
        fences=sum(r["fence"] for r in rows.values()),
    )
    write(file, data, a.check)
    print(name, data["reasons"], data["contacts"], data["fences"])


def compare(a, cases, version, folder):
    main = "ranked-" + pick()[1] + "-"
    names = [main + n for n in ("hybrid", "pair", "dense")] + [d + "-" + m for d, m in ARMS]
    changes = [
        (main + "hybrid", "five-hybrid"),
        ("one-hybrid", "five-hybrid"),
        ("five-hybrid", "adaptive-hybrid"),
        ("adaptive-pair", "adaptive-hybrid"),
        ("adaptive-dense", "adaptive-hybrid"),
    ]
    changes.extend((main + k, "adaptive-" + k) for k in ("pair", "hybrid", "dense"))
    dest = folder / "columns"
    dest.mkdir(exist_ok=True, parents=True)

    class Results:
        def __truediv__(self, name):
            return (dest if name.startswith("comparison.") else folder) / name

    summary(Results(), names, cases, changes, version, a.check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    settings(p)
    p.add_argument("--maps", type=Path)
    p.add_argument("--split", choices=("review", "transfer"), default="review")
    p.add_argument("--design", choices=DESIGNS)
    p.add_argument("--mode", choices=("dense", "pair", "hybrid"), default="hybrid")
    p.add_argument("--compare", action="store_true")
    p.add_argument(
        "--reuse",
        action="store_true",
        help="re-use identical CPU forward passes between offline controls",
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--seal", action="store_true")
    a = p.parse_args()
    version = frozen(a.seal)
    if a.split == "transfer":
        from transfer_lock import LOCK as REGION
        from transfer_lock import frozen as locked_area

        locked_area()
        version = digest(REGION)
        folder = TRANSFER
        cases = draw()
    else:
        folder = OUT / "review"
        cases = plans("review")
    if a.compare:
        compare(a, cases, version, folder)
    elif a.design:
        run(a, cases, version, folder)
    else:
        print(version, ARMS)
