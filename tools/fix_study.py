"""Per-pixel surface heads and three-pose 3D agreement on existing mission panels.

Use --only to inspect development launches. Lock the exploratory recipe
before running the larger panels. A prior may change the ranking of measured
rays only. The route controller is blind to the prior in every arm.
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from copy import copy
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
from air_io import Source
from air_pairs import KIT, OUT, ROOT, Request, digest, order_path, read, root_for, settings
from extended_audit import swept
from graph_memory import GraphMemory
from grouped_flights import make_network, store
from hydrography import grids as original
from optical_study import inspect_tokens
from pair_flights import measure, verdict, verify
from pair_protocol import approved, outcome
from paired_columns import asset
from reobserve_study import forecast
from rgb_evidence import cases, manifest
from score_zurich import score
from transfer_alignment import atlas, record
from transfer_area import REPORT
from transfer_lock import frozen
from transfer_reference import grids as unseen
from transfer_water import identify
from water_shutters import PANELS, order
from water_study import trace

from bevflight.paired import fly, launch, pilot_args
from bevflight.report import dumps
from bevflight.survey_cli import assess
from bevflight.vision.surface_fix import SurfaceEyes, SurfacePilot
from bevflight.vision.urban import Networks
from bevflight.water import WaterOrder
from bevflight.water_cli import grade

BASE = OUT / "surfaces"
PROTOCOL = BASE / "protocol.json"
VERSIONS = ("pupil", "small")
OPTIONS = ("live", "patrol", "context")


def best(variant):
    data = read(BASE / (variant + "-frames.json"))
    if data["config"]["source"] != digest(BASE / (variant + ".json")):
        raise ValueError("inconsistent full-frame calibration")
    return variant + ("-frames" if data["change"] > 0 else "")


def optical(variant):
    return KIT / "surfaces" / best(variant) / "head.onnx"


def approve(create):
    files = [
        Path(__file__),
        ROOT / "src/bevflight/vision/surface_fix.py",
        ROOT / "tools/surface_camera.py",
        ROOT / "tools/fit_surface_camera.py",
        ROOT / "tools/calibrate_surface.py",
        *(BASE / (v + "-frames.json") for v in VERSIONS),
        ROOT / "tools/reobserve_study.py",
        *(optical(v) for v in VERSIONS),
        *(BASE / (v + ".json") for v in VERSIONS),
    ]
    rule = dict(
        previous=frozen(),
        selection={v: best(v) for v in VERSIONS},
        purpose="Exploratory matched study after earlier flights. The original primary and every earlier result stand. Each launch counts once.",
        training="Only the train tiles are sampled. Choose the epoch and then the normalization using the same development-tile objective. The Small arm requires external RGB features. The pupil uses no external image tokens.",
        evidence="Identical front and down RGB, boxes, depth and pose. Three poses within five seconds. Rays within 2.5 m of a current pixel. A survey cannot supply a vote, alter camera geometry or enter the controller.",
        live="No historical map or previous flight in the predictor.",
        patrol="An earlier autonomous RGB and range patrol.",
        context="An earlier autonomous patrol and canton coverage fractions.",
        panels=dict(review=144, transfer=168),
        water_pairs=dict(first=72, next=72, transfer=72),
        rules="Retain the original tests for commands, correct first-hit class and 3-D location, negatives, turn execution, contacts and exclusions. Over 90% per family. Count every query, both members of a noun pair must pass.",
        designs=dict(
            broad=["-".join((v, p, "hybrid")) for v in VERSIONS for p in OPTIONS],
            water=["pupil-live-hybrid", "pupil-context-hybrid"],
            controls=["pupil-live-pair", "pupil-live-dense"],
        ),
        files={str(p.relative_to(ROOT)): digest(p) for p in files},
    )
    if create:
        BASE.mkdir(exist_ok=True, parents=True)
        with PROTOCOL.open("x") as f:
            f.write(dumps(dict(utc=datetime.now(timezone.utc).isoformat(), recipe=rule)) + "\n")
    if read(PROTOCOL)["recipe"] != rule:
        raise ValueError("new version needed")
    return digest(PROTOCOL)


def run_trial(a, src, key, code, spec, stamp, models, survey, named, track, labels):
    net, head, ledger = models
    shot = Source(src, key, spec)
    root = a.maps if a.split == "transfer" else root_for(a, spec)
    request = Request.from_json(spec)
    scene = launch(root, code, request)
    tokens = None
    if head.external:
        tokens = inspect_tokens(shot, src, key, ledger)
        head.encoder = tokens
    prior, types = (None, None) if survey is None else forecast(survey, request)
    pilot = SurfacePilot(
        *pilot_args(scene, request),
        model=net,
        head=head,
        detector=shot.predict,
        mode=a.mode,
        columns=asset("five"),
        adaptive=True,
        native=True,
        previous=prior,
        label=a.prior if survey is not None else None,
        noun=named.kind if named else None,
        subtypes=types if named else None,
    )
    sim = fly(scene, request, net, pilot, source=shot)
    if sim.chart_digest is not None or (tokens and tokens.n != shot.offset):
        raise ValueError("unexpected navigation chart or wrong image offset")
    # The following evaluation happens strictly after the last control step.
    row = assess(sim, request)
    points = np.asarray([t.state.position for t in sim.ticks])
    gap, banned, count = swept(
        scene.grid, scene.top, scene.mission.geofences(scene.grid), points, scene.limits.radius
    )
    checks = measure(src, key, shot, pilot, request.order)
    report = trace(sim)
    report.update(
        evidence=pilot.confirmation if pilot.triggers else [],
        measurements=checks,
        guard=pilot.trace,
        motion=[
            [t.time, *t.acceleration, t.clearance, t.state.pitch, t.state.roll] for t in sim.ticks
        ],
        rgb=[q["rgb"] for q in shot.index["frames"][: shot.offset]],
        footprint_gap=gap.tolist(),
        fence_time=np.flatnonzero(banned).tolist(),
    )
    row.update(
        key=code,
        design=a.design,
        mode=a.mode,
        stamp=stamp,
        prior=survey.digest if survey is not None else None,
        absent="_absent-" in code,
        frames=shot.offset,
        flight=score(sim, "fixed", request.route()),
        end=points[-1].tolist(),
        swept_checks=count,
        swept_contact=bool((gap <= 0).any()),
        fence=bool(banned.any()),
        checks=checks,
        raw_min=min(
            [p["image_before_prior"] for r in report["evidence"] for p in r["observations"]],
            default=None,
        ),
    )
    row["verdict"] = verdict(row)
    row["safe"] = bool(row["safe"] and row["verdict"] != "safety")
    if named is not None:
        reference = labels[request.tile]
        hits = identify(shot, src / "reference", key, checks, named.kind, reference)
        row.update(grade(named, row, reference, absent=row["absent"]))
        row.update(
            noun=named.kind,
            named_rays=hits,
            strict=bool(row["passed"] and (row["absent"] or approved(hits))),
        )
        report.update(subtypes=hits)
    else:
        row.update(passed=row["verdict"] == "pass", strict=outcome(row) == "pass")
    track.write_bytes(
        gzip.compress(dumps(report, compact=True).encode(), compresslevel=4, mtime=0)
    )
    row["track"] = digest(track)
    return json.loads(dumps(row))


def validate(a, src, key, row, code, spec, stamp, track, named, labels):
    verify(row, code, spec, a, track if a.verify else None)
    if row["stamp"] != stamp or row["prior"] != stamp["prior"]:
        raise ValueError("wrong forecast provenance")
    if named:
        expected = grade(named, row, labels[spec["tile"]], absent=row["absent"])
        if (
            any(row[k] != v for k, v in expected.items())
            or row["noun"] != named.kind
            or row["strict"]
            != bool(row["passed"] and (row["absent"] or approved(row["named_rays"])))
        ):
            raise ValueError("another noun was scored")
    elif row["strict"] != (outcome(row) == "pass") or row["passed"] != (row["verdict"] == "pass"):
        raise ValueError("changed score")
    if not a.verify:
        return
    d = json.loads(gzip.decompress(track.read_bytes()))
    if (
        d["rgb"]
        != [v["rgb"] for v in read(src / "index" / (key + ".json"))["frames"][: row["frames"]]]
        or (min(d["footprint_gap"]) <= 0) != row["swept_contact"]
        or bool(d["fence_time"]) != row["fence"]
    ):
        raise ValueError("wrong shutter or safety audit")
    votes = [r["time"] for r in d["evidence"]]
    if any(v not in range(row["frames"]) for v in votes) or len(set(votes)) != len(votes):
        raise ValueError("duplicate poses or invalid times")
    if len(votes) and (
        votes[-1] != row["frames"] - 1 or len(votes) < 3 or votes[-1] - votes[0] > 5
    ):
        raise ValueError("unsupported temporal confirmation")
    raw = [e["image_before_prior"] for r in d["evidence"] for e in r["observations"]]
    if (
        bool(raw) != row["recognized"]
        or min(raw, default=None) != row["raw_min"]
        or min(raw, default=1) < (0.054999 if a.prior == "live" else 0.024999)
    ):
        raise ValueError("unobserved confirmation")
    for r in d["evidence"]:
        if (r["previous"] is None) != (a.prior == "live"):
            raise ValueError("unmarked map support")
        if not r["observations"] or any(
            v["weight"] < 0.19999 or v["image"] != v["image_before_prior"]
            for v in r["observations"]
        ):
            raise ValueError("unaudited ray")


def one(key, p, version, a, src, survey, labels, dest, models):
    spec = order(p) if a.named else p
    results = {}
    for s in ("asked", "foil") if a.named else ("flight",):
        code = a.split + ("_absent-" if s == "foil" else "_") + key if a.named else key
        named = WaterOrder.from_json(p[s]) if a.named else None
        stamp = dict(
            version=version,
            design=a.design,
            record=digest(src / "index" / (key + ".json")),
            boxes=digest(src / "boxes-mps" / (key + ".json")),
            prior=survey.digest if survey is not None else None,
            utterance=p[s] if a.named else p,
        )
        track = dest / (code + ".gz")
        file = track.with_suffix(".json")
        if a.check or (
            a.resume and file.is_file() and track.is_file() and read(file)["stamp"] == stamp
        ):
            row = read(file)
        else:
            row = run_trial(a, src, key, code, spec, stamp, models, survey, named, track, labels)
            store(file, row)
        validate(a, src, key, row, code, spec, stamp, track, named, labels)
        results[s] = row
    return results


def run(a, version, net, memory, *, group=None):
    coded = "water-" if a.named else ""
    if not a.named and a.split not in ("pilot", "review", "transfer"):
        raise ValueError("a water panel needs --named")
    if a.named and (a.variant != "pupil" or a.split not in PANELS):
        raise ValueError("wrong noun panel")
    if a.only and a.split not in ("pilot", "first"):
        raise ValueError("trial probes use development areas only")
    prompts = read(PANELS[a.split]) if a.named else cases(a.split)
    src = order_path(a.storage, coded + a.split)
    survey = (
        None
        if a.prior == "live"
        else atlas("transfer" if a.split == "transfer" else "review", a.prior)
    )
    labels = (unseen() if a.split == "transfer" else original()) if a.named else {}
    dest = src / ("surface-pilot" if a.only else "surfaces") / a.design
    target = (REPORT / "surfaces" if a.split == "transfer" else BASE) / (
        coded + a.split + "-" + a.design + ".json"
    )
    models = None
    if not a.check:
        dest.mkdir(parents=True, exist_ok=True)
        path = a.graph or optical(a.variant)
        h = SurfaceEyes(path)
        if h.external != (a.variant == "small"):
            raise ValueError("wrong encoder")
        if memory is not None:
            h.sess = memory.session(h.sess, path)
        models = (net, h, read(manifest(a.split)) if h.external else None)
    if group is not None:
        return a, src, survey, labels, dest, models
    rows = {}
    for i, key in enumerate(a.only or prompts, 1):
        if (i - 1) % a.parts != a.index:
            continue
        if memory is not None:
            memory.clear()
        results = one(key, prompts[key], version, a, src, survey, labels, dest, models)
        rows[key] = results
        if not a.check:
            print(
                i,
                key,
                [
                    (v.get("outcome", v["verdict"]), v["frames"], v["raw_min"])
                    for v in results.values()
                ],
                flush=True,
            )
    counts = {}
    for k, res in rows.items():
        typ = k.split("-")[0] if a.named else k.split("_", 1)[1].split("-")[0]
        group = counts.setdefault(typ, Counter())
        group["n"] += 1
        group["passed"] += all(q["passed"] for q in res.values())
        group["strict"] += all(q["strict"] for q in res.values())
        for s, x in res.items():
            group[s + "_pass"] += x["passed"]
            group["unsafe"] += not x["safe"]
            group["contacts"] += x["swept_contact"]
            group["fences"] += x["fence"]
    if not a.only and a.parts == 1 and not a.collect:
        record(
            target,
            dict(procedure=version, mode=a.design, paired=a.named, counts=counts, rows=rows),
            a.check,
        )
    print(counts)


def grouped(a, version):
    prompts = read(PANELS[a.split]) if a.named else cases(a.split)
    with_memory = GraphMemory(a.mib * 2**20, disk=a.spill * 2**20, folder=a.storage)
    network = make_network(with_memory)
    configs = (
        [("pupil", v, "hybrid") for v in ("live", "context")]
        if a.named
        else [
            ("pupil", "live", "pair"),
            ("pupil", "live", "dense"),
            *((v, p, "hybrid") for v in VERSIONS for p in OPTIONS),
        ]
    )
    variants = {}
    for network_args in configs:
        m = copy(a)
        m.variant, m.prior, m.mode = network_args
        m.design = "-".join(network_args)
        variants[m.design] = run(m, version, network, with_memory, group=True)
    requests = list(enumerate(a.only or prompts))
    # A worker can continue any other worker's missing records.
    if not a.only and a.split == "transfer" and not a.named:
        requests.sort(key=lambda r: (r[0] % 24, (r[0] // 24 - 3 - a.index) % 7))
    try:
        for i, key in requests:
            if i % a.parts != a.index:
                continue
            start = perf_counter()
            with_memory.clear()
            results = {}
            for m, args in variants.items():
                pairs = one(key, prompts[key], version, *args)
                results[m] = "".join(
                    "+" if r["strict"] else "~" if r["passed"] else "-" for r in pairs.values()
                )
            print(
                i + 1,
                key,
                ",".join(results.values()),
                with_memory.hits,
                with_memory.calls,
                round(perf_counter() - start, 3),
                flush=True,
            )
    finally:
        with_memory.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    settings(p)
    p.add_argument("--maps", type=Path)
    p.add_argument(
        "--split", choices=("pilot", "review", "transfer", "first", "next"), default="pilot"
    )
    p.add_argument("--prior", choices=OPTIONS, default="live")
    p.add_argument("--variant", choices=VERSIONS, default="pupil")
    p.add_argument("--mode", choices=("hybrid", "pair", "dense"), default="hybrid")
    p.add_argument("--only", nargs="+")
    p.add_argument("--graph", type=Path, help="development only")
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--mib", type=int, default=42)
    p.add_argument("--spill", type=int, default=144)
    for key in ("named", "seal", "check", "resume", "collect", "verify", "grouped"):
        p.add_argument("--" + key, action="store_true")
    a = p.parse_args()
    if not 0 <= a.index < a.parts or (a.graph and not a.only):
        p.error("check partition and pilot options")
    if a.grouped and (
        a.graph or a.check or a.seal or not 0 <= a.mib <= 160 or not 0 <= a.spill <= 300
    ):
        p.error("use --grouped only for collection at bounded memory")
    if a.check and (a.parts > 1 or a.collect):
        p.error("assemble and verify the whole study at once")
    a.design = "-".join((a.variant, a.prior, a.mode))
    if a.seal:
        print(approve(True))
    else:
        version = (
            (
                "trial-"
                + (digest(a.graph) if a.graph else "".join(digest(optical(v)) for v in VERSIONS))
                + digest(ROOT / "src/bevflight/vision/surface_fix.py")
                + digest(Path(__file__))
            )
            if a.only
            else approve(False)
        )
        if a.grouped:
            grouped(a, version)
        elif a.check:
            run(a, version, None, None)
        else:
            memory = GraphMemory(
                48 * 2**20, disk=(144 if a.named else 0) * 2**20, folder=a.storage
            )
            try:
                run(
                    a,
                    version,
                    make_network(memory) if a.named else Networks(KIT / "compact"),
                    memory if a.named else None,
                )
            finally:
                memory.close()
