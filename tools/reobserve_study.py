"""Do earlier *predictions* help a fresh three-pose camera fix?

Two additional arms in the original camera experiment. Matched earlier pass
without external cartography versus the explicitly map-assisted variant.
The typed study uses the second arm on the same one-noun foil pairs.
An exploratory result is not a replacement for either primary.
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
from hydrography import grids as original
from pair_flights import measure, verdict, verify
from pair_protocol import approved, outcome
from paired_columns import asset
from rgb_evidence import cases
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
from bevflight.vision.named_water import Names
from bevflight.vision.reobserve import Reobserved
from bevflight.vision.square_head import load
from bevflight.vision.urban import Networks
from bevflight.water import WaterOrder
from bevflight.water_cli import grade

BASE = OUT / "reobserve"
PROTOCOL = BASE / "protocol.json"
OPTICAL = KIT / "paired/square-pupil/head.onnx"
NAMES = KIT / "paired/names-targeted/names.onnx"


def approve(create):
    files = (Path(__file__), ROOT / "src/bevflight/vision/reobserve.py", OPTICAL, NAMES)
    rule = dict(
        previous=frozen(),
        purpose="An exploratory check after reviewing earlier camera failures. No change to primary runs. Do not add to the number of independent orders.",
        evidence="Identical front and down RGB, boxes, depth and pose. A token cannot create a pixel, class, exposure, or return. Original camera class mass is recorded for every accepted ray.",
        patrol="A previous autonomous RGB and range survey. No land-cover layer.",
        context="A previous autonomous RGB and range survey with canton coverage fractions.",
        panels=dict(review=144, transfer=168),
        water_pairs=dict(first=72, next=72, transfer=72),
        rules="Broad and one-noun foil scoring with original criteria and additional independent 3D localization audits. Each family above 90%. Preserve absent targets and all safety failures.",
        files={str(p.relative_to(ROOT)): digest(p) for p in files},
    )
    if create:
        BASE.mkdir(exist_ok=True, parents=True)
        with PROTOCOL.open("x") as f:
            f.write(dumps(dict(utc=datetime.now(timezone.utc).isoformat(), recipe=rule)) + "\n")
    if read(PROTOCOL)["recipe"] != rule:
        raise ValueError("new version needed")
    return digest(PROTOCOL)


def forecast(survey, req):
    p, n, seen = survey.read(req.tile)
    x, y, w, h = (int(v // 5) for v in req.route().crop)
    crop = np.s_[y:h, x:w]
    return tuple(np.where(seen[crop][..., None], v[crop], 0.0) for v in (p, n))


def run_trial(a, src, key, code, spec, stamp, models, survey, named, track, labels):
    net, head = models
    shot = Source(src, key, spec)
    root = a.maps if a.split == "transfer" else root_for(a, spec)
    request = Request.from_json(spec)
    scene = launch(root, code, request)
    prior, types = forecast(survey, request)
    pilot = Reobserved(
        *pilot_args(scene, request),
        model=net,
        head=head,
        detector=shot.predict,
        mode=a.mode,
        columns=asset("five"),
        adaptive=True,
        native=True,
        previous=prior,
        label=a.prior,
        noun=named.kind if named else None,
        types=types if named else None,
    )
    sim = fly(scene, request, net, pilot, source=shot)
    if sim.chart_digest is not None:
        raise ValueError("unexpected navigation chart")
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
        prior=survey.digest,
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
    raw = [e["image_before_prior"] for r in d["evidence"] for e in r["observations"]]
    if (
        bool(raw) != row["recognized"]
        or min(raw, default=None) != row["raw_min"]
        or min(raw, default=1) < 0.034999
    ):
        raise ValueError("unobserved confirmation")
    if named and any(v["previous_type"] < 0.31999 for v in d["evidence"]):
        raise ValueError("unattested subtype")


def run(a, version):
    coded = "water-" if a.named else ""
    if a.named and (a.prior != "context" or a.split not in PANELS):
        raise ValueError("wrong noun panel")
    if a.only and a.split not in ("pilot", "first"):
        raise ValueError("trial probes use development areas only")
    prompts = read(PANELS[a.split]) if a.named else cases(a.split)
    src = order_path(a.storage, coded + a.split)
    survey = atlas("transfer" if a.split == "transfer" else "review", a.prior)
    labels = (unseen() if a.split == "transfer" else original()) if a.named else {}
    dest = src / "reobserve" / a.design
    target = (REPORT / "reobserve" if a.split == "transfer" else BASE) / (
        coded + a.split + "-" + a.prior + ".json"
    )
    models = None
    if not a.check:
        dest.mkdir(parents=True, exist_ok=True)
        h = load(OPTICAL)
        water = NAMES
        if a.reuse:
            from reflight_cache import share, surface_session

            share(h, OPTICAL, src / "reused")
            if a.named:
                water = surface_session(NAMES, src / "reused")
        models = (Networks(KIT / "compact"), Names(h, water) if a.named else h)
    rows = {}
    for i, key in enumerate(a.only or prompts, 1):
        p = prompts[key]
        spec = order(p) if a.named else p
        results = {}
        for s in ("asked", "foil") if a.named else ("flight",):
            code = a.split + ("_absent-" if s == "foil" else "_") + key if a.named else key
            named = WaterOrder.from_json(p[s]) if a.named else None
            stamp = dict(
                version=version,
                record=digest(src / "index" / (key + ".json")),
                boxes=digest(src / "boxes-mps" / (key + ".json")),
                prior=survey.digest,
                utterance=p[s] if a.named else p,
            )
            track = dest / (code + ".gz")
            file = track.with_suffix(".json")
            if a.check or (
                a.resume and file.is_file() and track.is_file() and read(file)["stamp"] == stamp
            ):
                row = read(file)
            else:
                row = run_trial(
                    a, src, key, code, spec, stamp, models, survey, named, track, labels
                )
                record(file, row, False)
            validate(a, src, key, row, code, spec, stamp, track, named, labels)
            results[s] = row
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
    if not a.only:
        record(
            target,
            dict(procedure=version, mode=a.design, paired=a.named, counts=counts, rows=rows),
            a.check,
        )
    print(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    settings(p)
    p.add_argument("--maps", type=Path)
    p.add_argument(
        "--split", choices=("pilot", "review", "transfer", "first", "next"), default="pilot"
    )
    p.add_argument("--prior", choices=("context", "patrol"), default="context")
    p.add_argument("--only", nargs="+")
    for key in ("named", "seal", "check", "resume", "reuse", "verify"):
        p.add_argument("--" + key, action="store_true")
    a = p.parse_args()
    a.mode = "hybrid"
    a.design = "reobserve-" + a.prior
    if a.seal:
        print(approve(True))
    else:
        run(a, "trial" if a.only else approve(False))
