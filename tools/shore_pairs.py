"""Retest both frozen noun panels with identical visual confirmation.

Compare the original joint forecast, the separately calibrated canton
branch, and the calibration-selected specialist. All policies must justify
each turn against the same three live viewpoints and fixed scoring code.
"""

from __future__ import annotations

import argparse
import gzip
import json
from datetime import datetime, timezone
from pathlib import Path

from city_survey import settings
from fused_maps import OUTPUT, ROOT, digest, read
from hydrography import grids, locations
from score_zurich import score
from shore_maps import DIR, INDEX, select
from water_pairs import DESIGN
from water_study import LOCK, MODELS, SIDES, evaluate, inspect, protocol, trace
from water_transfer import NEW

from bevflight.active_survey import fly_active
from bevflight.basin import BasinInspector
from bevflight.report import dumps
from bevflight.survey_cli import assess
from bevflight.vision.alignment import AlignedMap
from bevflight.vision.shore import ShoreMap
from bevflight.vision.typed_cues import TypeGuide
from bevflight.vision.urban import Networks
from bevflight.water import WaterOrder
from bevflight.water_cli import reader

OUT = DIR / "pairs"
STAMP = OUT / "protocol.json"
SAMPLES = {"first": DESIGN, "next": NEW}
ARMS = ("joint", "canton", "specialist", "unspread")


def chart(mode):
    if mode in ("joint", "canton"):
        return AlignedMap(OUTPUT / mode / "maps")
    return ShoreMap(OUTPUT / select()["chosen"] / "maps")


def recipe():
    if read(LOCK) != protocol():
        raise ValueError("the earlier water study changed")
    chosen = select()
    if read(INDEX)["selection"] != chosen:
        raise ValueError("different specialist")
    files = [
        DESIGN,
        NEW,
        LOCK,
        INDEX,
        Path(__file__).resolve(),
        *(
            ROOT / "src/bevflight" / name
            for name in (
                "vision/typed_cues.py",
                "vision/alignment.py",
                "vision/shore.py",
                "basin.py",
            )
        ),
        *(OUTPUT / k / "maps/tiles.json" for k in ("joint", "canton", chosen["chosen"])),
        *(
            MODELS / k / "surface.onnx"
            for k in ("inspection", "inspection-context", "inspection-focus")
        ),
    ]
    return dict(
        arms=list(ARMS),
        selection=chosen,
        design="Development reflight. Reuse two historical sets of 72 pairs. Each starts at the same pose with the same seed, and changes only one noun. No coordinates, type labels or hints from the evaluator.",
        control="Three live pose-spaced votes. Same basin image heads and focused oblique verifier in every arm. Unspread retains the specialist probabilities without spatial support.",
        source={str(k.relative_to(ROOT)): digest(k) for k in files},
    )


def run(root, raw, net, inspectors, prior, mode, filename):
    spec = WaterOrder.from_json(raw)
    request = spec.request
    cue = TypeGuide(prior, spec.kind, near=mode != "unspread")
    cam = inspectors[spec.kind == "pool"]
    flight = fly_active(root, net, request, cam, cue, name="water", viewer=True)
    if flight.chart_digest != cue.digest:
        raise ValueError("unexpected source")
    row = assess(flight, request)
    data = trace(flight)
    filename.write_bytes(
        gzip.compress(dumps(data, compact=True).encode(), compresslevel=3, mtime=0)
    )
    details = score(flight, "fixed", request.route())
    if row["safe"] != bool(details["safe"]) or row["collision_free"] != bool(
        details["collision_free"]
    ):
        raise ValueError("safety checks disagree")
    row.update(
        original=raw,
        kind=spec.kind,
        method=mode,
        protocol=digest(LOCK),
        extension=digest(STAMP),
        archive=digest(filename),
        guide=cue.digest,
        confirmation=[{k: v for k, v in x.items() if k != "photo"} for x in data["proof"]],
        metrics={
            k: details[k]
            for k in (
                "distance_m",
                "time_s",
                "observations",
                "replans",
                "risk_updates",
                "peak_jerk_mps3",
                "seam_max_jump",
                "horizontal_peak_mps",
                "final_speed_mps",
                "yaw_travel_deg",
                "min_gap_m",
                "safe",
                "collision_free",
            )
        },
    )
    return json.loads(dumps(row))


def batch(a, mode, sample, runtime):
    group = read(SAMPLES[sample])
    path = OUT / (sample + "-" + mode + ".json")
    cache = a.storage / "shore-pairs" / sample / mode
    if a.check:
        old = read(path)
    else:
        cache.mkdir(parents=True, exist_ok=True)
    prior = chart(mode)
    source = locations()
    # The labels are opened only by this evaluator, outside the pilot.
    maps = grids()
    rows = {}
    for key, items in group.items():
        if set(items) != set(SIDES):
            raise ValueError("unpaired record")
        for side, raw in items.items():
            name = key + "-" + side
            record = cache / (name + ".json")
            track = cache / (name + ".json.gz")
            if a.check:
                row = old["pairs"][key][side]
            elif a.resume and record.exists() and track.exists():
                row = read(record)
            else:
                root = getattr(a, source[raw["tile"]][0])
                row = run(root, raw, *runtime, prior, mode, track)
                record.write_text(dumps(row) + "\n")
            if (
                row["extension"] != digest(STAMP)
                or row["guide"] != TypeGuide(prior, row["kind"], near=mode != "unspread").digest
            ):
                raise ValueError("different map or pilot")
            outcome = inspect(
                row, raw, mode, side, maps, track if not a.check or a.verify else None
            )
            if a.check and any(row[k] != v for k, v in outcome.items()):
                raise ValueError("score changed")
            row.update(outcome)
            rows.setdefault(key, {})[side] = row
        if not a.check:
            print(sample, mode, key, *(rows[key][s]["outcome"] for s in SIDES), flush=True)
    summary = evaluate(rows)
    report = dict(method=mode, panel=sample, protocol=digest(STAMP), summary=summary, pairs=rows)
    if a.check:
        if json.loads(dumps(report)) != old:
            raise ValueError("different outcome")
    else:
        path.write_text(dumps(report) + "\n")
    print(sample, mode, summary["overall"], summary["safe"], summary["contacts"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    settings(p)
    p.add_argument("--panel", nargs="+", choices=SAMPLES, default=tuple(SAMPLES))
    p.add_argument("--mode", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--check", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--lock", action="store_true")
    a = p.parse_args()
    if a.lock:
        if STAMP.exists() or a.check:
            p.error("register the study once")
        OUT.mkdir(exist_ok=True, parents=True)
        STAMP.write_text(
            dumps(dict(utc=datetime.now(timezone.utc).isoformat(), recipe=recipe())) + "\n"
        )
    else:
        if read(STAMP)["recipe"] != recipe():
            raise ValueError("protocol changed")
        runtime = (
            None
            if a.check
            else (
                Networks(MODELS / "compact"),
                (reader(MODELS, "focused"), BasinInspector(MODELS)),
            )
        )
        for mode in a.mode:
            for panel in a.panel:
                batch(a, mode, panel, runtime)
