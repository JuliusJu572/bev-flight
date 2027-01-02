"""Repeat the same paired prompts with component and unmapped pond support.

This extension was designed after inspecting errors. It is an exploratory
regression on the original 72 pairs. The original protocol, trials, controls,
grading function and test membership stay unchanged.
"""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path

from hydrography import OUT, ROOT, digest, grids, locations, read
from score_zurich import score
from water_pairs import DESIGN, paths
from water_study import LOCK, MODELS, evaluate, inspect, protocol, trace

from bevflight.active_survey import fly_active
from bevflight.report import dumps, payload, write_player, write_tables
from bevflight.survey_cli import assess
from bevflight.vision.registration import Registration
from bevflight.vision.urban import Networks
from bevflight.water import WaterOrder
from bevflight.water_cli import charts, reader
from bevflight.waterways import ConnectedGuide
from bevflight.zurich_cli import panorama

ARM = "connected"
FROZEN = OUT / (ARM + "-protocol.json")
RESULT = OUT / (ARM + ".json")


def design():
    if read(LOCK) != protocol():
        raise ValueError("changed basis for comparison")
    files = [
        LOCK,
        ROOT / "src/bevflight/waterways.py",
        Path(__file__).resolve(),
        ROOT / "src/bevflight/vision/registration.py",
        ROOT / "src/bevflight/vision/cue_geometry.py",
    ]
    return dict(
        parent=digest(LOCK),
        method=ARM,
        interpretation="Post-hoc, same launches and original grading. Uses the focused camera with map component support. No change to the vote threshold or planning policy.",
        sha256={k.relative_to(ROOT).as_posix(): digest(k) for k in files},
    )


def run(a, net, cam, reg, raw, path):
    item = WaterOrder.from_json(raw)
    q = item.request
    area = locations()[q.tile][0]
    guide = ConnectedGuide(item.kind, *charts(MODELS, area), reg)
    source = a.map_root or getattr(a, area)
    flight = fly_active(source, net, q, cam, guide, name="water", viewer=True)
    r = assess(flight, q)
    data = trace(flight)
    path.write_bytes(gzip.compress(dumps(data, compact=True).encode(), compresslevel=3, mtime=0))
    log = score(flight, "fixed", q.route())
    if r["safe"] != bool(log["safe"]) or r["collision_free"] != bool(log["collision_free"]):
        raise ValueError("safety mismatch")
    r.update(
        original=raw,
        kind=item.kind,
        method=ARM,
        protocol=digest(LOCK),
        extension=digest(FROZEN),
        archive=digest(path),
        confirmation=[{k: v for k, v in f.items() if k != "photo"} for f in data["proof"]],
        metrics={
            k: log[k]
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
    if a.out is not None:
        write_tables(a.out, flight)
        player = payload(flight)
        player["survey_prior"] = True
        player["display_title"] = [item.describe(lang) for lang in ("en", "zh")]
        write_player(a.out / "replay.html", panorama(source, q.tile, [player]), a.lang)
    return r


def execute(a):
    tasks = read(DESIGN)
    individual = a.case is not None
    maps = grids()
    work = a.out or (a.cache / ARM)
    if a.check:
        net = cam = reg = None
        stored = read(RESULT)["pairs"]
    else:
        work.mkdir(parents=True, exist_ok=True)
        net = Networks(MODELS / "compact")
        cam = reader(MODELS, "focused")
        reg = Registration(MODELS / "registration/registration.onnx")
    pairs = {}
    for k, trial in tasks.items():
        if individual and k != a.case:
            continue
        group = {}
        for side, raw in trial.items():
            if individual and (side == "foil") != a.foil:
                continue
            stem = k + "-" + side
            movie = work / (stem + ".json.gz")
            file = work / (stem + ".json")
            if a.check:
                r = stored[k][side]
            elif not individual and a.resume and movie.is_file() and file.is_file():
                r = read(file)
            else:
                r = run(a, net, cam, reg, raw, movie)
                file.write_text(dumps(r) + "\n")
                # Compare the serialized request, including tuple-to-list conversion.
                r = read(file)
            if r["extension"] != digest(FROZEN):
                raise ValueError("the extension does not match the archived flight")
            scorecard = inspect(
                r, raw, ARM, side, maps, movie if not a.check or a.verify else None
            )
            if a.check and any(r[name] != value for name, value in scorecard.items()):
                raise ValueError("altered grade")
            r.update(scorecard)
            group[side] = r
            if individual:
                (a.out / "command.json").write_text(dumps(r) + "\n")
                print(k, raw["prompt"], r["status"], r["outcome"])
        pairs[k] = group
        if not a.check and not individual:
            print(
                ARM,
                k,
                *(r["outcome"] for r in group.values()),
                *(r["typed_gap_m"] for r in group.values()),
                flush=True,
            )
    if individual:
        return
    doc = dict(
        method=ARM,
        protocol=digest(LOCK),
        extension=digest(FROZEN),
        summary=evaluate(pairs),
        pairs=pairs,
    )
    if not a.check:
        RESULT.write_text(dumps(doc) + "\n")
    if read(RESULT) != doc:
        raise ValueError("water comparison changed")
    print(ARM, doc["summary"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    paths(p)
    p.add_argument("--cache", type=Path, default=ROOT / "runs/water-pairs")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--resume", action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--freeze", action="store_true")
    group.add_argument("--case", choices=list(read(DESIGN)))
    p.add_argument("--map-root", type=Path)
    p.add_argument("--foil", action="store_true")
    p.add_argument("--out", type=Path)
    p.add_argument("--lang", choices=["zh", "en"], default="zh")
    a = p.parse_args()
    if (a.out or a.foil or a.map_root) and not a.case:
        p.error("--out, --foil and --map-root require one --case")
    if a.case and not a.out:
        a.out = ROOT / "runs/water-inspection"
    if a.freeze:
        if RESULT.exists() or FROZEN.exists():
            p.error("extension already exists")
        FROZEN.write_text(dumps(design()) + "\n")
        print(digest(FROZEN))
        return
    if read(FROZEN) != design():
        p.error("experiment files changed")
    execute(a)


if __name__ == "__main__":
    main()
