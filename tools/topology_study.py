"""Confirm single-policy changes on the old cases and a last new panel.

Historical flights can motivate changes. These are paired regression tests,
not more original requests. Freeze the east launch list, both auxiliary
maps and all four policies before scoring any east request.
"""

from __future__ import annotations

import argparse
import gzip
from collections import Counter
from dataclasses import asdict
from itertools import combinations
from math import dist
from pathlib import Path

from active_study import BASE, INSPECT, LABELS, MODELS, ROOT
from command_study import audit, choose
from cue_outcomes import reason
from east_panel import EAST
from east_panel import verify as verify_east
from field_trial import digest, load
from registered_study import LOCK as ORIGINAL
from registered_study import PANELS as PREVIOUS
from registered_study import WEIGHTS, archive
from registered_study import model as original_model
from registered_study import protocol as original_protocol
from registered_study import requests as original_requests
from valley_study import record
from verify_tiles import verify

from bevflight.command import Request
from bevflight.model import Land
from bevflight.report import dumps
from bevflight.vision.chart import Chart
from bevflight.vision.cover import Cover, SurveyGuide
from bevflight.vision.inspection import Inspector
from bevflight.vision.registration import RegisteredGuide, Registration
from bevflight.vision.topology import SUPPORTED, TopologyGuide, verifier
from bevflight.vision.urban import Networks

BASELINE = ("aerial", "survey", "registered")
ALL = (*BASELINE, "topology")
FINAL = ("east1", "east2", "east3")
PANELS = PREVIOUS + FINAL
SEED = 4432871
DEST = BASE / "topology"
LOCK = DEST / "protocol.json"
TEST = BASE / "east"
TRIALS = TEST / "requests.json"
EAST_LOCK = TEST / "protocol.json"
MANIFEST = BASE / "east-tiles.json"


def design(root):
    verify_east(root, MANIFEST)
    batches = {}
    starts = {}
    for i, panel in enumerate(FINAL):
        cases = {}
        for g, group in enumerate(LABELS):
            for j in range(len(EAST)):
                seed = SEED + i * 1000 + g * 100 + j
                offset = (j + 3 * g + 3 * i) % len(EAST)
                for tile in (*EAST[offset:], *EAST[:offset]):
                    try:
                        req = choose(root, group, tile, j, starts, seed, absent_cue=Land.WATER)
                    except ValueError as ex:
                        if "no bounded survey" not in str(ex):
                            raise
                    else:
                        break
                else:
                    raise ValueError("no feasible command in panel")
                cases[f"{group}-{j + 1:02d}"] = asdict(req)
            print("designed", panel, group, flush=True)
        batches[panel] = cases
    return batches


def inventory():
    batches = load(TRIALS)
    if set(batches) != set(FINAL):
        raise ValueError("incomplete east panel")
    positions = []
    tiles = Counter()
    speeds = Counter()
    noisy = 0
    for i, p in enumerate(FINAL):
        if set(batches[p]) != {f"{g}-{i + 1:02d}" for g in LABELS for i in range(8)}:
            raise ValueError("incomplete task set")
        for k, request in batches[p].items():
            r = Request.from_json(request)
            if r.seed != SEED + 1000 * i + 100 * LABELS.index(k.split("-")[0]) + int(k[-2:]) - 1:
                raise ValueError("changed random draw")
            x, y = (int(v) * 1000 for v in r.tile.split("-"))
            positions.append((x + r.start[0], y + r.start[1]))
            tiles[r.tile] += 1
            speeds[str(int(r.speed))] += 1
            noisy += int(r.perturb)
    shortest = min(dist(s, t) for s, t in combinations(positions, 2))
    if shortest < 55 or set(tiles) != set(EAST) or noisy != 72:
        raise ValueError("unbalanced sample or nearby starts")
    return dict(
        seed=SEED,
        batches=list(FINAL),
        starts=len(set(positions)),
        nearest_m=round(shortest, 3),
        speeds=dict(speeds),
        tiles=dict(tiles),
        perturbed=noisy,
    )


def requests(panel):
    return load(TRIALS)[panel] if panel in FINAL else original_requests(panel)


def asset(panel, method):
    if panel not in FINAL:
        if method != "topology":
            raise ValueError("use the original panel runner")
        prior = original_model(panel)
        return TopologyGuide(prior.aerial, prior.cover, prior.model)
    chart = Chart(MODELS / "east")
    if method == "aerial":
        return chart
    cover = Cover(MODELS / "east-cover")
    if method == "survey":
        return SurveyGuide(chart, cover)
    reg = Registration(WEIGHTS)
    if method == "registered":
        return RegisteredGuide(chart, cover, reg)
    if method != "topology":
        raise ValueError("unknown method")
    return TopologyGuide(chart, cover, reg)


def output(panel, method):
    if panel in FINAL:
        return TEST / f"{method}-{panel}.json"
    if method != "topology":
        raise ValueError("use reports of the original study")
    return DEST / (panel + ".json")


def provenance(files):
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(files)}


def protocol():
    if original_protocol() != load(ORIGINAL):
        raise ValueError("previous policy changed")
    return dict(
        previous_requests=sum(len(requests(p)) for p in PREVIOUS),
        development=list(PREVIOUS),
        held_out=list(FINAL),
        methods=list(ALL),
        changes=[
            "area and average cross-map support per connected water body",
            "registered road scores",
            "raised plateau check on live RGB and range",
            "roof survey as a secondary prior",
        ],
        unchanged="Three position-spaced votes, motion, collision and mission scoring rules",
        exploratory="Prior panels, including the Limmat valley, were used for feedback. Pilot flights excluded.",
        sha256=provenance(
            [
                ORIGINAL,
                Path(__file__).resolve(),
                ROOT / "tools/east_panel.py",
                ROOT / "src/bevflight/vision/topology.py",
                ROOT / "src/bevflight/survey_cli.py",
            ]
        ),
    )


def east_protocol():
    if protocol() != load(LOCK):
        raise ValueError("component policy changed")
    survey = inventory()
    if set(EAST) & {q["tile"] for p in PREVIOUS for q in requests(p).values()}:
        raise ValueError("not new geography")
    rgb = Chart(MODELS / "east")
    cover = Cover(MODELS / "east-cover")
    if set(cover.keys) != set(EAST) or set(rgb.meta["tiles"]) != set(EAST):
        raise ValueError("wrong forecast tiles")
    if rgb.meta["model_sha256"] != digest(MODELS / "charts/decoder.safetensors"):
        raise ValueError("decoder changed")
    for k in EAST:
        for j in SUPPORTED:
            rgb.probability(k, (0, 0, 1000, 1000), j)
        cover.read(k, (0, 0, 1000, 1000))
    return dict(
        survey=survey,
        methods=list(ALL),
        scoring="Above 90% in each family across 24 requests, no safety flags. Absent requests must stop.",
        data="Contiguous east 2 km by 4 km. No model training or task-policy selection on these tiles.",
        sha256=provenance(
            [LOCK, TRIALS, MANIFEST, MODELS / "east/tiles.json", MODELS / "east-cover/tiles.json"]
        ),
    )


def runtime(panel, method, guide):
    return dict(
        panel=panel,
        arm=method,
        source=guide.digest,
        protocol=digest(EAST_LOCK if panel in FINAL else LOCK),
    )


def flight(root, k, spec, method, net, ins, guide):
    cue = Request.from_json(spec).order.cue
    optical = verifier(ins, cue) if method == "topology" else ins
    variant = "survey" if method != "aerial" else "aerial"
    data, trace = record(root, k, spec, variant, net, optical, guide)
    used = cue in SUPPORTED if method == "topology" else data["map_used"]
    data["map_used"] = trace["survey_prior"] = used
    return data, trace


def run(a, panel, method):
    if panel in FINAL:
        root = a.east
        verify_east(root, MANIFEST)
    else:
        asset_name = archive(panel)
        root = getattr(a, asset_name)
        verify(root, BASE / (asset_name + "-tiles.json"))
    guide = asset(panel, method)
    net = Networks(MODELS / "compact")
    ins = Inspector(ROOT / INSPECT)
    stamp = runtime(panel, method, guide)
    folder = a.cache / method / panel
    folder.mkdir(exist_ok=True, parents=True)
    orders = requests(panel)
    cases = {}
    for k, spec in orders.items():
        log = folder / (k + ".json")
        raw = folder / (k + ".json.gz")
        if not a.resume or not log.exists() or not raw.exists():
            data, trace = flight(root, k, spec, method, net, ins, guide)
            with gzip.open(raw, "wt", encoding="utf8", compresslevel=2) as stream:
                stream.write(dumps(trace, compact=True))
            del trace
            data.update(runtime=stamp, archive=digest(raw))
            log.write_text(dumps(data) + "\n", encoding="utf8")
        r = load(log)
        if r["runtime"] != stamp or r["request"] != spec or r["archive"] != digest(raw):
            raise ValueError("mismatched cached result")
        cases[k] = r
        print(
            panel,
            method,
            k,
            reason(k, r),
            r["status"],
            r["reference_distance_m"],
            r["flight"]["safe"],
            flush=True,
        )
    result = dict(runtime=stamp, cases=cases, summary=audit(orders, cases))
    output(panel, method).write_text(dumps(result) + "\n", encoding="utf8")
    return result


def inspect(panel, method):
    data = load(output(panel, method))
    meta = runtime(panel, method, asset(panel, method))
    rows = data["cases"]
    if meta != data["runtime"] or data["summary"] != audit(requests(panel), rows):
        raise ValueError("unexpected runtime metadata or changed flight scores")
    for r in rows.values():
        if r["runtime"] != meta or len(r["archive"]) != 64:
            raise ValueError("wrong log version")
        vote = r["proof"]
        if r["legs"]:
            times = [v["time"] for v in vote]
            if len(times) != 3 or times != sorted(set(times)) or times[-1] - times[0] > 5:
                raise ValueError("invalid time window")
            if r["order"]["cue"] in ("road", "water") and any(v["pixel"] is None for v in vote):
                raise ValueError("linear landmark out of view")
        elif vote:
            raise ValueError("unexpected vote evidence")
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("urban", "field", "outer", "valley", "east"):
        p.add_argument("--" + name, type=Path, default=Path("runs") / name)
    p.add_argument("--cache", type=Path, default=Path("runs/connected"))
    p.add_argument("--methods", choices=ALL, nargs="+", default=["topology"])
    p.add_argument("--panels", choices=PANELS, nargs="+", default=PREVIOUS)
    p.add_argument("--resume", action="store_true")
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--design", action="store_true")
    flags.add_argument("--freeze", action="store_true")
    flags.add_argument("--freeze-east", action="store_true")
    flags.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.design:
        if EAST_LOCK.exists() or TRIALS.exists():
            p.error("east requests already committed")
        TEST.mkdir(exist_ok=True, parents=True)
        TRIALS.write_text(dumps(design(a.east)) + "\n", encoding="utf8")
        print(inventory())
        return
    if a.freeze or a.freeze_east:
        target = LOCK if a.freeze else EAST_LOCK
        if target.exists():
            p.error("protocol already fixed")
        target.parent.mkdir(exist_ok=True, parents=True)
        doc = protocol() if a.freeze else east_protocol()
        target.write_text(dumps(doc) + "\n", encoding="utf8")
        print(target.name, digest(target))
        return
    if protocol() != load(LOCK):
        raise ValueError("component protocol changed")
    if (a.check or set(a.panels) & set(FINAL)) and east_protocol() != load(EAST_LOCK):
        raise ValueError("east protocol changed")
    if a.check:
        for panel in PANELS:
            for method in ALL if panel in FINAL else ("topology",):
                inspect(panel, method)
        print("checked", len(PREVIOUS) * 48 + len(FINAL) * 48 * len(ALL), "flights")
        return
    if set(a.panels) & set(PREVIOUS) and set(a.methods) != {"topology"}:
        p.error("previous panels only run the new policy")
    for panel in a.panels:
        for method in a.methods:
            d = run(a, panel, method)
            print(panel, method, d["summary"]["passed"], "positive commands", flush=True)


if __name__ == "__main__":
    main()
