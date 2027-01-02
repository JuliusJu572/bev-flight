"""Paired landmark commands in the Limmat valley.

Selection only queries geometry. The command simulator, trained networks,
RGB-only prior, map prior and scoring rule are those used in the earlier
panels. Both arms fly every trial. Retain all failures and negative controls.
"""

from __future__ import annotations

import argparse
import gzip
from collections import Counter
from dataclasses import asdict
from itertools import combinations
from math import dist
from pathlib import Path

from active_study import BASE, INSPECT, LABELS, MODELS, ROOT, registry
from command_study import audit, choose
from field_trial import digest, load
from geography import VALLEY, area
from score_zurich import score
from verify_tiles import verify as verify_map

from bevflight.active_survey import fly_active
from bevflight.command import Request, readout
from bevflight.model import Land
from bevflight.report import dumps, payload
from bevflight.vision.chart import Chart
from bevflight.vision.cover import Cover, SurveyGuide
from bevflight.vision.inspection import Inspector
from bevflight.vision.urban import Networks

DEST = BASE / "valley"
LOCK = DEST / "protocol.json"
PANEL = DEST / "requests.json"
AERIAL = MODELS / "valley"
COVER = MODELS / "valley-cover"
ARMS = ("aerial", "survey")
SEED = 1170137
REPEAT = ("a", "b", "c")
CUES = (Land.WATER, Land.ROAD)
INVENTORY = BASE / "valley-tiles.json"


def design(root: Path) -> dict:
    """Same rejection sampler as the previous trials. No model or cost queries."""
    verify_map(root, INVENTORY)
    used = {}
    batches = {}
    for draw, key in enumerate(REPEAT):
        orders = {}
        for g, group in enumerate(LABELS):
            for i in range(len(VALLEY)):
                seed = SEED + 1000 * draw + 100 * g + i
                # Rotate through all tiles. Switch only when a physical
                # opportunity/negative cannot be drawn within the fixed budget.
                j = (i + g * 3 + draw * 3) % len(VALLEY)
                for t in (*VALLEY[j:], *VALLEY[:j]):
                    try:
                        req = choose(root, group, t, i, used, seed, absent_cue=Land.WATER)
                    except ValueError as err:
                        if "no bounded survey" not in str(err):
                            raise
                    else:
                        break
                else:
                    raise ValueError("no eligible survey")
                orders[f"{group}-{i + 1:02d}"] = asdict(req)
            print("designed", key, group, flush=True)
        batches[key] = orders
    return batches


def inventory(tasks):
    if set(tasks) != set(REPEAT):
        raise ValueError("missing batch")
    required = {f"{g}-{i + 1:02d}" for i in range(8) for g in LABELS}
    starts, slots, speeds = [], Counter(), Counter()
    noisy = 0
    for p, orders in tasks.items():
        if set(orders) != required or {s["tile"] for s in orders.values()} != set(
            area(valley=True)
        ):
            raise ValueError("incomplete task set")
        for name, s in orders.items():
            r = Request.from_json(s)
            x, y = (1000 * int(v) for v in r.tile.split("-"))
            starts.append((x + r.start[0], y + r.start[1]))
            slots[r.tile] += 1
            speeds[str(int(r.speed))] += 1
            noisy += int(r.perturb)
            if (
                r.seed
                != SEED
                + 1000 * REPEAT.index(p)
                + 100 * LABELS.index(name.split("-")[0])
                + int(name[-2:])
                - 1
            ):
                raise ValueError("changed draw")
    gap = min(dist(a, b) for a, b in combinations(starts, 2))
    if gap < 55 or noisy != 72 or len(set(starts)) != 144:
        raise ValueError("launch uniqueness or perturbation balance")
    return dict(
        seed=SEED,
        prompts=len(starts),
        launches_by_tile=dict(slots),
        speeds=dict(speeds),
        exposure_and_noise=noisy,
        nearest_m=round(gap, 3),
    )


def protocol():
    if registry() != load(BASE / "outer-lock.json"):
        raise ValueError("core programs changed")
    prev = load(BASE / "canton/protocol.json")
    if any(digest(ROOT / p) != s for p, s in prev["sha256"].items()):
        raise ValueError("cantonal policy changed")
    paths = [
        ROOT / "tools/valley_study.py",
        ROOT / "tools/geography.py",
        ROOT / "tools/verify_tiles.py",
        ROOT / "src/bevflight/simulation.py",
        BASE / "outer-lock.json",
        BASE / "canton/protocol.json",
        INVENTORY,
        PANEL,
        AERIAL / "tiles.json",
        COVER / "tiles.json",
    ]
    meta = load(AERIAL / "tiles.json")
    if meta["model_sha256"] != digest(MODELS / "charts/decoder.safetensors"):
        raise ValueError("unexpected model")
    if load(INVENTORY)["split"] != {"valley": list(VALLEY)}:
        raise ValueError("unexpected geography")
    if set(meta["tiles"]) != set(VALLEY) or set(Cover(COVER).keys) != set(VALLEY):
        raise ValueError("missing input")
    for t in VALLEY:
        for cue in CUES:
            Chart(AERIAL).probability(t, (0, 0, 1000, 1000), cue)
        Cover(COVER).read(t, (0, 0, 1000, 1000))
    return dict(
        survey=inventory(load(PANEL)),
        arms=list(ARMS),
        batches=list(REPEAT),
        rule="Exceed 90% in each group over 24 trials, with no physical violations.",
        negatives="No mapped water along the scan. Stop without executing any turn.",
        comparison="Either prior may share sources with the reference. This is a geographic transfer test, not sensor-only flight.",
        sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in paths},
    )


def record(root, name, spec, arm, net, inspector, prior):
    req = Request.from_json(spec)
    run = fly_active(root, net, req, inspector, prior, name=name, viewer=True)
    info = readout(run, req)
    proof = run.search.optical_proof
    info.update(
        flight=score(run, "fixed", req.route()),
        end=run.ticks[-1].state.position,
        map_used=arm == "survey" and req.order.cue in CUES,
        proof=[{k: v for k, v in frame.items() if k != "photo"} for frame in proof],
    )
    trace = payload(run)
    trace.update(
        confirmation=proof,
        survey_prior=info["map_used"],
        display_title=[req.order.describe("en"), req.order.describe("zh")],
    )
    return info, trace


def fly(a, arm, batch, orders):
    net, ins = Networks(MODELS / "compact"), Inspector(ROOT / INSPECT)
    prior = Chart(AERIAL)
    if arm == "survey":
        prior = SurveyGuide(prior, Cover(COVER))
    stamp = dict(arm=arm, batch=batch, protocol=digest(LOCK), source=prior.digest)
    folder = a.cache / arm / batch
    folder.mkdir(parents=True, exist_ok=True)
    rows = {}
    for key, spec in orders.items():
        log, archive = folder / (key + ".json"), folder / (key + ".json.gz")
        if a.resume and log.exists() and archive.exists():
            row = load(log)
            if (
                row["request"] != spec
                or row["runtime"] != stamp
                or row["archive"] != digest(archive)
            ):
                raise ValueError("stale cache")
        else:
            row, trace = record(a.root, key, spec, arm, net, ins, prior)
            with gzip.open(archive, "wt", encoding="utf8", compresslevel=2) as f:
                f.write(dumps(trace, compact=True))
            del trace
            row.update(runtime=stamp, archive=digest(archive))
            log.write_text(dumps(row) + "\n")
            row = load(log)
        rows[key] = row
        print(
            arm,
            batch,
            key,
            row["status"],
            row["followed"],
            row["reference_distance_m"],
            row["flight"]["safe"],
            flush=True,
        )
    report = dict(runtime=stamp, cases=rows, summary=audit(orders, rows))
    (DEST / f"{arm}-{batch}.json").write_text(dumps(report) + "\n")
    print(arm, batch, report["summary"], flush=True)


def verify_report(arm, batch, orders):
    data = load(DEST / f"{arm}-{batch}.json")
    sources = Chart(AERIAL)
    if arm == "survey":
        sources = SurveyGuide(sources, Cover(COVER))
    meta = dict(arm=arm, batch=batch, protocol=digest(LOCK), source=sources.digest)
    rows = data["cases"]
    if set(rows) != set(orders) or data["runtime"] != meta:
        raise ValueError("flight provenance")
    if audit(orders, rows) != data["summary"]:
        raise ValueError("incorrect summary")
    for k, r in rows.items():
        cue = Request.from_json(orders[k]).order.cue
        if r["runtime"] != meta or r["map_used"] != (arm == "survey" and cue in CUES):
            raise ValueError("flight source")
        proof = r["proof"]
        if r["legs"]:
            times = [q["time"] for q in proof]
            if len(times) != 3 or times != sorted(set(times)) or times[-1] - times[0] > 5:
                raise ValueError("not a three-pose confirmation")
            for q in proof:
                uv = q["pixel"]
                if (uv is None and cue in CUES) or (
                    uv is not None and not (0 <= uv[0] < 512 and 0 <= uv[1] < 336)
                ):
                    raise ValueError("incomplete view evidence")
        elif proof:
            raise ValueError("turn evidence but no legs")
    return data


def outcome(arm, tasks):
    rows = {}
    groups = {k: dict(passed=0, total=0, failed=[]) for k in LABELS}
    errors = []
    ends = set()
    for b, orders in tasks.items():
        d = verify_report(arm, b, orders)
        for k, v in d["summary"]["groups"].items():
            groups[k]["passed"] += v["passed"]
            groups[k]["total"] += v["total"]
            groups[k]["failed"] += [b + "/" + n for n in v["failed"]]
        errors += [b + "/" + n for n in d["summary"]["unsafe"]]
        for name, r in d["cases"].items():
            ends.add((r["request"]["tile"], *(round(z, 1) for z in r["end"][:2])))
            rows[b + "/" + name] = r
    if any(v["total"] != 24 for v in groups.values()):
        raise ValueError("incomplete family")
    s = dict(
        groups=groups,
        passed=sum(v["passed"] for k, v in groups.items() if k != "absent"),
        total=120,
        unsafe=errors,
        unique_starts=len(rows),
        unique_final_positions=len(ends),
        accepted=not errors and all(v["passed"] > 0.90 * v["total"] for v in groups.values()),
    )
    return s, rows


def compare(tasks):
    a, left = outcome("aerial", tasks)
    b, right = outcome("survey", tasks)
    changed, unaffected = [], 0
    for k, row in left.items():
        alt = right[k]
        if row["request"] != alt["request"]:
            raise ValueError("unmatched arms")
        # Rankings for buildings and trees are unaffected. Confirm this in
        # the flights instead of copying identical metrics between arms.
        if not alt["map_used"]:
            unaffected += 1
            for attr in ("status", "end", "legs", "proof", "flight"):
                if row[attr] != alt[attr]:
                    changed.append([k, attr])
    miss_a = {k for v in a["groups"].values() for k in v["failed"]}
    miss_b = {k for v in b["groups"].values() for k in v["failed"]}
    return dict(
        aerial=a,
        survey=b,
        recovered=sorted(miss_a - miss_b),
        regressions=sorted(miss_b - miss_a),
        still_failed=sorted(miss_a & miss_b),
        both_pass=len(left) - len(miss_a | miss_b),
        unaffected_by_design=unaffected,
        unexpected_differences=changed,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "runs/valley")
    p.add_argument("--cache", type=Path, default=ROOT / "runs/valley-flights")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--batches", nargs="+", choices=REPEAT, default=list(REPEAT))
    p.add_argument("--resume", action="store_true")
    choice = p.add_mutually_exclusive_group()
    for key in ("design", "freeze", "summarize", "check"):
        choice.add_argument("--" + key, action="store_true")
    a = p.parse_args()
    if a.design:
        if LOCK.exists() or PANEL.exists():
            p.error("use the published task list")
        tasks = design(a.root)
        print(inventory(tasks))
        DEST.mkdir(exist_ok=True)
        PANEL.write_text(dumps(tasks) + "\n")
        return
    tasks = load(PANEL)
    if a.freeze:
        if LOCK.exists() or set(DEST.glob("*.json")) != {PANEL}:
            p.error("freeze once, before any flight")
        LOCK.write_text(dumps(protocol()) + "\n")
        print("protocol", digest(LOCK))
        return
    if load(LOCK) != protocol():
        raise ValueError("changed inputs")
    if a.summarize or a.check:
        result = compare(tasks)
        path = DEST / "comparison.json"
        if a.check and result != load(path):
            raise ValueError("incorrect paired result")
        if not a.check:
            path.write_text(dumps(result) + "\n")
        for arm in ARMS:
            r = result[arm]
            print(arm, r["passed"], r["total"], "unsafe", r["unsafe"], "accepted", r["accepted"])
        print("gains", result["recovered"], "losses", result["regressions"])
        return
    verify_map(a.root, INVENTORY)
    for b in a.batches:
        for arm in a.arms:
            fly(a, arm, b, tasks[b])


if __name__ == "__main__":
    main()
