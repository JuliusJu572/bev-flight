"""Paired closed-loop test for compressed and batched ONNX models.

Use the first two route geometries in every navigation family, with nominal
and exposure/noise launches respectively, plus two distinct negative cases.
Do not use release timetables as a substitute for measured throughput.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from score_bends import bends
from score_zurich import score
from zurich_cases import cases

from bevflight.report import dumps
from bevflight.vision.deployment import Pack
from bevflight.zurich_flights import fly

PRECISIONS = ("fp32", "fp16", "fp8")
PACKS = [
    f"{profile}-{precision}{suffix}"
    for profile, suffix in (("lite", ""), ("portable", "-r2"), ("portable", ""))
    for precision in PRECISIONS
]


def suite():
    full = cases()
    full.update({k: ("corridor", *v) for k, v in bends().items()})
    tasks = {
        f"{kind}-{launch}": full[f"{kind}-{launch}"]
        for kind in (
            "fixed",
            "corridor",
            "roofs",
            "closures",
            "relief",
            "patrol",
            "search",
            "bend",
        )
        for launch in ("1-level", "2-glare")
    }
    for key in ("roofs-4-level", "absent-1-glare"):
        tasks[key] = full[key]
    return tasks


def audit(rows, pack, tasks):
    if set(rows) != set(tasks):
        raise ValueError("unpaired missions")
    failures = []
    controls = 0
    arrived = 0
    safe = 0
    for name, (group, route, *_) in tasks.items():
        row = rows[name]
        if (
            row["case"] != name
            or row["group"] != group
            or row["tile"] != route.tile
            or row["cruise_target_mps"] != route.speed
            or row["pack"] != pack
        ):
            raise ValueError("wrong geometry, scenario or pace")
        valid = (
            row["safe"] == 1
            and row["collision_free"] == 1
            and row["min_gap_m"] > 0
            and row["seam_max_jump"] <= 1.0e-4
            and row["hard_offset_m"] == 0
            and row["band_m"] == 5
        )
        safe += int(valid)
        expected = {"enclosed": "no_path", "absent": "search_exhausted"}.get(group, "arrived")
        passed = valid and row["pass_mission"] == 1 and row["status"] == expected
        if group == "corridor":
            passed &= row["within_20m_water"] >= 0.8
        if not passed:
            failures.append(name)
        elif expected == "arrived":
            arrived += 1
        else:
            controls += 1
    return dict(
        positives=16,
        success=arrived,
        controls=controls,
        total_controls=2,
        safe=safe,
        failed=failures,
        accepted=arrived / 16 > 0.90 and controls == 2 and safe == len(rows),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("examples/zurich"))
    p.add_argument("--out", type=Path, default=Path("reports/deploy/flights"))
    p.add_argument("--packs", nargs="+", choices=PACKS, default=PACKS)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    tasks = suite()
    protocol = {
        n: dict(group=g, route=asdict(r), launch=initial, perturb=q, seed=s)
        for n, (g, r, initial, q, s) in tasks.items()
    }
    fingerprint = hashlib.sha256(dumps(protocol, compact=True).encode()).hexdigest()
    a.out.mkdir(parents=True, exist_ok=True)
    for key in a.packs:
        folder = a.root / "deploy" / key
        token = hashlib.sha256((folder / "manifest.json").read_bytes()).hexdigest()
        dest = a.out / (key + ".json")
        record = dict(missions_sha=fingerprint, pack_sha=token, rows={})
        if a.check or (a.resume and dest.exists()):
            record = json.loads(dest.read_text())
            if record["missions_sha"] != fingerprint or record["pack_sha"] != token:
                raise ValueError("incompatible checkpoint")
        rows = record["rows"]
        if not a.check:
            net = Pack(folder, key.split("-")[0])
            for name, (group, r, initial, q, s) in tasks.items():
                if name in rows:
                    continue
                start = perf_counter()
                # Keep this nine-pack precision comparison on its original
                # common revision. The fusion study uses the final approach.
                run = fly(
                    a.root,
                    net,
                    name,
                    route=r,
                    launch=initial,
                    seed=s,
                    perturb=q,
                    viewer=False,
                    terminal_view=False,
                )
                row = score(run, group, r)
                row.update(pack=key, wall_s=round(perf_counter() - start, 3))
                rows[name] = row
                dest.write_text(dumps(record) + "\n")
                print(
                    key,
                    name,
                    row["status"],
                    row["pass_mission"],
                    row["safe"],
                    row["wall_s"],
                    flush=True,
                )
                del run
            del net
        result = audit(rows, key, tasks)
        if a.check:
            if result != record["summary"]:
                raise ValueError("grade mismatch")
        else:
            record["summary"] = result
            dest.write_text(dumps(record) + "\n")
        print(key, result, flush=True)


if __name__ == "__main__":
    main()
