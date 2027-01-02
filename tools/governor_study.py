"""Rerun every original launch with the historical 9 m/s speed budget.

Preserves the separate uncapped logs and evaluator. Include all 15 controls
and all 12 paired no-follow probes. Four extra flights use the standard cap
to check that the alternative assembly reproduces the historical stack.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from check_zurich import CONTROLS
from city_scores import challenge, read, table
from score_bends import bends, chord_share
from score_release import assignment, inventory, tabulate, write
from score_zurich import score
from zurich_cases import cases

from bevflight.airframe import vehicle_limits, within_limits
from bevflight.governor import fly_limited, governed
from bevflight.zurich_cli import load_profile, options

PROBES = ("fixed-4-glare", "bend-1-level", "search-1-level", "patrol-2-level")
CAP = 9.0
ROOT = Path(__file__).resolve().parents[1] / "reports"


def source(profile):
    return ROOT if profile == "large" else ROOT / profile


def records(folder):
    main = {r["case"]: r for r in table(folder / "urban-flights.csv")}
    main.update(
        {
            r["case"] + ("-plain" if r["variant"] == "plain" else ""): r
            for r in table(folder / "urban-curves.csv")
        }
    )
    return main


def paired(previous, new, strict):
    tasks = inventory()
    if set(previous) != set(new) or set(previous) != set(tasks):
        raise ValueError("different flight sets")
    live = [k for k, (_, g, *_, v) in tasks.items() if g not in CONTROLS and v == "main"]
    if len(live) != 96:
        raise ValueError("missing positive cases")
    for k, (_, _, route, launch, *_) in tasks.items():
        limits = vehicle_limits(route.band, route.speed)
        for d, lim in ((previous, limits), (new, governed(limits, CAP, launch[1]))):
            row = d[k]
            if (
                row["safe"] != "1"
                or row["collision_free"] != "1"
                or not within_limits(row, lim)
                or float(row["seam_max_jump"]) >= 1e-4
                or float(row["min_z_m"]) < route.band[0] - 0.100001
                or float(row["peak_z_m"]) > route.band[1] + 0.100001
            ):
                raise ValueError(f"motion, altitude or contact check failed {k}")
            if row["tile"] != route.tile or limits.target != 8.0:
                raise ValueError("wrong tile or cruise setting")
    cases_changed = [k for k in live if new[k]["distance_m"] != previous[k]["distance_m"]]
    fields = (
        "horizontal_peak_mps",
        "time_s",
        "distance_m",
        "replans",
        "speed_reversals",
        "comfort_rms",
        "peak_jerk_mps3",
        "yaw_reversals_10deg",
        "cruise_std_mps",
        "cruise_share",
    )
    stats = {}
    for field in fields:
        a, b = (np.array([float(d[k][field]) for k in live]) for d in (previous, new))
        if not np.isfinite([a, b]).all():
            raise ValueError(field)
        stats[field] = dict(
            before_mean=float(a.mean()),
            after_mean=float(b.mean()),
            before_max=float(a.max()),
            after_max=float(b.max()),
            reduced=int((b < a).sum()),
            equal=int((a == b).sum()),
            increased=int((a < b).sum()),
            median_delta=float(np.median(b - a)),
        )
    before = [k for k in live if float(previous[k]["horizontal_peak_mps"]) > CAP + 1e-6]
    after = [k for k in live if float(new[k]["horizontal_peak_mps"]) > CAP + 1e-6]
    return dict(
        cap_mps=CAP,
        paired=96,
        controls=15,
        no_follow=12,
        standard_flagged=before,
        governed_flagged=after,
        changed_distances=cases_changed,
        exceeded_airframe=[],
        stats=stats,
        governed=strict,
        delta_cases={
            k: {field: [float(previous[k][field]), float(new[k][field])] for field in fields}
            for k in live
        },
    )


def one(a, net, k, spec, cap):
    name, group, route, launch, perturb, seed, variant = spec
    run = fly_limited(
        a.root,
        net,
        name,
        variant,
        ceiling=cap,
        route=route,
        launch=launch,
        seed=seed,
        perturb=perturb,
        viewer=False,
    )
    row = score(run, group, route)
    row.update(device=net.device, speed_cap_mps=run.scene.limits.cruise)
    if name in bends():
        row.update(
            variant="rules" if variant == "main" else "plain",
            chord_share=chord_share(a.root, route),
            profile=a.profile,
        )
    else:
        if net.device == "onnx":
            used = 0
        else:
            from bevflight.vision.runtime import used_mib

            used = used_mib(net.device)
        row.update(
            sampled_driver_mib=used,
            heads="large" if a.profile == "large" else "compact",
            cameras=2 if a.profile == "lite" else 5,
            range_heads=int(net.refine),
            context=int(a.profile != "lite"),
            mesh=1,
            temporal_residual=int(net.temporal),
            horizon_penalty=run.policy.horizon_penalty,
        )
    if row["speed_cap_mps"] != cap or float(row["horizontal_peak_mps"]) > cap + 1e-6:
        raise ValueError(f"speed cap violated {k}")
    return row


def compare_probe(row, baseline):
    # Different BLAS / GPU implementations may yield tiny numeric differences.
    for k in (
        "status",
        "pass_mission",
        "safe",
        "replans",
        "time_s",
        "distance_m",
        "horizontal_peak_mps",
        "seam_max_jump",
        "comfort_rms",
        "speed_reversals",
        "within_20m_water",
        "target_error_m",
    ):
        if str(row[k]) == baseline[k] or (row[k] is None and not baseline[k]):
            continue
        if not np.isclose(float(row[k]), float(baseline[k]), rtol=1e-6, atol=1e-6):
            raise ValueError(f"assembly differs {row['case']} {k} {row[k]} {baseline[k]}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--check", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--reports", type=Path, default=ROOT / "governor")
    p.add_argument("--cache", type=Path, default=Path("runs/governor"))
    a = p.parse_args()
    if (
        a.profile not in ("lite", "portable", "large")
        or a.fusion
        or a.deploy
        or a.half
        or a.refine
    ):
        p.error("use Large, Portable or Lite in original precision")
    tasks = inventory()
    previous = records(source(a.profile))
    folder = a.reports / a.profile
    folder.mkdir(exist_ok=True, parents=True)
    cache = a.cache / a.profile
    path = folder / "summary.json"
    design = dict(profile=a.profile, task_sha256=assignment(tasks), cap_mps=CAP, target=8.0)
    if a.check:
        log = read(path)
        probes = log["probes"]
        new = records(folder)
    else:
        net = load_profile(a)
        cache.mkdir(exist_ok=True, parents=True)
        rows = {}
        probes = {}
        order = [(k, 12.0) for k in PROBES] + [(k, CAP) for k in tasks]
        for i, (k, cap) in enumerate(order, 1):
            t = perf_counter()
            pending = cache / f"{k}-{cap:g}.json"
            if a.resume and pending.exists():
                data = read(pending)
                if data["design"] != design or data["row"]["speed_cap_mps"] != cap:
                    raise ValueError("cache settings mismatch")
                row = data["row"]
            else:
                row = one(a, net, k, tasks[k], cap)
                write(pending, dict(design=design, row=row))
            if cap == CAP:
                rows[k] = row
            else:
                probes[k] = row
                compare_probe(row, previous[k])
            print(
                i,
                a.profile,
                cap,
                k,
                row["status"],
                row["pass_mission"],
                row["safe"],
                row["horizontal_peak_mps"],
                round(perf_counter() - t, 3),
                flush=True,
            )
        tabulate(folder / "urban-flights.csv", [rows[k] for k in cases()], False)
        tabulate(
            folder / "urban-curves.csv",
            [rows[k] for k in tasks if rows[k]["case"] in bends()],
            False,
        )
        new = records(folder)
    if set(probes) != set(PROBES) or any(float(v["speed_cap_mps"]) != CAP for v in new.values()):
        raise ValueError("incomplete cap probes")
    for k in PROBES:
        compare_probe(probes[k], previous[k])
    strict = challenge(folder, a.profile, manifests=ROOT)
    original = challenge(source(a.profile), a.profile, manifests=ROOT)
    report = paired(previous, new, strict)
    if sorted(report["standard_flagged"]) != original["unsafe"]:
        raise ValueError("a previous flag was not explained by the additional speed budget")
    data = dict(design=design, probes=probes, report=report)
    if a.check and log != data:
        raise ValueError("governor summary mismatch")
    if not a.check:
        write(path, data)
    print(a.profile, strict["successes"], "/96", strict["unsafe"], strict["failed"])
    if not strict["accepted"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
