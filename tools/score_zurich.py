"""Run 84 Zürich missions, 12 target-absent and 3 disconnected controls."""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from zurich_cases import cases

from bevflight.airframe import within_limits
from bevflight.costs import point_distances
from bevflight.geometry import crossed_cells
from bevflight.mission import footprint_distance
from bevflight.model import Land
from bevflight.vision.context import ContextNetworks
from bevflight.vision.urban import Networks
from bevflight.zurich_flights import fly


def score(run, group, route):
    scene = run.scene
    g = scene.grid
    flight = run.metrics()
    lim = scene.limits
    fences = scene.mission.geofences(g)
    direct = sum(
        int(fences[y, x])
        for x, y, *_ in crossed_cells(g, route.start, route.end, lim.radius)
        if g.contains(x, y)
    )
    pos = np.asarray([t.state.position for t in run.ticks])
    dist = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    band = run.policy.weights.influence
    distance_to_solid = point_distances(g, scene.top, pos, radius=lim.radius, span=band)
    elapsed = np.diff([t.time for t in run.ticks])
    in_band = (distance_to_solid[1:] < band) & (distance_to_solid[1:] > 0)
    contact = any(np.isfinite(t.clearance) and t.clearance <= 0 for t in run.ticks)
    collision_free = not contact and run.status != "collision"
    speed = np.array([t.state.velocity for t in run.ticks])
    horizontal = float(np.linalg.norm(speed[:, :2], axis=1).max())
    climb = float(max(0.0, speed[:, 2].max()))
    descent = float(max(0.0, -speed[:, 2].min()))
    dynamics = (
        flight["peak_accel_mps2"] <= lim.accel + 1e-6
        and flight["peak_jerk_mps3"] <= lim.jerk + 1e-6
    )
    if lim.body_model:
        dynamics = within_limits(
            dict(
                flight,
                horizontal_peak_mps=horizontal,
                climb_peak_mps=climb,
                descent_peak_mps=descent,
            ),
            lim,
        )
    ok = run.status == "arrived"
    error = None
    ratio = None
    share_10 = None
    if group in ("corridor", "road"):
        label = Land.WATER if group == "corridor" else Land.ROAD
        distance = footprint_distance(scene.semantic == label, g.cell)
        ids = np.asarray([g.index(*p[:2]) for p in pos[1:]], int).reshape(-1, 2)
        x, y = ids.T
        offsets = distance[y.clip(0, g.height - 1), x.clip(0, g.width - 1)]
        within = offsets <= 20.0
        share_10 = float(dist[offsets <= 10.0].sum() / max(1e-8, dist.sum()))
        ratio = float(dist[within].sum() / max(1e-8, dist.sum()))
        ok &= ratio >= 0.8
    elif group == "patrol":
        ok &= run.search.leg == len(route.via)
    elif group == "fixed":
        ok &= np.max(abs(pos[:, 2] - route.start[2])) <= 0.1
    elif group == "search":
        # Manual middle court read from the orthophoto and a swisstopo pitch
        # centre. Only the scorer ever sees these coordinates.
        target = (151.1, 938.2) if route.query == "clay tennis courts" else (432.0, 533.1)
        error = float(np.linalg.norm(pos[-1, :2] - target))
        ok &= run.search.locked and error <= 10.0
    elif group == "enclosed":
        ok = run.status == "no_path" and flight["distance_m"] < 12.0
    elif group == "absent":
        ok = run.status == "search_exhausted" and not run.search.locked
    elif group in ("roofs", "closures") and not direct:
        raise ValueError("challenge needs a straight-line fence intersection")
    if group == "relief" and abs(route.start[2] - route.end[2]) < 50:
        raise ValueError("relief task must gain or lose 50 m")
    safe = (
        dynamics
        and collision_free
        and run.status not in ("collision", "outside", "zone_violation")
        and flight["min_z_m"] >= lim.z_min - 0.1
        and flight["peak_z_m"] <= lim.z_max + 0.1
    )
    seam = max(
        flight[k] for k in ("peak_switch_dp_m", "peak_switch_dv_mps", "peak_switch_da_mps2")
    )
    row = dict(
        case=scene.name,
        group=group,
        tile=route.tile,
        status=run.status,
        pass_mission=int(ok and collision_free),
        safe=int(safe),
        collision_free=int(collision_free),
        band_m=band,
        band_weight=run.policy.weights.proximity,
        time_in_band_s=float(elapsed[in_band].sum()),
        distance_in_band_m=float(dist[in_band].sum()),
        share_in_band=float(dist[in_band].sum() / max(1e-8, dist.sum())),
        hard_offset_m=lim.clearance,
        fence_cells_on_chord=direct,
        within_20m_water=ratio if group == "corridor" else None,
        within_20m_road=ratio if group == "road" else None,
        within_10m_corridor=share_10,
        target_error_m=error,
        seam_max_jump=seam,
        **{
            k: flight[k]
            for k in [
                "time_s",
                "goal_error_m",
                "distance_m",
                "min_gap_m",
                "min_z_m",
                "peak_z_m",
                "final_speed_mps",
                "peak_accel_mps2",
                "peak_jerk_mps3",
                "replans",
                "proposals",
                "retained_joins",
                "frontier_renewals",
                "risk_updates",
                "yaw_travel_deg",
                "yaw_rate_p95_dps",
                "yaw_rate_peak_dps",
                "yaw_reversals_10deg",
                "course_travel_deg",
                "yaw_accel_peak_dps2",
                "lateral_peak_mps2",
                "tilt_peak_deg",
                "switch_speed_step_mps",
                "switch_velocity_step_mps",
                "switch_yaw_step_deg",
                "switch_course_step_deg",
                "switch_course_samples",
                "switch_accel_step_mps2",
                "peak_switch_dp_m",
                "peak_switch_dv_mps",
                "peak_switch_da_mps2",
                "peak_switch_command_step_mps",
            ]
        },
        horizontal_peak_mps=horizontal,
        climb_peak_mps=climb,
        descent_peak_mps=descent,
        **{
            k: flight[k]
            for k in [
                "cruise_target_mps",
                "comfort_rms",
                "comfort_p95",
                "cruise_std_mps",
                "cruise_share",
                "speed_reversals",
                "expanded",
                "observations",
                "map_bytes",
            ]
        },
        detail=run.detail,
    )
    return {k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}


def manifest():
    return {
        key: dict(group=group, route=asdict(route), launch=launch, perturb=perturb, seed=seed)
        for key, (group, route, launch, perturb, seed) in cases().items()
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("examples/zurich"))
    cli.add_argument("--models", type=Path, default=Path("examples/zurich/balanced"))
    cli.add_argument("--encoder", type=Path)
    cli.add_argument("--refine", type=Path)
    cli.add_argument("--surround", action="store_true")
    cli.add_argument(
        "--context",
        action="store_true",
        help="rotate and marginalize the BEV head, then reproject into camera space",
    )
    cli.add_argument("--device", default="onnx", choices=("onnx", "auto", "cpu", "mps", "cuda"))
    cli.add_argument("--memory-gib", type=float, default=3.0)
    cli.add_argument("--out", type=Path, default=Path("runs/urban-flights.csv"))
    cli.add_argument("--manifest", type=Path)
    cli.add_argument("--include", nargs="+", help="case id, group or launch name")
    args = cli.parse_args()
    if args.manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(manifest(), sort_keys=True, indent=2) + "\n")
        return
    device = args.device
    if device != "onnx":
        from bevflight.vision.runtime import setup, used_mib

        device = setup(device, memory_gib=args.memory_gib)
    if args.context and (not args.refine or not args.surround):
        cli.error("context requires --surround and --refine")
    kind = ContextNetworks if args.context else Networks
    models = kind(args.models, device, args.encoder, args.refine, surround=args.surround)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    selected = [
        (k, v)
        for k, v in cases().items()
        if not args.include or {k, k.split("-")[-1], v[0]}.intersection(args.include)
    ]
    if not selected:
        cli.error("no cases selected")
    with args.out.open("w", newline="") as f:
        for i, (name, (group, route, launch, perturb, seed)) in enumerate(selected):
            start = time.perf_counter()
            run = fly(
                args.root,
                models,
                name,
                route=route,
                launch=launch,
                seed=seed,
                perturb=perturb,
                viewer=False,
            )
            row = score(run, group, route)
            row.update(
                device=device,
                sampled_driver_mib=0 if device == "onnx" else used_mib(device),
                heads=args.models.name,
                cameras=5 if args.surround else 2,
                range_heads=int(models.refine),
                context=int(args.context),
                mesh=1,
                temporal_residual=int(models.temporal),
                horizon_penalty=run.policy.horizon_penalty,
            )
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(
                f"{i + 1}/{len(selected)}",
                name,
                "PASS" if row["pass_mission"] else "FAIL",
                run.status,
                row["time_s"],
                "band_s",
                row["time_in_band_s"],
                "z",
                row["min_z_m"],
                row["peak_z_m"],
                "wall",
                round(time.perf_counter() - start, 1),
                run.detail,
                flush=True,
            )


if __name__ == "__main__":
    main()
