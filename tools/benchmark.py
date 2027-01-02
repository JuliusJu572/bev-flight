"""Run a fixed, inspectable matrix of closed-loop flights. No ground-truth rescue."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from math import radians
from pathlib import Path

from bevflight.model import FlightState
from bevflight.navigation import Policy
from bevflight.simulation import MODES, simulate
from bevflight.world import load_scene, names

STARTS = {
    "nominal": None,
    "rest": (0, 0, 0),
    "minus25": (-25, 4, 6),
    "plus25": (25, 2, -9),
    "oblique": (60, 2, 0),
}
BLOCKED = {"basin", "sealed"}


def flight(task):
    name, preset, mode, raw, model, comfort, device, budget = task
    scene = load_scene(name)
    if preset != "nominal":
        yaw, speed, pitch = STARTS[preset]
        scene = replace(
            scene,
            initial=FlightState(
                scene.initial.position, (speed, 0.0, 0.0), radians(yaw), radians(pitch)
            ),
        )
    if mode in ("temporal", "single", "torch-bev"):
        from bevflight.vision.runtime import setup, used_mib

        device = setup(device, memory_gib=budget, threads=1)
    policy = Policy(smooth_handoff=not raw, steady_speed=comfort in ("full", "speed")).for_limits(
        scene.limits
    )
    if comfort in ("off", "speed"):
        policy = replace(policy, weights=replace(policy.weights, comfort=0.0))
    run = simulate(scene, mode, model=model, policy=policy, keep_maps=False, device=device)
    row = {
        "start": preset,
        "comfort": comfort,
        "expected": "blocked" if name in BLOCKED else "reachable",
        "handoff": "raw" if raw else "C2",
        **run.metrics(),
        "detail": run.detail,
        "clearance_required_m": scene.limits.clearance,
        "below_required_ticks": sum(
            int(t.clearance + 1e-6 < scene.limits.clearance) for t in run.ticks
        ),
        "inspections": sum(r.reason == "inspect goal" for r in run.revisions),
        "facade_brakes": sum(r.reason == "facade brake" for r in run.revisions),
        "surveys_completed": sum(r.reason == "survey complete" for r in run.revisions),
        "device": device,
        "sampled_driver_mib": used_mib(device) if device in ("cuda", "mps") else 0,
    }
    return {k: round(v, 7) if isinstance(v, float) else v for k, v in row.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", nargs="+", default=names(), choices=names())
    parser.add_argument("--starts", nargs="+", default=list(STARTS), choices=STARTS)
    parser.add_argument("--mode", choices=MODES, default="visible")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", default="cpu", choices=("auto", "cpu", "mps", "cuda"))
    parser.add_argument("--memory-gib", type=float, default=3.0)
    parser.add_argument("--raw-handoff", action="store_true")
    parser.add_argument("--comfort", choices=("off", "route", "speed", "full"), default="full")
    parser.add_argument("--output", type=Path, default=Path("runs/flights.csv"))
    args = parser.parse_args()
    if args.device != "cpu" and (
        args.mode not in ("temporal", "single", "torch-bev") or args.workers != 1
    ):
        parser.error("GPU evaluation requires a torch mode and --workers 1")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    tasks = [
        (n, p, args.mode, args.raw_handoff, args.model, args.comfort, args.device, args.memory_gib)
        for p in args.starts
        for n in args.scenes
    ]
    counts = Counter()
    with (
        (
            ProcessPoolExecutor(max_workers=args.workers) if args.workers > 1 else nullcontext()
        ) as pool,
        args.output.open("w", newline="", encoding="utf8") as fh,
    ):
        for i, r in enumerate((pool.map if pool else map)(flight, tasks)):
            if i == 0:
                writer = csv.DictWriter(fh, fieldnames=list(r), lineterminator="\n")
                writer.writeheader()
            writer.writerow(r)
            fh.flush()
            counts[(r["expected"], r["status"])] += 1
            print(
                f"{i + 1}/{len(tasks)} {r['scene']} {r['start']}: {r['status']}  {r['detail']}",
                flush=True,
            )
    for (group, status), count in sorted(counts.items()):
        print(group, status, count)


if __name__ == "__main__":
    main()
