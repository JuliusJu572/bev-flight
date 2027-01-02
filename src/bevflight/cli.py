"""Run the examples, compare one change, and save a self-contained replay."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from .mission import Mission
from .navigation import Policy
from .report import write_replay, write_tables
from .simulation import MODES, TORCH_MODES, simulate
from .world import load_scene, names


def parser():
    root = argparse.ArgumentParser(prog="bevflight", description=__doc__)
    sub = root.add_subparsers(dest="action", required=True)
    sub.add_parser(
        "zurich", help="fly on Zürich geodata. Run bevflight zurich --help for profiles"
    )
    sub.add_parser("course", help="fly a Zürich course with a rolling stop check and 3D replay")
    sub.add_parser("water-pair", help="compare two water nouns at the same pose in 3-D")
    sub.add_parser("water", help="test river, lake and pool cues with paired counterexamples")
    sub.add_parser("survey", help="search for a landmark with three-view corroboration, then turn")
    sub.add_parser("locate", help="compare live camera grounding and optional survey support")
    sub.add_parser("rig-water", help="identify river, lake and pool pixels from both cameras")
    sub.add_parser("rig", help="synchronous front and down cameras with optional live YOLO boxes")
    sub.add_parser("command", help="Zürich cue and relative turns. Run bevflight command --help")
    sub.add_parser("list", help="list built-in synthetic maps")
    run = sub.add_parser("run", help="simulate a single mission, optionally with a control")
    run.add_argument("--scene", default="river", help="built-in name or path to a scene JSON")
    run.add_argument("--mode", choices=MODES, default="visible")
    run.add_argument("--model", type=Path, help="local .onnx or .safetensors checkpoint")
    run.add_argument(
        "--device",
        choices=("auto", "mps", "cuda", "cpu"),
        default="auto",
        help="PyTorch inference device for single, temporal and torch-bev",
    )
    run.add_argument(
        "--memory-gib",
        type=float,
        default=3.0,
        help="Apple MPS per-process allocator budget, in GiB",
    )
    run.add_argument("--seed", type=int, default=7, help="noise generator seed")
    run.add_argument(
        "--sensor-period", type=float, default=1.0, help="seconds between observations"
    )
    run.add_argument(
        "--cruise",
        type=float,
        help="target horizontal cruise speed in m/s, at or below scene limit",
    )
    run.add_argument("--dt", type=float, default=0.1, help="control tick in seconds")
    run.add_argument(
        "--block-factor", type=int, default=4, choices=(4, 6), help="distant map compression"
    )
    run.add_argument("--detail-radius", type=float, default=80.0, help="fine-map radius in metres")
    run.add_argument("--mission", type=Path, help="replace the scenario's mission rules with JSON")
    run.add_argument("--raw-handoff", action="store_true", help="ablation without C2 stitching")
    run.add_argument(
        "--compare",
        choices=("handoff", "mission", "sensor", "comfort"),
        help="also run a comparison in the same player",
    )
    run.add_argument("--out", type=Path, help="output directory, defaults to runs/<scene>-<mode>")
    run.add_argument("--lang", choices=("zh", "en"), default="en", help="initial replay language")
    run.add_argument(
        "--allow-incomplete", action="store_true", help="keep exit code zero for a blocked flight"
    )
    return root


def run_examples(args):
    scene = load_scene(args.scene)
    if args.cruise is not None:
        if args.cruise <= 0:
            raise ValueError("cruise speed must be positive")
        scene = replace(scene, limits=replace(scene.limits, nominal=args.cruise))
    if args.mission:
        scene = replace(scene, mission=Mission.read(args.mission))
    if args.model is not None and args.mode not in {"onnx", "two-stage", *TORCH_MODES}:
        raise ValueError("--model needs a neural sensor mode")
    device = "cpu"
    if args.mode in TORCH_MODES:
        from .vision.runtime import setup

        device = setup(args.device, memory_gib=args.memory_gib)
        print(f"PyTorch perception device={device}", flush=True)
    elif args.device not in ("auto", "cpu"):
        raise ValueError("for GPU perception select --mode torch-bev, temporal or single")
    policy = Policy(
        smooth_handoff=not args.raw_handoff,
        block_factor=args.block_factor,
        detail_radius=args.detail_radius,
    ).for_limits(scene.limits)
    if args.compare == "sensor" and args.mode == "visible":
        raise ValueError("select a sensor such as --mode onnx to compare with visible")
    options = dict(
        seed=args.seed,
        dt=args.dt,
        sensor_period=args.sensor_period,
        model=args.model,
        device=device,
    )
    first = simulate(scene, args.mode, policy=policy, **options)
    key = "raw" if args.raw_handoff else "smooth"
    title = {"handoff": key, "mission": "rules", "sensor": args.mode, "comfort": "steady"}.get(
        args.compare, "main"
    )
    results = {title: first}
    if args.compare == "handoff":
        results["smooth" if args.raw_handoff else "raw"] = simulate(
            scene, args.mode, policy=replace(policy, smooth_handoff=args.raw_handoff), **options
        )
    elif args.compare == "mission":
        results["plain"] = simulate(
            replace(scene, mission=Mission()), args.mode, policy=policy, **options
        )
    elif args.compare == "comfort":
        results["fast"] = simulate(
            scene,
            args.mode,
            policy=replace(policy, steady_speed=False, weights=replace(policy.weights, comfort=0)),
            **options,
        )
    elif args.compare == "sensor":
        results["visible"] = simulate(scene, "visible", policy=policy, **options)
    folder = args.out or Path("runs") / (Path(args.scene).stem + "-" + args.mode)
    for idx, (name, run) in enumerate(results.items()):
        write_tables(folder if not idx else folder / name, run)
        m = run.metrics()
        print(
            f"{run.scene.name} / {run.mode} / {name}  {run.status}  "
            f"{m['time_s']:.1f} s  {m['distance_m']:.1f} m  "
            f"{m['replans']} replans  RMSE {m['tracking_rmse_m']:.3f} m"
        )
        if run.detail:
            print(run.detail)
    write_replay(folder / "replay.html", results, args.lang)
    print((folder / "replay.html").resolve().as_uri())
    if device != "cpu":
        from .vision.runtime import used_mib

        print(f"{device} memory sample after flight {used_mib(device)} MiB")
    return 0 if args.allow_incomplete or first.status == "arrived" else 2


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    try:
        if argv[:1] == ["course"]:
            from .course_cli import main as course_main

            return course_main(argv[1:])
        if argv[:1] == ["locate"]:
            from .locate_cli import main as locate_main

            return locate_main(argv[1:])
        if argv[:1] == ["rig-water"]:
            from .surface_cli import main as surface_main

            return surface_main(argv[1:])
        if argv[:1] == ["water-pair"]:
            from .water_pair import main as pair_main

            return pair_main(argv[1:])
        if argv[:1] == ["water"]:
            from .water_cli import main as water_main

            return water_main(argv[1:])
        if argv[:1] == ["survey"]:
            from .survey_cli import main as survey_main

            return survey_main(argv[1:])
        if argv[:1] == ["rig"]:
            from .rig_cli import main as rig_main

            return rig_main(argv[1:])
        if argv[:1] == ["command"]:
            from .command import main as command_main

            return command_main(argv[1:])
        if argv[:1] == ["zurich"]:
            from .zurich_cli import main as zurich_main

            return zurich_main(argv[1:])
        args = parser().parse_args(argv)
        if args.action == "list":
            print("\n".join(names()))
            return 0
        return run_examples(args)
    except (ValueError, FileNotFoundError, TypeError, KeyError, ModuleNotFoundError) as exc:
        print(f"bevflight: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
