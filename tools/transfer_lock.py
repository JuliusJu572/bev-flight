"""Register the new geographic panel before acquiring images or launching trials.

This is an independent local protocol, not a third-party registration service.
It commits to the complete denominators, code, weights and comparison arms.
The checkout can verify the manifest without the training or sensor caches.
Use transfer_area.py to verify the raw tile archive separately.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from air_pairs import KIT, ROOT, digest, read
from pair_boxes import SIZE, THRESHOLD, WEIGHTS, WORDS
from transfer_area import KEYS, MANIFEST, MAPS, REGIONS, REPORT, SHEETS, verify
from transfer_prompts import COMMANDS, PAIRS, SUMMARY
from transfer_reference import DATA, HEIGHT, RECORD
from transfer_routes import ALL, TASKS

from bevflight.report import dumps

LOCK = REPORT / "protocol.json"

# Pin inference, synthesis and evaluation. Presentation tools may continue to evolve.
TOOLS = [
    "active_study",
    "admit_routes",
    "air_io",
    "air_pairs",
    "bake_city",
    "chart_features",
    "chart_texture",
    "city_survey",
    "column_dataset",
    "command_study",
    "course_compare",
    "course_scores",
    "cue_outcomes",
    "cue_statistics",
    "district_study",
    "district_tasks",
    "east_panel",
    "expansion_study",
    "extended_audit",
    "extended_tasks",
    "extended_trial",
    "field_trial",
    "focus_shards",
    "forecast_alignment",
    "fused_maps",
    "fusion_data",
    "geography",
    "guard_study",
    "hydrography",
    "inspection_data",
    "lookahead_study",
    "name_model",
    "optical_audit",
    "outer_panel",
    "package_zurich",
    "pair_boxes",
    "pair_dataset",
    "pair_features",
    "pair_flights",
    "pair_model",
    "pair_protocol",
    "pair_scores",
    "paired_columns",
    "paired_extension",
    "patrol_branch",
    "patrol_tokens",
    "prepare_buildings",
    "prepare_city",
    "prepare_zurich",
    "rare_names",
    "ray_benchmark",
    "reflight_cache",
    "registered_study",
    "rig_depth_study",
    "route_survey",
    "score_alignment",
    "score_zurich",
    "servo_audit",
    "servo_trial",
    "shore_maps",
    "shore_pairs",
    "shore_quality",
    "square_model",
    "square_teacher",
    "surface_targets",
    "survey_commands",
    "survey_study",
    "sweep_flights",
    "sweep_forecast",
    "sweep_inputs",
    "teacher_survey",
    "terrain_trial",
    "topology_study",
    "train_alignment",
    "train_chart",
    "train_distil",
    "train_pair",
    "train_shore",
    "train_surface_names",
    "train_sweep",
    "transfer_alignment",
    "transfer_area",
    "transfer_commands",
    "transfer_flights",
    "transfer_lock",
    "transfer_paired",
    "transfer_prompts",
    "transfer_reference",
    "transfer_routes",
    "transfer_survey",
    "transfer_water",
    "valley_study",
    "verify_tiles",
    "water_audit",
    "water_pairs",
    "water_shutters",
    "water_study",
    "water_transfer",
    "zurich_cases",
]
ENGINE = [
    "active_survey",
    "airframe",
    "basin",
    "bezier",
    "comfort",
    "command",
    "continuity",
    "costs",
    "cruise",
    "departure",
    "exploration",
    "gallery",
    "geometry",
    "glide",
    "governor",
    "heading",
    "instructions",
    "intent",
    "interval",
    "mapping",
    "memory",
    "mission",
    "model",
    "navigation",
    "paired",
    "planner",
    "rays",
    "replay_codec",
    "report",
    "rig_cli",
    "route_io",
    "route_loop",
    "sightline",
    "simulation",
    "stitch",
    "surface_cli",
    "surface_flight",
    "survey_cli",
    "tracking",
    "trajectory",
    "water",
    "water_cli",
    "water_pair",
    "waterways",
    "world",
    "zurich",
    "zurich_cli",
    "zurich_flights",
    "zurich_splits",
]
VISION = [
    "advanced",
    "alignment",
    "bev",
    "bev_model",
    "box_client",
    "camera",
    "chart",
    "city_renderer",
    "compact_scan",
    "consensus",
    "consensus3d",
    "context",
    "continuation",
    "corpus",
    "course",
    "courts",
    "cover",
    "coverage",
    "cue_geometry",
    "deployment",
    "experiment",
    "feeds",
    "fusion",
    "fusion_model",
    "ground_pair",
    "grounding",
    "guarded_sweep",
    "inspection",
    "line_guard",
    "lookahead",
    "model",
    "mosaic",
    "named_water",
    "pair_provider",
    "paired_cues",
    "passages",
    "pixel_head",
    "portable",
    "precision",
    "projection",
    "range_model",
    "registration",
    "restoration",
    "revisit",
    "rig_columns",
    "rig_fusion",
    "rig_pair",
    "routes",
    "runtime",
    "scan",
    "shore",
    "square_head",
    "surface_fusion",
    "survey_student",
    "swath",
    "swath_map",
    "sweep",
    "temporal",
    "temporal_columns",
    "terrain_route",
    "topology",
    "train",
    "transfer",
    "typed_cues",
    "urban",
    "urban_features",
    "urban_model",
    "wide",
]


def material():
    files = {COMMANDS, PAIRS, SUMMARY, DATA, RECORD, HEIGHT, TASKS, MANIFEST, SHEETS}
    for directory, names in (
        ("tools", TOOLS),
        ("src/bevflight", ENGINE),
        ("src/bevflight/vision", VISION),
    ):
        files.update(ROOT / directory / (k + ".py") for k in names)
    files.update(
        ROOT / "accelerators/rays" / s
        for s in ("rays.c", "texture.c", "search.cpp", "course.cpp", "bounds.h")
    )
    files.update(
        ROOT / "reports" / path
        for path in (
            "extended/protocol.json",
            "extended/control/lookahead-protocol.json",
            "extended/control/passage-protocol.json",
            "extended/control/terrain-relief-protocol.json",
            "extended/control/glide-protocol.json",
            "extended/control/interval-protocol.json",
            "paired/protocol.json",
            "paired/square-protocol.json",
            "paired/columns/protocol.json",
            "paired/water/protocol.json",
        )
    )
    files.update(MAPS / (k + ".npz") for k in KEYS)
    files.add(KIT / "fusion/fp8fit.onnx")
    files.add(KIT / "paired/surface.json")
    # Commit to learned parameters. Never include *outputs* from the new areas.
    for name in (
        "alignment",
        "distil",
        "paired",
        "inspection",
        "inspection-focus",
        "inspection-wide",
        "inspection-context",
        "compact",
        "deploy/portable-fp8fit-r1",
    ):
        for p in (KIT / name).rglob("*"):
            if (
                p.is_file()
                and "maps" not in p.parts
                and p.suffix in (".json", ".onnx", ".safetensors")
            ):
                files.add(p)
    return sorted(files)


def rules():
    from paired_columns import ARMS as column_arms
    from paired_columns import frozen as columns
    from paired_extension import locked
    from transfer_alignment import NETS
    from transfer_commands import METHODS
    from transfer_flights import ARMS, COMPLETE, FOLLOW
    from transfer_paired import arms, draw
    from transfer_prompts import GROUPS
    from transfer_water import ARMS as water
    from transfer_water import GIMBAL, sealed

    counts = Counter(k["group"] for k in read(TASKS)["tasks"].values())
    prompts = read(SUMMARY)
    if (
        counts != {k: 24 for k in ALL}
        or len(ALL) != 15
        or len(draw()) != 168
        or len(read(PAIRS)) != 72
        or prompts["unique_positions"] != 240
    ):
        raise ValueError("incorrect denominators")
    return json.loads(
        dumps(
            dict(
                split="24 additional square kilometres in three new geographic blocks. Training and selection areas excluded. Ground-truth geometry and weak labels used for task design and later evaluation only.",
                geography=REGIONS,
                source="Real Swiss terrain, orthoimagery, building geometry and derived surfaces. Rendered images and simulated motion. No real aircraft flight.",
                publication="Self-recorded before acquisition. No external timestamp service.",
                denominators=dict(routes=360, search=168, noun_pairs=72, noun_flights=144),
                metrics="Strictly over 90 percent within each group (at least 22 of 24), report all requests including refusals, zero contacts or fence violations. Do not merge the panels or multiply denominators by comparison runs.",
                survey=dict(
                    speed_mps=20,
                    observations="Guarded six-strip patrol. Nadir RGB acquisition at fixed DTM-informed altitude, no task feedback.",
                    maps=NETS,
                ),
                routes=dict(
                    primary="survey",
                    alternative="passage tests a long continuous course with a separately verified short brake. Survey stays primary for mission completion. Report all arms.",
                    full=COMPLETE,
                    arms=ARMS,
                    subset=sorted(FOLLOW),
                    groups=ALL,
                    check="Ordered via points, goal and stop, speed and envelope constraints, no fence breach or collision. Report grid score and continuous path audit separately.",
                ),
                detector=dict(
                    external_sha256=WEIGHTS,
                    words=WORDS,
                    cutoff=THRESHOLD,
                    resolution=SIZE,
                    use="Only front and nadir RGB. No prior in rigid search. Pose, depth, sparse range anchors and live local columns for lifting and association.",
                ),
                search=dict(
                    primary="adaptive-hybrid",
                    groups=GROUPS,
                    controls=arms(),
                    temporal=column_arms,
                    assisted_gimbal=METHODS,
                    measure="Correct cue within 10 m, turn direction, displacement, alignment and stop. Separate strict XYZ audit with first-hit class within 5 m for at least 3 and at least two thirds of supporting poses. Report prompt-free stops and YOLO contribution separately.",
                ),
                typed=dict(
                    primary="temporal",
                    rationale="A five-exposure local type posterior matches the requested design. The decision follows exploratory replays of three old pairs. All other rigid and gimbal arms remain visible.",
                    modes=(*water, GIMBAL),
                    models=sealed(),
                    test="Both members must pass. Change only the requested water noun. Separate aided, unaided and steerable camera conditions.",
                ),
                recipe_chain=dict(square=locked("square"), columns=columns()),
                files={str(p.relative_to(ROOT)): digest(p) for p in material()},
            )
        )
    )


def frozen():
    stored = read(LOCK)["rules"]
    current = rules()
    if stored != current:
        delta = [k for k in sorted(set(stored) | set(current)) if current.get(k) != stored.get(k)]
        changed = [k for k, v in stored["files"].items() if current["files"].get(k) != v]
        raise ValueError(f"modified transfer recipe {delta}, changed inputs {changed}")
    return digest(LOCK)


def seal(root):
    if LOCK.exists():
        raise FileExistsError("geographic protocol already registered")
    if any(
        (REPORT / f).exists()
        for f in (
            "surveys.json",
            "routes",
            "onboard",
            "forecasts",
            "inspection",
            "inputs.json",
            "water",
        )
    ):
        raise ValueError("results already present")
    verify(root)
    recipe = rules()
    with LOCK.open("x") as f:
        f.write(dumps(dict(utc=datetime.now(timezone.utc).isoformat(), rules=recipe)) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seal", action="store_true")
    p.add_argument("--maps", type=Path)
    a = p.parse_args()
    if a.seal:
        if not a.maps:
            p.error("provide verified transfer tiles")
        seal(a.maps)
    elif a.maps:
        verify(a.maps)
    print(frozen(), len(material()), "sealed inputs")
