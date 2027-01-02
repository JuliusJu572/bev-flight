"""Optional text-ranked search on the same 3D meshes as the Zürich gallery.

Run with a local CLIP ViT-B/32 checkpoint or a separate optional box backend.
Requests choose what to find. Survey endpoints specify where to look.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from bevflight.city import prompt_words
from bevflight.gallery import GALLERY
from bevflight.report import payload, write_player, write_tables
from bevflight.route_io import encode_route, read_route
from bevflight.vision.grounding import BoxGate, ClipRanker, TextGate, target
from bevflight.zurich_cli import load_profile, options, panorama
from bevflight.zurich_flights import fly

TASKS = tuple(k for k, r in GALLERY.items() if r.search)


def make_detector(args, request):
    from bevflight.vision.runtime import setup

    device = setup(args.detector_device, memory_gib=args.memory_gib, threads=1)
    if args.method == "world":
        from world_boxes import world_boxes

        if not request.strip():
            raise ValueError("provide one visual concept")
        threshold = args.threshold if args.threshold is not None else 0.12
        boxes = world_boxes(
            prompt_words(request), args.checkpoint, device, threshold, memory_gib=args.memory_gib
        )
        return request, BoxGate(boxes, threshold)
    key = target(request)
    rank = ClipRanker(args.checkpoint, device=device)
    return key, TextGate(key, rank, args.threshold if args.threshold is not None else 0.35)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    selection = p.add_mutually_exclusive_group()
    selection.add_argument("--scene", choices=TASKS, default="zurich")
    selection.add_argument(
        "--mission", type=Path, help="structured search mission supplying the survey legs"
    )
    p.add_argument("--query", help="override the target while keeping the same survey legs")
    p.add_argument("--method", default="clip", choices=("clip", "world"))
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--detector-device", default="cpu", choices=("auto", "cpu", "mps", "cuda"))
    p.add_argument("--threshold", type=float)
    p.add_argument("--lang", default="en", choices=("en", "zh"))
    p.add_argument("--out", type=Path, default=Path("runs/grounding"))
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--perturb", action="store_true")
    p.add_argument("--tables-only", action="store_true")
    args = p.parse_args()
    route, launch = (
        read_route(args.mission) if args.mission else (GALLERY[args.scene], (0.0, 2.0, 0.0))
    )
    if not route.search:
        p.error("select a visual search with survey legs")
    if args.threshold is not None and not 0 < args.threshold < 1:
        p.error("threshold must be between 0 and 1")
    request = args.query if args.query is not None else route.query
    if not request.strip():
        p.error("supply one visual concept")
    key, gate = make_detector(args, request)
    net = load_profile(args)
    name = "custom" if args.mission else args.scene
    flown = replace(route, query=key)
    result = fly(
        args.root,
        net,
        name,
        route=flown,
        launch=launch,
        grounder=gate,
        seed=args.seed,
        perturb=args.perturb,
        viewer=not args.tables_only,
    )
    write_tables(args.out, result)
    log = dict(
        request=request,
        method=args.method,
        threshold=gate.threshold,
        survey=encode_route(route, launch),
        resolved_target=key,
        status=result.status,
        locked=result.search.locked,
        records=gate.records,
    )
    (args.out / "grounding.json").write_text(
        json.dumps(log, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    if not args.tables_only:
        write_player(
            args.out / "replay.html", panorama(args.root, route.tile, [payload(result)]), args.lang
        )
    print(name, request, result.status, len(gate.records), "frames", result.search.locked)
    if result.status not in ("arrived", "search_exhausted"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
