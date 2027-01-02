"""Automatically fly training tiles and capture causal, five-camera clips."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bevflight.collection import EXTRA, collect
from bevflight.zurich_cli import load_profile, options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options(parser)
    parser.add_argument("--map-root", type=Path, default=Path("runs/urban"))
    parser.add_argument("--out", type=Path, default=Path("runs/auto-clips"))
    parser.add_argument("--report", type=Path)
    parser.add_argument("--seed", type=int, default=1971)
    parser.add_argument("--passes", type=int, default=1)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--extra", nargs="+", choices=EXTRA, default=())
    group.add_argument("--all-train", action="store_true", help="all 19 training tiles")
    args = parser.parse_args()
    models = load_profile(args)
    index, report = collect(
        args.map_root,
        models,
        args.out,
        seed=args.seed,
        passes=args.passes,
        extra=EXTRA if args.all_train else args.extra,
    )
    report.update(
        profile=args.profile, device=models.device, input_cameras=5 if models.surround else 2
    )
    summary = args.report or args.out / "collection.json"
    summary.parent.mkdir(exist_ok=True, parents=True)
    for path, data in [(args.out / "train.json", index), (summary, report)]:
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(report["outcomes"], summary)


if __name__ == "__main__":
    main()
