"""Standalone speed comparisons. Geometry enters only after inference.

The default web study uses a single shared atlas. These optional copies
instead carry their own city, maps and observations, including on file://.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from build_gallery import LABELS, web_previews
from speed_study import GROUPS, SPEEDS, manifest

from bevflight.gallery import GALLERY
from bevflight.report import write_player
from bevflight.zurich_cli import panorama


def compose(cache, root, profile, key):
    variants = []
    tasks = manifest()
    for speed in SPEEDS:
        trial = f"{key}-{speed:g}-main"
        row = json.loads((cache / f"{trial}.json").read_text())
        if (
            row["task"] != tasks[trial]
            or row["row"]["profile"] != profile
            or row["timing"] != "approach"
        ):
            raise ValueError(f"wrong settings for {trial}")
        with gzip.open(cache / f"{trial}.json.gz", "rt") as f:
            item = json.load(f)
        metrics = item["metrics"]
        if (
            item["scene"] != key
            or item["id"] != f"v{speed:g}"
            or metrics["cruise_target_mps"] != speed
            or abs(metrics["time_s"] - row["row"]["time_s"]) > 1e-4
        ):
            raise ValueError(f"wrong replay for {trial}")
        item["display_title"] = [f"{profile.title()} · {t}" for t in LABELS[key]["title"][::-1]]
        variants.append(web_previews(item))
    return panorama(root, GALLERY[key].tile, variants)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--root", type=Path, default=Path("examples/zurich"))
    p.add_argument("--profile", choices=("large", "lite", "portable"), required=True)
    p.add_argument("--lang", choices=("zh", "en"), default="zh")
    p.add_argument("--routes", choices=tuple(GROUPS), nargs="+", default=["bend", "arc", "spine"])
    p.add_argument(
        "--split", action="store_true", help="additional individual views of the river approach"
    )
    a = p.parse_args()
    names = dict(arc="Road", spine="Low", bend="River")
    for key in a.routes:
        data = compose(a.cache, a.root, a.profile, key)
        stem = names.get(key, key.title())
        name = a.out / f"Zurich-{a.profile.title()}-{stem}.html"
        write_player(name, data, a.lang)
        if key == "bend" and a.split:
            for item, label in zip(data, ("Cruise", "Rapid", "Fast"), strict=True):
                write_player(a.out / f"Zurich-Airframe-{label}.html", [item], a.lang)
        print(key, [item["metrics"]["time_s"] for item in data], name.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
