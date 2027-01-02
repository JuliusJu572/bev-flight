"""Distribute just the compact, attributed Zürich tiles required for reproduction."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from east_panel import area

from bevflight.zurich import BLIND, HELD, MORE, TARGET, TRAIN
from bevflight.zurich_splits import EXPANSION, EXTENT, RESERVE

NOTICE = """Zürich urban benchmark inputs · ©swisstopo
Federal Office of Topography swisstopo
https://www.swisstopo.admin.ch/en/terms-of-use-free-geodata-and-geoservices

Derived from SWISSIMAGE, swissSURFACE3D Raster, swissALTI3D, swissBUILDINGS3D
3.0 Beta and the vector base map. Processing includes resampling, 3D survey
face triangulation, estimated vegetation, projected material coordinates,
weak semantic labels and upper envelopes clipped to 5 m grid cells.
Keep the attribution with copies, visualizations and derived data.
For sources, exact transforms and limitations see sources-urban.json and
https://github.com/JuliusJu572/bev-flight/blob/v0.2.0/DATA.md

The archive is for simulated experiments. Heights are tile-relative.
Adjacent tiles can have different altitude offsets.
"""


def package(root: Path, dest: Path, *, field=False, outer=False, valley=False, east=False):
    items = {}
    roles = {"training": [*TRAIN, *MORE], "development": list(HELD), "blind": list(BLIND)}
    roles.update(
        expanded_training=list(EXPANSION), reserve=list(RESERVE), viewer_extension=list(EXTENT)
    )
    prefix = (
        "east/"
        if east
        else "valley/"
        if valley
        else "outer/"
        if outer
        else "field/"
        if field
        else "urban/"
    )
    panel = area(field, outer, valley, east)
    if field or outer or valley or east:
        if set(panel).intersection(sum(roles.values(), [])):
            raise ValueError("field overlaps another panel")
        roles = {prefix[:-1]: list(panel)}
    if len(set(sum(roles.values(), []))) != (8 if field or outer or valley or east else 42):
        raise ValueError("geographical split overlap")
    for tile in sum(roles.values(), []):
        location = root / tile
        source = root if tile == TARGET and (root / "ortho.jpg").is_file() else location
        for name in (
            "ortho.jpg",
            "surface.npz",
            "reference.npz",
            "tile.json",
            "sports.json",
            "geometry.json",
            "geometry.gz",
            "trees.bin",
            "collision.npz",
            "shadow.png",
        ):
            src = (source if name in ("ortho.jpg", "surface.npz") else location) / name
            # One common data layout even if the older pitch example is present.
            items[f"{tile}/{name}"] = src
    items["sources-urban.json"] = root / "sources-urban.json"
    items["sources-buildings.json"] = Path(__file__).parents[1] / (
        "reports/valley-buildings.json" if valley else "reports/zurich-buildings.json"
    )
    manifest = dict(
        credit="©swisstopo",
        split=roles,
        sha256={name: sha256(p.read_bytes()).hexdigest() for name, p in sorted(items.items())},
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(dest, "w") as z:

        def add(name, b):
            record = ZipInfo(prefix + name, (2027, 1, 1, 0, 0, 0))
            record.external_attr = 0o100644 << 16
            z.writestr(record, b, compress_type=ZIP_DEFLATED, compresslevel=4)

        add("CREDITS.txt", NOTICE)
        add("manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        for name, path in sorted(items.items()):
            add(name, path.read_bytes())
    with ZipFile(dest) as z:
        for name, digest in manifest["sha256"].items():
            if sha256(z.read(prefix + name)).hexdigest() != digest:
                raise ValueError(name)
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--field", action="store_true", help="separate eight-tile panel")
    p.add_argument("--outer", action="store_true", help="follow-up eight-tile transfer area")
    p.add_argument("--root", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--report", type=Path)
    p.add_argument("--east", action="store_true", help="Zürich east transfer panel")
    p.add_argument("--valley", action="store_true", help="Limmat valley transfer panel")
    args = p.parse_args()
    args.root = args.root or Path(
        "runs/east"
        if args.east
        else "runs/valley"
        if args.valley
        else "runs/outer"
        if args.outer
        else "runs/field"
        if args.field
        else "runs/urban"
    )
    args.out = args.out or Path(
        "runs/bev-flight-zurich-"
        + (
            "east"
            if args.east
            else "valley"
            if args.valley
            else "outer"
            if args.outer
            else "8"
            if args.field
            else "42"
        )
        + ".zip"
    )
    info = package(
        args.root, args.out, field=args.field, outer=args.outer, valley=args.valley, east=args.east
    )
    if args.report:
        args.report.parent.mkdir(exist_ok=True, parents=True)
        args.report.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")
    print(args.out, args.out.stat().st_size, "bytes")
