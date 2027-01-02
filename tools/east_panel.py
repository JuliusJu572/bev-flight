"""The last transfer panel. No new policy fit, chart or speed tuning on it.

Two contiguous east columns, four rows. All eight tiles are included.
Inventory checks do not alter any of the earlier protocols or readers.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from geography import VALLEY
from geography import area as previous

from bevflight.zurich import BLIND, HELD, MORE, TRAIN
from bevflight.zurich_splits import EXPANSION, EXTENT, RESERVE

EAST = tuple(f"{x}-{y}" for x in (2687, 2688) for y in range(1249, 1253))
SHEETS = ("1091-22", "1091-24")


def area(field=False, outer=False, valley=False, east=False):
    if not east:
        return previous(field, outer, valley)
    if field or outer or valley:
        raise ValueError("select exactly one panel")
    existing = (
        *TRAIN,
        *HELD,
        *MORE,
        *BLIND,
        *EXPANSION,
        *EXTENT,
        *RESERVE,
        *previous(field=True, outer=False),
        *previous(False, True),
        *VALLEY,
    )
    if len(set(existing + EAST)) != 74:
        raise ValueError("geographic overlap")
    return EAST


def verify(root: Path, manifest: Path):
    expected = json.loads(manifest.read_text(encoding="utf8"))
    if expected.get("split") != {"east": list(area(east=True))}:
        raise ValueError("wrong panel")
    if json.loads((root / "manifest.json").read_text(encoding="utf8")) != expected:
        raise ValueError("different inventory")
    for name, digest in expected["sha256"].items():
        f = (root / name).resolve()
        if not f.is_relative_to(root.resolve()) or not f.is_file():
            raise ValueError("missing data file")
        if hashlib.sha256(f.read_bytes()).hexdigest() != digest:
            raise ValueError("different content")
    return len(expected["sha256"])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/east"))
    parser.add_argument("--inventory", type=Path, default=Path("reports/east-tiles.json"))
    args = parser.parse_args()
    print(verify(args.root, args.inventory), "east files · ©swisstopo")
