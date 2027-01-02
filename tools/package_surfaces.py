"""Export only the separate survey's top returns and return counts for the CLI.

Targets, exclusion labels, hidden elevations and the scoring reference
never enter these archives. Keep the original float captures on disk so
cross-tile routes subtract the chosen local datum before rounding to dm.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from bevflight.report import dumps
from bevflight.vision.terrain_route import quantize

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples/zurich"
REPORTS = ROOT / "reports"
OUT = DATA / "returns"


def read(path):
    return json.loads(path.read_bytes())


def inventory():
    old = read(REPORTS / "coverage/evaluation-features.json")["inputs"]
    new = read(REPORTS / "transfer24/surveys.json")
    a = read(DATA / "alignment/context/maps/tiles.json")["tiles"]
    b = read(DATA / "transfer24/context/tiles.json")["tiles"]
    if set(old) != set(a) or set(new) != set(b) or set(old) & set(new):
        raise ValueError("unaligned survey and semantic catalogs")
    for key, q in sorted(old.items()):
        yield key, "review", q["source"], q["returns"], q["observed"]
    for key, q in sorted(new.items()):
        yield key, "transfer", "transfer/survey", q["range_sha256"], None


def pack(work, check):
    table = {}
    for key, split, source, sha, n in inventory():
        path = OUT / key / "returns.npz"
        if not check:
            raw = (work / source / key / path.name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != sha:
                raise ValueError("mismatched capture " + key)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError("changed archive " + key)
        with np.load(path, allow_pickle=False) as obj:
            if set(obj.files) != {"top", "hits"}:
                raise ValueError("nonmeasurement fields")
            readings = quantize(obj["top"], obj["hits"])
            count = int((readings.count > 0).sum())
            if readings.count.shape != (200, 200) or (n is not None and n != count):
                raise ValueError("unexpected coverage " + key)
        table[key] = dict(range_sha256=sha, split=split, cells=count, bytes=path.stat().st_size)
    index = OUT / "tiles.json"
    doc = dumps(table) + "\n"
    if not check:
        index.write_text(doc)
    if index.read_text() != doc or {p.parent.name for p in OUT.glob("*/returns.npz")} != set(
        table
    ):
        raise ValueError("inconsistent return catalog")
    print(
        Counter(q["split"] for q in table.values()),
        sum(v["cells"] for v in table.values()),
        "observed cells,",
        sum(v["bytes"] for v in table.values()),
        "bytes",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.storage is None and not args.check:
        parser.error("--storage is needed to export live captures")
    pack(args.storage, args.check)
