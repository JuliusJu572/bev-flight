"""Verify the published Zürich archive using the independently stored inventory."""

import argparse
import hashlib
import json
from pathlib import Path


def verify(root, manifest):
    expected = json.loads(manifest.read_text(encoding="utf8"))
    if json.loads((root / "manifest.json").read_text(encoding="utf8")) != expected:
        raise ValueError("archive and repository manifests disagree")
    tiles = [tile for names in expected["split"].values() for tile in names]
    keys = set(expected["split"])
    size = 8 if len(keys) == 1 and keys <= {"field", "outer", "valley"} else 42
    if len(tiles) != size or len(set(tiles)) != size:
        raise ValueError("unexpected or overlapping geographic partitions")
    for name, digest in expected["sha256"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            raise ValueError(f"missing or outside the data set {name}")
        h = hashlib.sha256()
        with path.open("rb") as f:
            while block := f.read(1024 * 1024):
                h.update(block)
        if h.hexdigest() != digest:
            raise ValueError(f"checksum mismatch for {name}")
    return len(expected["sha256"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("runs/urban"))
    cli.add_argument("--manifest", type=Path, default=Path("reports/urban-tiles.json"))
    args = cli.parse_args()
    print(verify(args.root, args.manifest), "verified files · ©swisstopo")
