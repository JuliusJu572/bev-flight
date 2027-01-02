"""Rebuild a separate, training-only view of the original surface sampler."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from bevflight.collection import EXTRA, training_tiles


def prepare(root, patches, output):
    names = training_tiles(EXTRA)
    old = json.loads((patches / "manifest.json").read_text(encoding="utf8"))["tiles"]
    repo = Path(__file__).resolve().parents[1]
    expected = json.loads((repo / "reports/urban-tiles.json").read_text(encoding="utf8"))["sha256"]
    if set(old) != set(names):
        raise ValueError("expected exactly the 19 training tiles")
    if output.exists() and any(output.iterdir()):
        raise ValueError("use an empty output directory separate from evaluation")
    sources = []
    for tile in names:
        for key, digest in expected.items():
            if not key.startswith(tile + "/"):
                continue
            src = root / key
            if key == tile + "/collision.npz":
                src = patches / (tile + ".npz")
                digest = old[tile]["sha256"]
            if hashlib.sha256(src.read_bytes()).hexdigest() != digest:
                raise ValueError(f"unexpected training input {src.name} for {tile}")
            sources.append((src, output / key))
    if len(sources) != 10 * len(names):
        raise ValueError("incomplete training data")
    for src, path in sources:
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, path)
    print(f"{len(sources)} files · {len(names)} training tiles · ©swisstopo")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/urban"))
    p.add_argument("--out", type=Path, default=Path("runs/training"))
    p.add_argument("--patches", type=Path, default=Path("examples/training-upper"))
    a = p.parse_args()
    prepare(a.root, a.patches, a.out)


if __name__ == "__main__":
    main()
