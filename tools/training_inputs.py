"""Re-render a named training pass and compare it with the archived array digests.

Exact image hashes are renderer and driver dependent. Geometry and per-channel
digests are separate so that a different RGB render does not hide a pose error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from render_zurich import generate

from bevflight.zurich import MORE, TRAIN
from bevflight.zurich_splits import EXPANSION

REFERENCE = Path(__file__).resolve().parents[1] / "reports/training-inputs.json"


@dataclass(frozen=True)
class Stage:
    seed: int
    clips: int
    extra: tuple[str, ...] = ()
    surround: bool = False
    mesh: bool = False


STAGES = {
    "initial": Stage(173, 56),
    "range": Stage(18105, 55, MORE[:4]),
    "surround": Stage(2714, 54, MORE, True),
    "mesh": Stage(39208, 32, (*MORE, *EXPANSION), True, True),
}


def fingerprint(path, stage):
    index = json.loads((path / "train.json").read_text(encoding="utf8"))
    rows = index["frames"]
    cameras = 5 if stage.surround else 2
    tiles = [*TRAIN, *stage.extra]
    if (
        index["seed"] != stage.seed
        or index["clips_per_tile"] != stage.clips
        or index.get("mesh", False) != stage.mesh
        or index.get("surround", False) != stage.surround
        or index.get("targeted", False) != stage.surround
        or index.get("mixed", False) != stage.mesh
        or index.get("broad", False)
        or list(dict.fromkeys(r["tile"] for r in rows)) != tiles
    ):
        raise ValueError(f"unexpected training recipe at {path}")
    samples = Counter((r["tile"], r["clip"]) for r in rows)
    if list(samples) != [(tile, i) for tile in tiles for i in range(stage.clips)] or any(
        n < 3 or n > (7 if stage.mesh else 5) for n in samples.values()
    ):
        raise ValueError("unexpected clip order or length")
    digests = {}
    lengths = Counter()
    for i, row in enumerate(rows):
        tile, clip = row["tile"], row["clip"]
        if row["file"] != f"{i:05d}.npz" or row["frame"] != lengths[tile, clip]:
            raise ValueError(f"unexpected input index {i}")
        lengths[tile, clip] += 1
        count = row["returns"]
        size = (cameras, 64, 96)
        shapes = dict(
            pose=((6,), "<f8"),
            rgb=((*size, 3), "u1"),
            depth=(size, "<f4"),
            label=(size, "u1"),
            x=((count,), "<i2"),
            y=((count,), "<i2"),
            height=((count,), "<f4"),
        )
        if tile not in digests:
            digests[tile] = {k: hashlib.sha256() for k in (*shapes, "index")}
        group = digests[tile]
        group["index"].update(json.dumps(row, sort_keys=True, separators=(",", ":")).encode())
        with np.load(path / row["file"], allow_pickle=False) as f:
            if set(f.files) != set(shapes):
                raise ValueError(f"unexpected arrays at frame {i}")
            for key, (shape, dtype) in shapes.items():
                value = f[key]
                if value.shape != shape or value.dtype != np.dtype(dtype):
                    raise ValueError(f"unexpected {key} layout at frame {i}")
                group[key].update(value.tobytes(order="C"))
    return dict(
        seed=stage.seed,
        tiles=len(tiles),
        clips=len(lengths),
        frames=len(rows),
        views=cameras * len(rows),
        cameras=cameras,
        by_tile={t: {k: v.hexdigest() for k, v in g.items()} for t, g in digests.items()},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=tuple(STAGES))
    p.add_argument("--root", type=Path, default=Path("runs/training"))
    p.add_argument("--clips", type=Path, help="defaults to runs/clips/<stage>")
    p.add_argument("--render", action="store_true", help="generate first in an empty directory")
    p.add_argument("--out", type=Path, help="write the newly measured digests separately")
    a = p.parse_args()
    stage = STAGES[a.stage]
    folder = a.clips or Path("runs/clips") / a.stage
    if a.out and a.out.resolve() == REFERENCE.resolve():
        p.error("write local measurements to a different file")
    known = json.loads(REFERENCE.read_text(encoding="utf8"))[a.stage]
    if a.render:
        if folder.exists() and any(folder.iterdir()):
            p.error("render in a new directory, or omit --render to check existing clips")
        generate(
            a.root,
            folder,
            stage.clips,
            stage.seed,
            stage.extra,
            surround=stage.surround,
            targeted=stage.surround,
            mixed=stage.mesh,
            mesh=stage.mesh,
        )
    measured = fingerprint(folder, stage)
    if a.out:
        a.out.parent.mkdir(exist_ok=True, parents=True)
        a.out.write_text(json.dumps(measured, indent=2) + "\n", encoding="utf8")
    print(
        a.stage,
        measured["tiles"],
        "tiles,",
        measured["frames"],
        "timestamps,",
        measured["views"],
        "views",
    )
    if measured != known:
        for tile, data in measured["by_tile"].items():
            diff = [k for k in data if data[k] != known["by_tile"][tile][k]]
            if diff:
                print(tile, "differs in", *diff)
        raise SystemExit("input mismatch. Compare poses, rendering backend and library versions.")
    print("Every tile and channel matches the training records.")


if __name__ == "__main__":
    main()
