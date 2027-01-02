"""Secondary LoD of the measured roof and wall geometry for the far field.

Each visible triangle is reduced to a 50 cm position grid and a material code.
A decimated distant mesh is used for visualization only. The authoritative
flight envelope and sensor keep their own full-resolution tiles.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from build_atlas import CROSS, SURROUND
from prepare_buildings import RECORD, get, split

from bevflight.zurich import HELD


def neighbors(tiles):
    result = set()
    for tile in tiles:
        a, b = map(int, tile.split("-"))
        result.update(f"{x}-{y}" for x in range(a - 1, a + 2) for y in range(b - 1, b + 2))
    return sorted(result)


def compact(sources, tile, dest):
    members = [
        np.fromfile(p, RECORD) for folder in sources if (p := folder / (tile + ".dat")).exists()
    ]
    if not members:
        return 0
    data = np.concatenate(members)
    # The original projected locations remain fixed in the national grid.
    v = np.rint(data["vertices"].astype(np.float32) / 16).astype(np.int32)
    v[:, :, :2] -= 1024
    centre = v[:, :, :2].mean(axis=1)
    visible = ((centre >= 0) & (centre < 2000)).all(1)
    cross = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    area = np.linalg.norm(cross, axis=1)
    ok = visible & (area >= 4)
    if not ok.any():
        return 0
    triangles = v[ok]
    n = cross[ok] / area[ok, None]
    n[n[:, 2] < -0.02] *= -1
    tone = np.clip(0.72 + 0.29 * (n @ np.array([-0.49, -0.53, 0.69])), 0.47, 1.0)
    kind = np.where(data["style"][ok] == 0, 0, 1 + data["style"][ok] % 11)
    codes = (np.rint(tone * 15).astype(int) << 12) | (kind.astype(int) << 8)
    # XYZ, quarter-tone and shelter class. Three vertices per triangle.
    packed = np.empty((len(triangles), 3, 4), "<i2")
    packed[:, :, :3] = triangles
    packed[:, :, 3] = codes.astype(np.uint16).view(np.int16)[:, None]
    # Store attributes in planes for better compression, undo on read.
    raw = packed.reshape(-1, 4).T.copy().tobytes()
    path = dest / (tile + ".gz")
    path.write_bytes(gzip.compress(raw, compresslevel=6, mtime=0))
    return path.stat().st_size


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("runs/lod2"))
    p.add_argument("--cache", type=Path, default=Path("runs/regional"))
    p.add_argument("--inventory", type=Path, default=Path("reports/zurich-buildings.json"))
    p.add_argument("--out", type=Path, default=Path("docs/atlas/far"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    targets = neighbors((*HELD, *SURROUND, *CROSS))
    folders = []
    for key, record in json.loads(a.inventory.read_text())["assets"].items():
        folder = a.cache / key
        done = folder / "done.json"
        if not done.exists() or sorted(json.loads(done.read_text())) != targets:
            split(get(a.raw, key, record), folder, targets)
        folders.append(folder)
    info = {k: compact(folders, k, a.out) for k in targets}
    (a.out / "index.json").write_text(
        json.dumps(dict(credit="©swisstopo", files=info), ensure_ascii=False, indent=2) + "\n"
    )
    print(
        "Background coverage",
        sum(n > 0 for n in info.values()),
        "tiles,",
        sum(info.values()),
        "bytes",
    )


if __name__ == "__main__":
    main()
