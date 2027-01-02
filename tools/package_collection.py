"""Audit the 19 closed-loop training sorties and pack their camera targets.

The public zip contains original training records. The interactive inspector
gets a smaller, lossless RGB sheet with optical depth quantised to centimetres.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
from PIL import Image

from bevflight.collection import EXTRA, LENGTHS, fingerprint, training_tiles
from bevflight.model import FlightState
from bevflight.zurich import cameras

CREDIT = """BEV Flight · 19 training tiles in Zürich · ©swisstopo
Survey and imagery by the Swiss Federal Office of Topography.
Keep the source credit when sharing or displaying these data.
https://www.swisstopo.admin.ch/en/terms-of-use-free-geodata-and-geoservices
https://github.com/JuliusJu572/bev-flight/blob/v0.2.0/DATA.md

These are additional automatically collected examples for training.
They were generated after model selection. No pilot commands are present.
The included collection.json describes the controller and the flights.
train.json indexes the five-camera frames, grouped by tile and clip.
The range returns are noisy, while pixel depth and weak classes are labels.

RGB is uint8 [view, row, column, channel]. View order is forward, down,
left, rear and right. Depth is optical z (m), zero for a miss. Label IDs are
0 other, 1 building, 2 tree, 3 water, 4 road, 5 field and 6 sky/no hit.
The x/y arrays index observed 5 m columns. Height stores simulated returns
in local metres. Pose is x, y, z (m), yaw, pitch, roll (rad), with east and
north positive. Velocity uses metres per second. Never use the labels or
surveyed surfaces as observations. This is an offline simulation data set.
"""


def data_uri(image, fmt, **kw):
    buf = io.BytesIO()
    image.save(buf, format=fmt, **kw)
    return (
        "data:image/" + fmt.lower() + ";base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    )


def sheet_data(image):
    """Check colour, optical depth and semantic IDs before publishing the sheet."""
    value = data_uri(image, "WEBP", lossless=True, method=4)
    packed = base64.b64decode(value.split(",", 1)[1], validate=True)
    with Image.open(io.BytesIO(packed)) as check:
        if not np.array_equal(np.array(image), np.asarray(check)):
            raise ValueError("lossless display encoding changed a colour or a label")
    return value


def write(archive, filename, body):
    info = ZipInfo("auto-clips/" + filename, (2027, 1, 1, 0, 0, 0))
    info.external_attr = 0o100644 << 16
    archive.writestr(info, body, compress_type=ZIP_DEFLATED)


def pack_frame(file, row):
    with np.load(file, allow_pickle=False) as f:
        rgb, d, lab, x, y, h, p, v = (
            f[k] for k in ("rgb", "depth", "label", "x", "y", "height", "pose", "velocity")
        )
    if fingerprint(rgb[:2], h) != row["input_sha256"]:
        raise ValueError(f"sensor mismatch at {file.name}")
    if (
        rgb.shape != (5, 64, 96, 3)
        or rgb.dtype != np.uint8
        or d.shape != rgb.shape[:-1]
        or lab.shape != d.shape
        or x.shape != h.shape
        or y.shape != h.shape
        or len(x) != row["returns"]
        or np.any((lab > 6) | (lab < 0))
        or not np.array_equal(d == 0, lab == 6)
        or np.any((d < 0) | (d > 655.35))
        or not all(np.isfinite(a).all() for a in (d, h, p, v))
        or any(np.any((a < 0) | (a >= 200)) for a in (x, y))
        or len(np.unique(y.astype(int) * 200 + x)) != len(x)
    ):
        raise ValueError(f"invalid training arrays in {file.name}")
    cm = np.rint(d * 100).astype(np.uint16)
    aux = np.stack([cm >> 8, cm & 255, lab], axis=-1).astype(np.uint8)
    sheet = np.concatenate([rgb, aux], axis=2).transpose(1, 0, 2, 3).reshape(64, 960, 3)
    state = FlightState(tuple(p[:3]), tuple(v), *p[3:])
    cams = cameras(state, surround=True)
    # World ray at (0,0), plus an increment per pixel. The viewer multiplies
    # by *optical* depth and adds the aircraft's logged position.
    rays = []
    for cam in cams:
        base = cam.rays()[0, 0]
        basis = np.stack((base, cam.rotation[0] / cam.focal, cam.rotation[1] / cam.focal))
        rays.append(basis.round(9).tolist())
    return (
        sheet,
        dict(
            t=row["time_s"],
            agl=row["agl_m"],
            hits=len(x),
            xyz=p[:3].round(5).tolist(),
            yaw=round(float(p[3]), 6),
            speed=round(float(np.linalg.norm(v)), 2),
            rays=rays,
            clip=row["clip"],
            frame=row["frame"],
        ),
        np.bincount(lab.ravel(), minlength=7),
    )


def package(root, reports, cache, out, path):
    index = json.loads((cache / "train.json").read_text())
    summary = json.loads((reports / "collection.json").read_text())
    samples = index["frames"]
    tiles = training_tiles(EXTRA)
    if (
        list(tiles) != summary["tiles"]
        or index["flights"] != summary["flights"]
        or len(index["flights"]) != len(tiles)
        or len(samples) != sum(LENGTHS) * len(tiles)
        or summary["passes"] != 1
        or not index["mesh"]
        or not index["surround"]
    ):
        raise ValueError("expected the full 19-tile collection with one sortie per tile")
    out.mkdir(parents=True, exist_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    counts = np.zeros(7, dtype=int)
    entries = {}
    with ZipFile(path, "w") as z:
        write(z, "README.txt", CREDIT.encode("utf8"))
        write(z, "train.json", (cache / "train.json").read_bytes())
        write(z, "collection.json", (reports / "collection.json").read_bytes())
        cursor = 0
        for i, tile in enumerate(tiles):
            poses = []
            layers = []
            for j, length in enumerate(LENGTHS):
                for n in range(length):
                    row = samples[cursor]
                    name = f"{cursor:06d}.npz"
                    if (row["file"], row["tile"], row["flight"], row["clip"], row["frame"]) != (
                        name,
                        tile,
                        i,
                        j,
                        n,
                    ) or (poses and row["time_s"] <= poses[-1]["t"]):
                        raise ValueError(f"misplaced or repeated frame {name}")
                    frame, meta, hist = pack_frame(cache / name, row)
                    counts += hist
                    layers.append(frame)
                    poses.append(meta)
                    write(z, name, (cache / name).read_bytes())
                    cursor += 1
            raw = Image.fromarray(np.concatenate(layers))
            with Image.open(root / tile / "ortho.jpg") as source:
                photo = source.resize((530, 530), Image.Resampling.LANCZOS)
            data = dict(
                tile=tile,
                poses=poses,
                photo=data_uri(photo, "JPEG", quality=86),
                pixels=sheet_data(raw),
            )
            file = out / f"{tile}.js"
            file.write_text(
                "window.receiveSamples("
                + json.dumps(data, separators=(",", ":"), allow_nan=False)
                + ")\n"
            )
            entries[tile] = dict(
                size=file.stat().st_size, sha256=hashlib.sha256(file.read_bytes()).hexdigest()
            )
        if counts.tolist() != summary["label_pixels"]:
            raise ValueError("pixel counts differ from the field log")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    (out / "index.js").write_text("window.sampleTiles=" + json.dumps(tiles) + "\n")
    info = dict(archive=path.name, sha256=digest, size=path.stat().st_size, pages=entries)
    (reports / "collection-files.json").write_text(json.dumps(info, indent=2) + "\n")
    print(
        "poses",
        cursor,
        "archive",
        path.stat().st_size,
        digest,
        "viewer",
        sum(v["size"] for v in entries.values()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/urban"))
    p.add_argument("--cache", type=Path, default=Path("runs/auto-clips"))
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--out", type=Path, default=Path("docs/samples"))
    p.add_argument("--zip", type=Path, default=Path("runs/bev-flight-autoflight-19.zip"))
    a = p.parse_args()
    package(a.root, a.reports, a.cache, a.out, a.zip)


if __name__ == "__main__":
    main()
