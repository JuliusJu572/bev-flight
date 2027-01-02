"""Render training-only five-pose clips in the eight new mesh tiles.

Visit separate pool components and ordinary controls, never use any test
recording. Both surface and ground labels are written after feature extraction.
Only the small per-tile ledgers and their SHA-256 hashes need publishing.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from air_pairs import KIT, OUT, ROOT, digest, read, tag
from basin_area import KEYS, MANIFEST
from basin_area import verify as verify_tiles
from column_dataset import folder
from focus_shards import file, points, strip
from surface_targets import labels, summarize

from bevflight.paired import acquire
from bevflight.report import dumps
from bevflight.vision.city_renderer import load_mesh_tile
from bevflight.vision.fusion import CHANNELS, SIDE
from bevflight.vision.pixel_head import WIDTH, features
from bevflight.vision.rig_columns import Window
from bevflight.vision.rig_pair import CausalRig
from bevflight.vision.urban import Networks
from bevflight.zurich import INDEX

DEST = OUT / "registration/basins8.json"
SEED = 630095
NUM = 320
SHAPES = {
    "rgb": (np.uint8, (NUM, 480, 480, 3)),
    "features": (np.float16, (NUM, WIDTH + 2, 96, 96)),
    "names": (np.uint8, (NUM, 96, 96)),
}


def identity():
    files = [
        MANIFEST,
        Path(__file__),
        ROOT / "tools/focus_shards.py",
        ROOT / "tools/surface_targets.py",
        *(
            ROOT / "src/bevflight" / s
            for s in (
                "paired.py",
                "vision/rig_pair.py",
                "vision/rig_columns.py",
                "vision/city_renderer.py",
                "vision/pixel_head.py",
                "vision/fusion.py",
            )
        ),
        *(KIT / "compact" / (k + ".onnx") for k in ("view", "columns")),
    ]
    return {str(p.relative_to(ROOT)): digest(p) for p in files}


def locations(seg, category, rng):
    """Use components, not area, to sample the rare label."""
    import cv2

    n, cc = cv2.connectedComponents((category == 3).astype(np.uint8), connectivity=8)
    if n < 2:
        raise ValueError("no training label after the roof check")
    groups = [np.argwhere(cc == j) for j in range(1, n)]
    general = [(name, v) for name, v in points(seg, category, rng) if name != "pool"]
    rng.shuffle(general)
    choices = general[:12]
    for i in range(20):
        if i % len(groups) == 0:
            rng.shuffle(groups)
        group = groups[i % len(groups)]
        choices.append(("pool", group[int(rng.integers(len(group)))]))
    rng.shuffle(choices)
    if len(choices) != 32:
        raise ValueError("bad case mix")
    return choices


def record(root, key):
    return folder(root, key, "focus") / "basins.json"


def generate(root, base, key, ref, net, version, smoke=False):
    seed = SEED + KEYS.index(key)
    rng = np.random.default_rng(seed)
    scene = load_mesh_tile(base, key)
    g = scene.grid
    start = perf_counter()
    dest = folder(root, key, "focus")
    views = {}
    if not smoke:
        dest.mkdir(exist_ok=True, parents=True)
        file(root, key, "names").parent.mkdir(exist_ok=True, parents=True)
        for f, (typ, shape) in SHAPES.items():
            views[f] = np.lib.format.open_memmap(
                file(root, key, f).with_suffix(".writing"), "w+", dtype=typ, shape=shape
            )
    rows, seq, positions, targets, offsets = [], [], [], [], [0]
    for n, (name, pt) in enumerate(locations(scene.semantic, ref, rng)):
        sensor = CausalRig(net, g)
        window = Window(5, native=True)
        poses = strip(scene, pt, rng, n)
        for t, pose in enumerate(poses):
            i = n * 5 + t
            span = slice(2 * i, 2 * i + 2)
            truth = []

            def audit(z, sem, save=truth):
                save.append((z, sem))

            packet = acquire(scene, pose, seed + i * 173, n % 3 != 0, audit=audit)
            pred = sensor.update(pose, t, packet)
            cam = features(g, pose, packet, pred)
            f, (v, u) = window.sample(g, pose, t, packet, pred)
            if (
                f.shape != (len(packet.x), CHANNELS)
                or not np.isfinite(cam).all()
                or not np.isfinite(f).all()
            ):
                raise ValueError("invalid projection")
            seq.append(f.astype(np.float16))
            positions.append((v * SIDE + u).astype(np.uint16))
            offsets.append(offsets[-1] + len(packet.x))
            # Every channel of both model inputs is now fixed.
            z, sem = truth[0]
            y = INDEX[sem]
            y[z <= 0] = 6
            sub = labels(g, ref, pose, z, y)
            if not smoke:
                views["features"][span, :WIDTH] = cam
                views["features"][span, WIDTH] = z
                views["features"][span, WIDTH + 1] = y
                views["rgb"][span] = packet.rgb
                views["names"][span] = sub
            yy, xx = packet.y, packet.x
            kind = INDEX[scene.semantic[yy, xx]]
            fine = ref[yy, xx]
            typed = np.where((kind == 3) & (fine > 0) & (fine <= 3), fine, 0)
            targets.append(np.column_stack((kind, typed)).astype(np.uint8))
            rows.append(
                dict(
                    clip=n,
                    time=t,
                    pose=asdict(pose),
                    focus=name,
                    perturbed=n % 3 != 0,
                    rgb=tag(packet),
                )
            )
        if smoke and n == 1:
            print(
                "sample", key, len(rows), offsets[-1], round(perf_counter() - start, 2), flush=True
            )
            return
        if n % 4 == 3:
            for arr in views.values():
                arr.flush()
            del arr
        if n % 8 == 7:
            print("clips", key, n + 1, offsets[-1], round(perf_counter() - start, 2), flush=True)
    counts = summarize(views["names"])
    del views
    proofs = {}
    for f in SHAPES:
        p = file(root, key, f)
        p.with_suffix(".writing").replace(p)
        proofs[f] = digest(p)
    y = np.concatenate(targets)
    data = dict(
        five=np.concatenate(seq),
        targets=y,
        pixel=np.concatenate(positions),
        offsets=np.array(offsets),
    )
    for f, mat in data.items():
        p = dest / (f + ".npy")
        tmp = p.with_suffix(".tmp.npy")
        np.save(tmp, mat, allow_pickle=False)
        tmp.replace(p)
        proofs[f] = digest(p)
    doc = dest / "poses.json"
    doc.write_text(dumps(rows) + "\n")
    proofs["poses"] = digest(doc)
    result = dict(
        key=key,
        source=version,
        fit=True,
        cells=len(y),
        shutters=len(rows),
        sha256=proofs,
        labels=np.bincount(y[:, 0], minlength=6),
        types=np.bincount(y[:, 1], minlength=4),
        images=counts,
    )
    report = record(root, key)
    report.with_suffix(".tmp").write_text(dumps(result) + "\n")
    report.with_suffix(".tmp").replace(report)


def verify(root, key, stamp):
    dst = folder(root, key, "focus")
    item = read(record(root, key))
    n = item["cells"]
    if (
        item["key"] != key
        or not item["fit"]
        or item["source"] != stamp
        or item["shutters"] != 160
        or n != sum(item["types"])
        or n != sum(item["labels"])
        or digest(dst / "poses.json") != item["sha256"]["poses"]
    ):
        raise ValueError("wrong training source " + key)
    rows = read(dst / "poses.json")
    if len(rows) != 160 or any(
        divmod(i, 5) != (r["clip"], r["time"]) or r["perturbed"] != (r["clip"] % 3 != 0)
        for i, r in enumerate(rows)
    ):
        raise ValueError("bad pose order")
    for k, shape in {
        **{f: v[1] for f, v in SHAPES.items()},
        "five": (n, CHANNELS),
        "pixel": (n,),
        "targets": (n, 2),
        "offsets": (161,),
    }.items():
        p = file(root, key, k) if k in SHAPES else dst / (k + ".npy")
        if (
            digest(p) != item["sha256"][k]
            or np.load(p, mmap_mode="r", allow_pickle=False).shape != shape
        ):
            raise ValueError("wrong input " + str(p))
    if not item["images"]["pixels"][3] or not item["types"][3]:
        raise ValueError("absent rare class")
    return item


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage", type=Path, required=True)
    p.add_argument("--base", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    a = p.parse_args()
    if not 0 <= a.index < a.parts or a.check and a.parts != 1:
        p.error("invalid partition")
    base = a.base or a.storage / "basins8"
    verify_tiles(base)
    stamp = identity()
    net = None if a.check else Networks(KIT / "compact")
    records = {}
    with np.load(base / "training-labels.npz", allow_pickle=False) as labels:
        for i, key in enumerate(KEYS):
            if i % a.parts != a.index:
                continue
            if a.smoke:
                generate(a.storage, base, key, labels[key], net, stamp, True)
                continue
            if not a.check and not (a.resume and record(a.storage, key).is_file()):
                generate(a.storage, base, key, labels[key], net, stamp)
            records[key] = verify(a.storage, key, stamp)
            print(key, records[key]["types"], flush=True)
    if a.parts == 1 and not a.smoke:
        info = dict(
            source=stamp,
            tiles=records,
            train=list(KEYS),
            seed=SEED,
            shutters=sum(v["shutters"] for v in records.values()),
        )
        if a.check:
            if read(DEST) != info:
                raise ValueError("changed ledger")
        else:
            DEST.parent.mkdir(exist_ok=True, parents=True)
            DEST.write_text(dumps(info) + "\n")


if __name__ == "__main__":
    main()
