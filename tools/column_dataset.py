"""Assemble paired one- and five-frame inputs from the identical two-camera exposures.

Both arms receive the same final pose and known cells. The one-frame arm
restarts the compact height/posterior bank as well as its texture bank.
Neither sees future frames, semantic surveys or labels during extraction.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
from air_pairs import KIT, OUT, ROOT, digest, read, root_for, settings, tag, unpack, unseal
from focus_shards import DEST, file
from fused_maps import CALIBRATION, FIT
from hydrography import grids
from pair_dataset import TILES
from pair_features import FILE
from transfer_paired import write

from bevflight.paired import acquire
from bevflight.vision.city_renderer import load_mesh_tile
from bevflight.vision.fusion import CHANNELS, SIDE
from bevflight.vision.rig_columns import Window
from bevflight.vision.rig_pair import CausalRig
from bevflight.vision.urban import History, Networks
from bevflight.zurich import INDEX

OUTPUT = OUT / "columns"
INPUT = OUTPUT / "dataset.json"
SHARDS = ("natural", "focus")
MODES = ("one", "five")


def folder(root, key, kind):
    return root / "paired/columns" / key / kind


def poses(root, key, kind):
    if kind == "natural":
        path = root / "paired/training" / key / "poses.json"
        notes = read(FILE)["tiles"][key]
        return path, read(path)["rows"], notes
    path = file(root, key, "rgb").parent / "poses.json"
    return path, read(path), read(DEST)["tiles"][key]


def packet_for(path, row, scene, notes, n, kind):
    if kind == "natural":
        fn = path.parent / "images" / row["name"]
        if digest(fn) != row["sha256"]:
            raise ValueError("changed snapshot")
        return unseal(fn)
    return acquire(scene, unpack(row["pose"]), notes["seed"] + n * 173, row["perturbed"])


def collect(a, key, scene, kind, ref, net, stamp):
    path, rows, notes = poses(a.storage, key, kind)
    if digest(path) != notes["poses"] or len(rows) != 160:
        raise ValueError("exposure ledger differs")
    dest = folder(a.storage, key, kind)
    if not a.smoke:
        dest.mkdir(exist_ok=True, parents=True)
    seq = {m: [] for m in MODES}
    positions, targets, offsets = [], [], [0]
    stats = np.zeros((5, 2, 4), float)
    for n, row in enumerate(rows[:5] if a.smoke else rows):
        t = n % 5
        if (row["clip"], row.get("time", row.get("t"))) != divmod(n, 5):
            raise ValueError("incorrect clip boundary")
        if t == 0:
            sensor = CausalRig(net, scene.grid)
            single = History(1)
            streams = {m: Window(1 if m == "one" else 5, native=True) for m in MODES}
        pose = unpack(row["pose"])
        packet = packet_for(path, row, scene, notes, n, kind)
        if tag(packet) != row["rgb"]:
            raise ValueError("changed pixel acquisition")
        combined = sensor.update(pose, t, packet)
        current = replace(combined, columns=single.add(t, sensor.history.frames[-1][1]))
        values = []
        for m, source in zip(MODES, (current, combined), strict=True):
            f, (v, u) = streams[m].sample(scene.grid, pose, t, packet, source)
            if not np.isfinite(f).all() or f.shape != (len(packet.x), CHANNELS):
                raise ValueError("invalid registration")
            if m == "one":
                pix = v * SIDE + u
            elif not np.array_equal(pix, v * SIDE + u):
                raise ValueError("unaligned cells")
            seq[m].append(f.astype(np.float16))
            values.append(source.columns)
        if t == 0 and not np.array_equal(seq["one"][-1], seq["five"][-1]):
            raise ValueError("histories should start empty")
        # Open reference cells only after the two independent feature banks.
        y, x = packet.y, packet.x
        k = INDEX[scene.semantic[y, x]]
        sub = ref[y, x]
        labels = np.where((k == 3) & (sub > 0) & (sub <= 3), sub, 0)
        truth = scene.top[y, x]
        for j, e in enumerate(values):
            error = abs(truth - e.mean)
            stats[t, j] += [len(y), np.sum(error), np.sum(error**2), np.sum(e.count > 1)]
        targets.append(np.column_stack((k, labels)).astype(np.uint8))
        positions.append(pix.astype(np.uint16))
        offsets.append(offsets[-1] + len(x))
    if a.smoke:
        print(key, kind, len(positions), offsets[-1], stats[-1])
        return
    y = np.concatenate(targets)
    payload = dict(targets=y, pixel=np.concatenate(positions), offsets=np.array(offsets))
    proofs = {}
    for name, mat in {**seq, **payload}.items():
        path = dest / (name + ".npy")
        tmp = path.with_suffix(".writing.npy")
        np.save(tmp, np.concatenate(mat) if name in seq else mat)
        tmp.replace(path)
        proofs[name] = digest(path)
    meta = dict(
        key=key,
        fit=key in FIT,
        source=stamp,
        shard=kind,
        sha256=proofs,
        frames=len(rows),
        labels=np.bincount(y[:, 0], minlength=6),
        types=np.bincount(y[:, 1], minlength=4),
        height=stats,
    )
    write(dest / "ledger.json", meta, False)


def check(root, key, kind, stamp):
    base = folder(root, key, kind)
    row = read(base / "ledger.json")
    n = sum(row["labels"])
    if (
        row["key"] != key
        or row["shard"] != kind
        or row["source"] != stamp
        or row["fit"] != (key in FIT)
        or row["frames"] != 160
        or n != sum(row["types"])
    ):
        raise ValueError("incorrect shard " + key)
    for name, size in (
        ("one", (n, CHANNELS)),
        ("five", (n, CHANNELS)),
        ("pixel", (n,)),
        ("targets", (n, 2)),
        ("offsets", (161,)),
    ):
        path = base / (name + ".npy")
        if row["sha256"][name] != digest(path) or np.load(path, mmap_mode="r").shape != size:
            raise ValueError("different feature array")
    return row


def identity():
    sources = [
        FILE,
        DEST,
        Path(__file__).resolve(),
        ROOT / "src/bevflight/vision/rig_columns.py",
        ROOT / "src/bevflight/vision/fusion.py",
        ROOT / "src/bevflight/vision/rig_pair.py",
        *(KIT / "compact" / (k + ".onnx") for k in ("view", "columns")),
    ]
    return {str(f.relative_to(ROOT)): digest(f) for f in sources}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    settings(p)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--partitions", type=int, default=1)
    p.add_argument("--index", type=int, default=0)
    a = p.parse_args()
    if not 0 <= a.index < a.partitions or a.check and a.partitions != 1:
        p.error("invalid shard assignment")
    net = None if a.check else Networks(KIT / "compact")
    truth = grids()
    version = identity()
    result = {}
    for i, k in enumerate(TILES):
        if i % a.partitions != a.index:
            continue
        scene = None
        for kind in SHARDS:
            start = perf_counter()
            path = folder(a.storage, k, kind) / "ledger.json"
            if not a.check and (a.smoke or not (a.resume and path.is_file())):
                if scene is None:
                    scene = load_mesh_tile(root_for(a, dict(tile=k)), k)
                collect(a, k, scene, kind, truth[k], net, version)
            if a.smoke:
                continue
            entry = check(a.storage, k, kind, version)
            result.setdefault(k, {})[kind] = entry
            print(i + 1, k, kind, entry["types"], round(perf_counter() - start, 2), flush=True)
        if a.smoke:
            return
        del scene
    if a.partitions > 1:
        return
    totals = {}
    for name, tiles in (("fit", FIT), ("dev", CALIBRATION)):
        counts = np.sum(
            [np.array(result[k][kind]["height"]) for k in tiles for kind in SHARDS], axis=0
        )
        totals[name] = dict(
            tiles=list(tiles),
            n=counts[:, 0, 0],
            mae=counts[:, :, 1] / counts[:, :, 0],
            rmse=np.sqrt(counts[:, :, 2] / counts[:, :, 0]),
            repeated=counts[:, 1, 3],
        )
    write(INPUT, dict(sources=version, raw=result, summary=totals), a.check)


if __name__ == "__main__":
    main()
