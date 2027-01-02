"""Compute 5-frame optical features from recorded training poses.

Each exposure consists of one original forward/downward pair. Only the
first 44 predicted/observed channels and RGB enter the camera network.
The geometry branch reads estimated height at the same time. Evaluation
flights, aerial imagery, reference depths and labels are not model inputs.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from air_pairs import OUT, ROOT, digest, read, unpack
from column_dataset import INPUT, SHARDS, folder, poses
from fit_surface_camera import BASE
from fit_surface_camera import folder as camera
from fix_study import best
from fused_maps import CALIBRATION, FIT
from pair_features import FILE
from safetensors.torch import load_file
from square_teacher import DEST
from surface_camera import SurfaceCamera
from train_surface_names import FOCUS, WIDTH, paths

from bevflight.model import Grid
from bevflight.report import dumps
from bevflight.vision.runtime import setup, used_mib
from bevflight.vision.semantic_bank import EXTRA, Bank

REG = OUT / "registration"
MANIFEST = REG / "observations.json"
CHOICE = "pupil"


def source():
    cam = best(CHOICE)
    weights = camera(cam) / "head.safetensors"
    if digest(weights) != read(BASE / (cam + ".json"))["weights"]:
        raise ValueError("changed camera encoder")
    files = [
        Path(__file__),
        ROOT / "src/bevflight/vision/semantic_bank.py",
        ROOT / "tools/surface_camera.py",
        INPUT,
        FILE,
        FOCUS,
        DEST / "rgb.json",
        weights,
    ]
    return {str(f.relative_to(ROOT)): digest(f) for f in files}


def archive(root, key, group):
    return root / "paired/registration" / key / group


def arrays(root, key, group):
    path, rows, notes = poses(root, key, group)
    if digest(path) != notes["poses"] or len(rows) != 160:
        raise ValueError("pose ledger differs")
    has_focus = group == "focus"
    image = paths(root, key, has_focus)[:2]
    if has_focus:
        hashes = [notes["hashes"][k] for k in ("features", "rgb")]
    else:
        hashes = [notes["features"], read(DEST / "rgb.json")["tiles"][key]["cache"]]
    if [digest(path) for path in image] != hashes:
        raise ValueError("wrong camera data")
    data = read(INPUT)["raw"][key][group]
    col = []
    for field in ("pixel", "five", "offsets"):
        f = folder(root, key, group) / (field + ".npy")
        if digest(f) != data["sha256"][field]:
            raise ValueError("inconsistent geometry source")
        col.append(np.load(f, mmap_mode="r", allow_pickle=False))
    raw, rgb = [np.load(f, mmap_mode="r", allow_pickle=False) for f in image]
    if raw.shape != (320, WIDTH + 2, 96, 96) or rgb.shape != (320, 480, 480, 3):
        raise ValueError("invalid camera layout")
    return rows, raw, rgb, *col


def forward(net, features, rgb, dev):
    # Exclude the two supervision planes before copying anything to the accelerator.
    x = torch.tensor(features[:, :WIDTH], device=dev, dtype=torch.float32)
    image = torch.tensor(rgb.transpose(0, 3, 1, 2), device=dev, dtype=torch.float32)
    a, d, b, q, s, w = net(x, image / 127.5 - 1)
    return [
        v.cpu().numpy()
        for v in (
            a.softmax(1),
            d[:, 0],
            b[:, 0],
            q[:, 0].sigmoid(),
            s.softmax(1),
            w[:, 0].sigmoid(),
        )
    ]


@torch.inference_mode()
def collect(root, key, group, net, stamp, dev, smoke=False):
    t0 = perf_counter()
    rows, raw, rgb, pixel, data, offsets = arrays(root, key, group)
    grid = Grid(200, 200, 5, 2.5, 2.5)
    values = []
    stats = np.zeros((5, 4), np.float64)
    peak = 0
    for n in range(0, 6 if smoke else 160, 2):
        pair = slice(2 * n, 2 * n + 4)
        signals = forward(net, raw[pair], rgb[pair], dev)
        for j in (0, 1):
            i = n + j
            row = rows[i]
            s = slice(offsets[i], offsets[i + 1])
            t = i % 5
            if (row["clip"], row.get("time", row.get("t"))) != divmod(i, 5):
                raise ValueError("out of order camera record")
            if t == 0:
                bank = Bank()
            pose = unpack(row["pose"])
            sig = tuple(v[2 * j : 2 * j + 2] for v in signals)
            extra = bank.update(grid, pose, t, pixel[s], data[s], sig)
            if not np.isfinite(extra).all() or extra.shape != (len(pixel[s]), EXTRA):
                raise ValueError("unregistered frame")
            support, accum = extra[:, -2:].T
            stats[t] += [
                len(support),
                np.sum(support >= 0.10),
                np.sum(accum >= 0.02),
                float(accum.sum()),
            ]
            values.append(extra.astype(np.float16))
            peak = max(peak, bank.nbytes)
    out = np.concatenate(values)
    print(key, group, len(out), round(perf_counter() - t0, 1), used_mib(dev), peak, flush=True)
    if smoke:
        return
    dest = archive(root, key, group)
    dest.mkdir(exist_ok=True, parents=True)
    tmp = dest / "features.tmp.npy"
    np.save(tmp, out, allow_pickle=False)
    target = dest / "features.npy"
    tmp.replace(target)
    r = dict(
        key=key,
        group=group,
        source=stamp,
        fit=key in FIT,
        cells=len(out),
        shutters=len(rows),
        summary=stats.tolist(),
        peak_bank_bytes=peak,
        device=dev,
        driver_mib=used_mib(dev),
        sha256=digest(target),
    )
    (dest / "index.json").write_text(dumps(r) + "\n")


def verify(root, key, group, stamp):
    dest = archive(root, key, group)
    r = read(dest / "index.json")
    p = dest / "features.npy"
    if (
        r["key"] != key
        or r["group"] != group
        or r["fit"] != (key in FIT)
        or r["source"] != stamp
        or r["shutters"] != 160
        or digest(p) != r["sha256"]
        or np.load(p, mmap_mode="r").shape != (r["cells"], EXTRA)
        or r["cells"] != sum(read(INPUT)["raw"][key][group]["labels"])
    ):
        raise ValueError("wrong projected data")
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage", type=Path, required=True)
    p.add_argument("--device", choices=("mps", "cpu", "cuda", "auto"), default="auto")
    p.add_argument("--memory-gib", type=float, default=1.3)
    for k in ("resume", "check", "smoke"):
        p.add_argument("--" + k, action="store_true")
    a = p.parse_args()
    stamp = source()
    if not a.check:
        dev = setup(a.device, threads=1, memory_gib=a.memory_gib)
        net = SurfaceCamera(CHOICE)
        net.load_state_dict(load_file(camera(best(CHOICE)) / "head.safetensors"))
        net.to(dev).eval()
    rows = {}
    for key in FIT + CALIBRATION:
        for group in SHARDS:
            if a.smoke:
                collect(a.storage, key, group, net, stamp, dev, True)
                if group == SHARDS[-1]:
                    return
                continue
            path = archive(a.storage, key, group)
            if not a.check and not (a.resume and (path / "index.json").is_file()):
                collect(a.storage, key, group, net, stamp, dev)
            rows[key + "/" + group] = verify(a.storage, key, group, stamp)
    manifest = dict(
        method=best(CHOICE),
        source=stamp,
        records=rows,
        pairs=sum(v["shutters"] for v in rows.values()),
        train=list(FIT),
        development=list(CALIBRATION),
        peak_driver_mib=max(v["driver_mib"] for v in rows.values()),
        peak_bank_bytes=max(v["peak_bank_bytes"] for v in rows.values()),
    )
    if not a.check:
        REG.mkdir(exist_ok=True, parents=True)
        MANIFEST.write_text(dumps(manifest) + "\n")
    if read(MANIFEST) != manifest:
        raise ValueError("projected features changed")
    print(manifest["pairs"], manifest["peak_driver_mib"], manifest["peak_bank_bytes"])


if __name__ == "__main__":
    main()
