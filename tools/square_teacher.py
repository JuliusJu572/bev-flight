"""Cache local image features for the high-resolution dual-camera study.

An RGB-only ViT receives the same square field of view as the detector.
The 24 x 24 token grid is aligned to the 96 x 96 supervision grid. No
teacher descriptors, backbone or camera RGB shards belong to the release.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from air_pairs import OUT, tag, unseal
from fused_maps import digest, read
from pair_dataset import CLIPS, TILES, verify
from pair_features import FILE

from bevflight.report import dumps

SIDE = 24
NUM = CLIPS * 10
THREADS = 1
DEST = OUT / "square"


def square_encoder(checkpoint, device):
    """Use upstream positional embeddings interpolated once, without changing the FOV."""
    import torch
    from safetensors import safe_open
    from torch.nn import functional as F

    from bevflight.vision.transfer import DepthEncoder

    encoder = DepthEncoder(checkpoint, 12).eval()
    if encoder.size != "small":
        raise ValueError("this teacher uses Small")
    with safe_open(checkpoint, framework="pt") as f:
        pos = f.get_tensor("backbone.embeddings.position_embeddings")
    patch = pos[:, 1:].reshape(1, 37, 37, encoder.dim).permute(0, 3, 1, 2)
    patch = F.interpolate(patch, size=(SIDE, SIDE), mode="bicubic", align_corners=False)
    encoder.h = encoder.w = SIDE
    encoder.pos = torch.cat([pos[:, :1], patch.flatten(2).transpose(1, 2)], 1)
    return encoder.half().to(device) if device != "cpu" else encoder


def taps(encoder, rgb):
    import torch

    with torch.inference_mode():
        x = torch.as_tensor(rgb.copy()).permute(0, 3, 1, 2)
        x = x.to(device=encoder.cls.device, dtype=encoder.cls.dtype) / 127.5 - 1
        z = torch.cat(encoder(x), 1)
        a = z.cpu().float().numpy()
        if not np.isfinite(a).all():
            raise ValueError("invalid image features")
        return np.clip(np.rint(32 * a), -127, 127).astype(np.int8)


def part(root, key, stage):
    return root / "paired/square" / key / (stage + ".npy")


def rgb_layer(root, key, dest, poses):
    base = root / "paired/training"
    card = base / key / "poses.json"
    data = read(card)
    if digest(card) != poses:
        raise ValueError("changed training poses")
    verify(data, base, False)
    for i, frame in enumerate(data["rows"]):
        photo = unseal(base / key / "images" / frame["name"])
        if tag(photo) != frame["rgb"]:
            raise ValueError("mismatch with onboard capture")
        dest[2 * i : 2 * i + 2] = photo.rgb


def extract(a, model, key, spec):
    file = part(a.storage, key, a.stage)
    temp = file.with_suffix(".tmp")
    file.parent.mkdir(exist_ok=True, parents=True)
    start = perf_counter()
    peak = 0
    if a.stage == "rgb":
        value = np.lib.format.open_memmap(temp, "w+", dtype=np.uint8, shape=(NUM, 480, 480, 3))
        rgb_layer(a.storage, key, value, spec["input"])
    else:
        from bevflight.vision.runtime import used_mib

        rgb = part(a.storage, key, "rgb")
        if digest(rgb) != spec["input"]:
            raise ValueError("unexpected RGB input")
        photos = np.load(rgb, mmap_mode="r")
        value = np.lib.format.open_memmap(
            temp, "w+", dtype=np.int8, shape=(NUM, model.dim * 4, SIDE, SIDE)
        )
        for j in range(0, NUM, a.batch):
            value[j : j + a.batch] = taps(model, photos[j : j + a.batch])
            peak = max(peak, used_mib(a.device))
            if j and j % 128 == 0:
                value.flush()
    value.flush()
    del value
    temp.replace(file)
    return dict(
        source=spec, cache=digest(file), peak_mib=peak, seconds=round(perf_counter() - start, 3)
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage", type=Path, required=True)
    p.add_argument("--stage", choices=("rgb", "taps"), required=True)
    p.add_argument("--encoder", type=Path)
    p.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--memory-gib", type=float, default=1.9)
    p.add_argument("--check", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--probe", action="store_true")
    a = p.parse_args()
    if a.batch < 1 or a.batch > 12:
        p.error("expected 1-12 images at a time")
    manifest = read(FILE)
    before = manifest["tiles"]
    meta = dict(source=digest(FILE), stage=a.stage, views=len(TILES) * NUM, tiles={})
    model = None
    if a.stage == "taps":
        from bevflight.vision.transfer import DIGEST

        before = read(DEST / "rgb.json")["tiles"]
        meta.update(
            encoder=DIGEST,
            layers=[3, 6, 9, 12],
            shape=[1536, SIDE, SIDE],
            device=a.device,
            batch=a.batch,
            encoding="symmetric INT8 times 32",
        )
        if not a.check:
            if a.encoder is None:
                p.error("--encoder must point at a local Depth Anything V2 Small")
            from bevflight.vision.runtime import setup

            dev = setup(a.device, memory_gib=a.memory_gib, threads=THREADS)
            model = square_encoder(a.encoder, dev)
    for i, key in enumerate(TILES, 1):
        path = part(a.storage, key, a.stage)
        file = path.with_suffix(".json")
        spec = dict(
            input=before[key]["poses" if a.stage == "rgb" else "cache"],
            stage=a.stage,
            upstream=meta.get("encoder"),
            batch=meta.get("batch"),
            device=meta.get("device"),
        )
        if a.check or (a.resume and file.exists()):
            row = read(file)
            if row["source"] != spec or digest(path) != row["cache"]:
                raise ValueError("changed cached features")
        else:
            row = extract(a, model, key, spec)
            file.write_text(dumps(row) + "\n")
        print(a.stage, i, key, row["seconds"], row["peak_mib"], flush=True)
        meta["tiles"][key] = row
        if a.probe:
            return
    DEST.mkdir(exist_ok=True, parents=True)
    summary = DEST / (a.stage + ".json")
    if a.check:
        if meta != read(summary):
            raise ValueError("changed preparation report")
    else:
        summary.write_text(dumps(meta) + "\n")


if __name__ == "__main__":
    main()
