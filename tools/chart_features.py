"""Extract local appearance descriptors for an optional aerial RGB prior.

Only reads RGB photographs. No height/semantic labels or mission files are
accepted. Keep the frozen Depth Anything V2 encoder separate from the small
decoder. Each 5 m cell corresponds to one patch token at every depth.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from chart_texture import photo
from east_panel import area

from bevflight.vision.runtime import setup, used_mib
from bevflight.vision.transfer import DepthEncoder
from bevflight.zurich import BLIND, HELD, MORE, TRAIN
from bevflight.zurich_splits import EXPANSION, EXTENT, RESERVE

FIT = (*TRAIN, *MORE, *EXPANSION)
TILES = (*FIT, *HELD, *BLIND, *EXTENT, *RESERVE)


@torch.inference_mode()
def descriptors(encoder, rgb, batch=1):
    """Crop the unreliable border of each context window. Output rows point north."""
    device = encoder.cls.device
    scale = encoder.cls.dtype
    h, w = encoder.h, encoder.w
    sy, sx = h - 8, w - 8
    views = [(i, j) for i in range(0, 200, sy) for j in range(0, 200, sx)]
    image = np.pad(rgb, [(40, 10 * h), (40, 10 * w), (0, 0)], mode="reflect")
    out = np.zeros((200, 200, 4 * encoder.dim), np.int8)
    for t in range(0, len(views), batch):
        v = views[t : t + batch]
        x = np.stack([image[10 * i : 10 * (i + h), 10 * j : 10 * (j + w)] for i, j in v])
        x = torch.from_numpy(x).permute(0, 3, 1, 2).to(device, dtype=scale) / 127.5 - 1.0
        # Quantise intermediate descriptors only. The chart posterior remains
        # float until serialised. No backbone tensors are redistributed.
        desc = torch.cat(encoder(x), 1).permute(0, 2, 3, 1).cpu().float().numpy()
        if not np.isfinite(desc).all():
            raise ValueError("invalid frozen descriptors")
        pixels = np.clip(np.rint(desc * 32), -127, 127).astype(np.int8)
        for (i, j), p in zip(v, pixels, strict=True):
            dy, dx = min(sy, 200 - i), min(sx, 200 - j)
            out[i : i + dy, j : j + dx] = p[4 : 4 + dy, 4 : 4 + dx]
    return out[::-1]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--map-root", type=Path, required=True)
    cli.add_argument("--encoder", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--device", default="auto")
    cli.add_argument("--half", action="store_true")
    cli.add_argument("--batch", type=int, default=1)
    cli.add_argument("--memory-gib", type=float, default=3.0)
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--only", nargs="+", choices=TILES)
    cli.add_argument("--field", action="store_true", help="separate eight-tile audit")
    cli.add_argument("--outer", action="store_true", help="new eight-tile transfer area")
    cli.add_argument("--east", action="store_true", help="Zürich east transfer panel")
    cli.add_argument("--valley", action="store_true", help="Limmat valley transfer panel")
    a = cli.parse_args()
    a.panel = (
        area(a.field, a.outer, a.valley, a.east)
        if a.field or a.outer or a.valley or a.east
        else None
    )
    device = setup(a.device, memory_gib=a.memory_gib)
    enc = DepthEncoder(a.encoder, 14).eval()
    if a.half:
        enc.half()
    enc.to(device)
    a.out.mkdir(parents=True, exist_ok=True)
    for key in a.panel or a.only or TILES:
        path = a.out / (key + ".npy")
        meta = a.out / (key + ".json")
        rgb, digest = photo(a.map_root, key)
        spec = dict(
            encoder_sha256=enc.digest,
            arch=enc.size,
            device=device,
            half=a.half,
            tile=key,
            rgb_sha256=digest,
            depths=list(enc.indices),
        )
        if a.resume and meta.exists() and path.exists():
            prev = json.loads(meta.read_text())
            if prev["spec"] != spec:
                raise ValueError("feature cache mismatch")
            continue
        start = perf_counter()
        values = descriptors(enc, rgb, a.batch)
        np.save(path, values, allow_pickle=False)
        record = dict(
            spec=spec,
            shape=values.shape,
            seconds=round(perf_counter() - start, 3),
            driver_mib=used_mib(device),
            bytes=path.stat().st_size,
        )
        meta.write_text(json.dumps(record, indent=2) + "\n")
        print(key, record["seconds"], record["driver_mib"], flush=True)
        del values


if __name__ == "__main__":
    main()
