"""Frozen RGB descriptors for the targeted strips, independent of their labels.

Use the original camera encoder and normalization. Files are local training
caches and do not need to be uploaded. Verify them before resuming.
"""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from air_pairs import digest, read
from focus_shards import DEST, file
from pair_dataset import TILES
from square_teacher import NUM, SIDE, square_encoder, taps
from transfer_alignment import record

from bevflight.vision.runtime import setup, used_mib
from bevflight.vision.transfer import DIGEST

OUT = DEST.parent / "focus-tokens.json"


def tokens(root, k):
    return root / "paired" / "focus" / k / "descriptors.npy"


def build(a):
    stamped = read(DEST)["tiles"]
    details = dict(
        protocol=digest(DEST),
        encoder=DIGEST,
        device=a.device,
        shape=[NUM, 1536, SIDE, SIDE],
        layers=[3, 6, 9, 12],
        encoding="INT8 symmetric times 32",
        batch=4,
        tiles={},
    )
    model = None
    for k in TILES:
        start = perf_counter()
        name = file(a.storage, k, "rgb")
        source = digest(name)
        if source != stamped[k]["hashes"]["rgb"]:
            raise ValueError("different target camera input")
        dst = tokens(a.storage, k)
        side = dst.with_suffix(".json")
        sig = dict(rgb=source, device=a.device, encoder=DIGEST)
        if a.check or (a.resume and side.exists() and dst.exists()):
            entry = read(side)
            if digest(dst) != entry["cache"] or entry["input"] != sig:
                raise ValueError("changed target cache")
        else:
            if model is None:
                if a.encoder is None or digest(a.encoder) != DIGEST:
                    raise ValueError("the original Depth Anything V2 Small checkpoint is required")
                dev = setup(a.device, memory_gib=a.memory_gib, threads=1)
                model = square_encoder(a.encoder, dev)
            rgb = np.load(name, mmap_mode="r", allow_pickle=False)
            tmp = dst.with_suffix(".tmp")
            out = np.lib.format.open_memmap(
                tmp, "w+", dtype=np.int8, shape=tuple(details["shape"])
            )
            peak = 0
            for j in range(0, NUM, 4):
                out[j : j + 4] = taps(model, rgb[j : j + 4])
                peak = max(peak, used_mib(a.device))
                if j % 64 == 60:
                    out.flush()
            out.flush()
            del out, rgb
            tmp.replace(dst)
            entry = dict(input=sig, cache=digest(dst), peak_mib=peak)
            record(side, entry, False)
        details["tiles"][k] = entry
        print(k, entry["peak_mib"], round(perf_counter() - start, 2), flush=True)
    record(OUT, details, a.check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage", type=Path, required=True)
    p.add_argument("--encoder", type=Path)
    p.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
    p.add_argument("--memory-gib", type=float, default=1.2)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check", action="store_true")
    build(p.parse_args())
