"""Run the frozen Small encoder on the actual synchronized 480 px RGB pair.

This optional supplement measures keeping the full image teacher onboard.
We retain quantized features in a local scratch directory, never in Git.
A flight may read only the current frame and must match both RGB digests.
No map, command, depth or target label enters the encoder.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
from air_pairs import OUT, digest, order_path, plans, read, tag, unseal
from square_teacher import DEST, SIDE, square_encoder, taps
from transfer_paired import draw, write

PANEL = ("pilot", "review", "transfer")
SHAPE = (2, 4 * 384, SIDE, SIDE)
RESULTS = OUT / "optics"


def manifest(split):
    return RESULTS / (split + "-rgb.json")


def cases(split):
    return draw() if split == "transfer" else plans(split)


def upstream():
    return next(iter(read(DEST / "taps.json")["tiles"].values()))["source"]["upstream"]


def to_rgb(normalized):
    """Invert photo_input exactly for byte images. Reject any preprocessing change."""
    if normalized.shape != (2, 3, 480, 480) or normalized.dtype != np.float32:
        raise ValueError("wrong full-field tensor")
    values = normalized.transpose(0, 2, 3, 1)
    rgb = np.ascontiguousarray(np.rint((values + 1.0) * 127.5), np.uint8)
    if not np.array_equal(rgb.astype(np.float32) / 127.5 - 1.0, values):
        raise ValueError("teacher input is not the raw camera pair")
    return rgb


def hashed(rgb):
    return hashlib.sha256(np.ascontiguousarray(rgb)).hexdigest()


def expand(data):
    if data.dtype != np.int8 or data.shape != SHAPE:
        raise ValueError("unexpected teacher feature dimensions")
    return data.astype(np.float32) / 32.0


class Live:
    """Same 3/6/9/12 taps and int8 rounding as teacher training."""

    def __init__(self, checkpoint, device="mps", memory_gib=1.8):
        from bevflight.vision.runtime import setup

        if digest(checkpoint) != upstream():
            raise ValueError("wrong Small backbone")
        self.device = setup(device, memory_gib=memory_gib, threads=1)
        self.encoder = square_encoder(checkpoint, self.device)

    def __call__(self, normalized):
        return expand(taps(self.encoder, to_rgb(normalized)))


class Current:
    """Allow access to one frame, after its sensor and YOLO checks succeeded."""

    def __init__(self, file, spec, source):
        if digest(file) != spec["hash"] or len(source.index["frames"]) != len(spec["pairs"]):
            raise ValueError("feature cache or acquisition length changed")
        self.data = np.load(file, mmap_mode="r", allow_pickle=False)
        if self.data.shape != (len(spec["pairs"]), *SHAPE):
            raise ValueError("invalid synchronized cache")
        self.source = source
        self.pairs = spec["pairs"]
        self.n = 0

    def __call__(self, normalized):
        i = self.n
        if (
            self.source.offset != i + 1
            or self.source.most_recent is not None
            or i >= len(self.pairs)
        ):
            raise ValueError("unexpected exposure time")
        h = hashed(to_rgb(normalized))
        if h != self.pairs[i] or h != self.source.index["frames"][i]["rgb"]:
            raise ValueError("teacher RGB differs from detection RGB")
        self.n += 1
        return expand(self.data[i])


def export_key(model, folder, key, frames, dest, stamp):
    from bevflight.vision.runtime import used_mib
    from bevflight.vision.square_head import photo_input

    temp = dest.with_suffix(".tmp")
    data = np.lib.format.open_memmap(temp, "w+", dtype=np.int8, shape=(len(frames), *SHAPE))
    hashes, peak, seconds = [], 0, 0.0
    for i, frame in enumerate(frames):
        obs = unseal(folder / "input" / key / frame["shutter"])
        if tag(obs) != frame["rgb"]:
            raise ValueError("camera bytes changed")
        hashes.append(frame["rgb"])
        start = perf_counter()
        raw = taps(model.encoder, obs.rgb)
        seconds += perf_counter() - start
        if not i and not np.array_equal(expand(raw), model(photo_input(obs))):
            raise ValueError("direct and replayed representations differ")
        data[i] = raw
        peak = max(peak, used_mib(model.device))
    data.flush()
    del data
    temp.replace(dest)
    return dict(
        source=stamp, pairs=hashes, hash=digest(dest), peak_mib=peak, seconds=round(seconds, 5)
    )


def build(a):
    folder = order_path(a.storage, a.split)
    place = folder / "features-small"
    place.mkdir(parents=True, exist_ok=True)
    selected = cases(a.split)
    if selected != read(folder / "requests.json"):
        raise ValueError("wrong acquisition panel")
    encoder = upstream()
    model = None if a.check else Live(a.encoder, a.device, a.memory_gib)
    ledger = {}
    count, seconds, peak = 0, 0.0, 0
    hashes = [digest(Path(__file__)), digest(Path(__file__).with_name("square_teacher.py"))]
    for k, spec in selected.items():
        index = folder / "index" / (k + ".json")
        card = read(index)
        if card["spec"] != spec:
            raise ValueError("mismatched input flight")
        frames = card["frames"]
        stamp = dict(device=a.device, weights=encoder, acquisition=digest(index), code=hashes)
        dest = place / (k + ".npy")
        info = dest.with_suffix(".json")
        if a.check or (
            a.resume and dest.is_file() and info.is_file() and read(info)["source"] == stamp
        ):
            rec = read(info)
        else:
            rec = export_key(model, folder, k, frames, dest, stamp)
            write(info, rec, False)
        if (
            rec["source"] != stamp
            or rec["hash"] != digest(dest)
            or rec["pairs"] != [r["rgb"] for r in frames]
        ):
            raise ValueError("unverified teacher features")
        count += len(frames)
        seconds += rec["seconds"]
        peak = max(peak, rec["peak_mib"])
        ledger[k] = dict(file=rec["hash"], record=digest(info))
        if not a.check:
            print(a.split, len(ledger), k, count, rec["peak_mib"], rec["seconds"], flush=True)
    report = dict(
        split=a.split,
        encoder=encoder,
        device=a.device,
        cameras="front + down, 480 x 480 RGB. One pair per call. No geometry inputs.",
        code=hashes,
        count=count,
        step="Small ViT on both cameras. One repeat per launch excluded from duration.",
        elapsed=round(seconds, 5),
        driver_peak_mib=peak,
        cases=ledger,
    )
    write(manifest(a.split), report, a.check)
    print(a.split, "pairs", count, round(seconds, 2), peak, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage", type=Path, required=True)
    p.add_argument("--split", choices=PANEL, required=True)
    p.add_argument("--encoder", type=Path)
    p.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
    p.add_argument("--memory-gib", type=float, default=1.8)
    p.add_argument("--check", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if not args.check and args.encoder is None:
        p.error("supply the Small weights with --encoder")
    build(args)
