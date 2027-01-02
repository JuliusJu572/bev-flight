"""Optional external detector process, operated on two calibrated RGB images.

Run with an independently obtained local YOLO-World checkpoint. This tool
does not depend on the simulator, open a mesh, read a survey, inspect a
prompt or look up a flight pose. It emits image-plane boxes only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

WEIGHTS = "b614d33aa35b8e61d988041ff6939dfb3ed627af88ccaf643e4cdb822eb41d71"
VOCAB = {
    "building": ("building", "house", "apartment building", "building roof"),
    "tree": ("tree", "trees"),
    "road": ("road", "street"),
    "water": ("river", "lake", "water", "swimming pool"),
}
WORDS = tuple(x for group in VOCAB.values() for x in group)
THRESHOLD = 0.015
SIZE = 480


def model(a):
    if hashlib.sha256(a.weights.read_bytes()).hexdigest() != WEIGHTS:
        raise ValueError("unexpected local checkpoint, see the acquisition notes")
    import torch

    torch.set_num_threads(2)
    if a.device == "mps":
        torch.mps.set_per_process_memory_fraction(
            min(0.25, a.memory_gib * 2**30 / torch.mps.recommended_max_memory())
        )
    import cv2
    import ultralytics

    cv2.setNumThreads(1)
    det = ultralytics.YOLOWorld(str(a.weights))
    det.set_classes(list(WORDS))

    def infer(batch):
        bgr = [np.ascontiguousarray(im[..., ::-1]) for im in batch]
        results = det.predict(
            bgr, conf=THRESHOLD, iou=0.5, device=a.device, imgsz=SIZE, max_det=100, verbose=False
        )
        output = []
        for r in results:
            if tuple(r.orig_shape) != (SIZE, SIZE):
                raise ValueError("detector input changed size")
            b = r.boxes.cpu()
            output.append(
                [
                    [int(k), round(float(s), 6), *[round(float(x), 3) for x in rect]]
                    for k, s, rect in zip(b.cls, b.conf, b.xyxy, strict=True)
                ]
            )
        return output

    def memory():
        if a.device == "mps":
            torch.mps.synchronize()
            return [torch.mps.current_allocated_memory(), torch.mps.driver_allocated_memory()]
        return [0, 0]

    return infer, memory, dict(torch=str(torch.__version__), ultralytics=ultralytics.__version__)


def encode(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n"


def decode(path):
    return json.loads(path.read_text())


def camera_inputs(dirpath, k):
    with np.load(dirpath / (k + ".npz"), allow_pickle=False) as handle:
        pixels = handle["rgb"]
    if pixels.shape != (2, SIZE, SIZE, 3) or pixels.dtype != np.uint8:
        raise ValueError("expected full RGB front and nadir")
    return pixels


def run(a):
    base = a.inputs
    out = a.output
    out.mkdir(parents=True, exist_ok=True)
    predict, memory, versions = model(a)
    (out / "engine.json").write_text(
        encode(
            dict(
                weights=WEIGHTS,
                device=a.device,
                versions=versions,
                prompts=WORDS,
                grouping=VOCAB,
                confidence=THRESHOLD,
                pixels=SIZE,
                iou=0.5,
                batch=a.batch * 2,
                fp16=False,
            )
        )
    )
    for i, key in enumerate(a.only or a.queue.read_text().splitlines(), 1):
        source = base / key
        dest = out / (key + ".json")
        if a.resume and dest.exists():
            continue
        frames = sorted(p.stem for p in source.glob("*.npz"))
        if not frames or frames != [f"{j:04d}" for j in range(len(frames))]:
            raise ValueError("missing frame " + key)
        records = []
        for start in range(0, len(frames), a.batch):
            pixels = [camera_inputs(source, j) for j in frames[start : start + a.batch]]
            t = time.perf_counter()
            results = predict(np.concatenate(pixels))
            live, driver = memory()
            elapsed = time.perf_counter() - t
            if len(results) != len(pixels) * 2:
                raise ValueError("dropped detections")
            for off, rgb in enumerate(pixels):
                records.append(
                    dict(
                        rgb=hashlib.sha256(rgb).hexdigest(),
                        front=results[2 * off],
                        down=results[2 * off + 1],
                        seconds=round(elapsed / len(pixels), 6),
                        live=live,
                        driver=driver,
                    )
                )
        temp = dest.with_suffix(".tmp")
        temp.write_text(encode(records))
        temp.replace(dest)
        print(
            a.device,
            i,
            key,
            len(records),
            *[sum(len(r[c]) for r in records) for c in ("front", "down")],
            round(sum(r["seconds"] for r in records), 2),
            max(r["driver"] for r in records) // 2**20,
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--device", choices=("mps", "cpu", "cuda"), default="cpu")
    p.add_argument("--memory-gib", type=float, default=2.3)
    p.add_argument("--batch", type=int, default=1, choices=(1, 2, 3, 4))
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--only", nargs="+")
    g.add_argument("--queue", type=Path)
    p.add_argument("--resume", action="store_true")
    run(p.parse_args())
