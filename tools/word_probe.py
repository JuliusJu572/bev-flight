"""External process for a controlled prompt vocabulary experiment.

The only detector inputs are RGB arrays. Every fifth shutter is selected
before detection, including empty frames. Evaluate each noun on every
capture. No subtype, flight state or reference is read by this program.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
from pair_boxes import SIZE, THRESHOLD, WEIGHTS, camera_inputs, encode

NOUNS = ("river", "lake", "swimming pool")
PROMPTS = {"three": NOUNS, "river": NOUNS[:1], "lake": NOUNS[1:2], "pool": NOUNS[2:]}
STRIDE = 5


def ids(root, name):
    count = len(list((root / name).glob("*.npz")))
    if count < 1:
        raise ValueError("missing exposures")
    return [f"{i:04d}" for i in range(0, count, STRIDE)]


def run(a):
    if hashlib.sha256(a.weights.read_bytes()).hexdigest() != WEIGHTS:
        raise ValueError("need the same trusted checkpoint")
    import torch

    torch.set_num_threads(1)
    if a.device == "mps":
        torch.mps.set_per_process_memory_fraction(
            min(0.25, a.memory_gib * 2**30 / torch.mps.recommended_max_memory())
        )
    import cv2
    import ultralytics

    cv2.setNumThreads(1)
    words = PROMPTS[a.arm]
    out = a.output / a.arm
    out.mkdir(exist_ok=True, parents=True)
    net = ultralytics.YOLOWorld(str(a.weights))
    net.set_classes(list(words))
    engine = dict(
        words=words,
        weights=WEIGHTS,
        stride=STRIDE,
        confidence=THRESHOLD,
        iou=0.5,
        device=a.device,
        torch=str(torch.__version__),
        ultralytics=ultralytics.__version__,
        size=SIZE,
        batch=2,
        fp16=False,
    )
    saved = out / "engine.json"
    if a.resume and saved.exists() and saved.read_text() != encode(engine):
        raise ValueError("configuration changed")
    saved.write_text(encode(engine))
    keys = a.queue.read_text().splitlines()
    for n, key in enumerate(keys, 1):
        path = out / (key + ".json")
        if a.resume and path.is_file():
            continue
        snapshots = []
        start = perf_counter()
        for num in ids(a.inputs, key):
            rgb = camera_inputs(a.inputs / key, num)
            bgr = [np.ascontiguousarray(x[..., ::-1]) for x in rgb]
            result = net.predict(
                bgr,
                conf=THRESHOLD,
                iou=0.5,
                device=a.device,
                imgsz=SIZE,
                max_det=100,
                verbose=False,
            )
            if len(result) != 2:
                raise ValueError("incomplete shutter")
            boxes = []
            for r in result:
                if (
                    tuple(r.orig_shape) != (SIZE, SIZE)
                    or tuple(r.names[j] for j in range(len(words))) != words
                ):
                    raise ValueError("unexpected detector preprocessing or labels")
                box = r.boxes.cpu()
                boxes.append(
                    [
                        [words[int(k)], round(float(q), 6), *[round(float(x), 3) for x in xy]]
                        for k, q, xy in zip(box.cls, box.conf, box.xyxy, strict=True)
                    ]
                )
            snapshots.append(
                dict(
                    t=int(num), rgb=hashlib.sha256(rgb).hexdigest(), front=boxes[0], down=boxes[1]
                )
            )
        peak = 0
        if a.device == "mps":
            torch.mps.synchronize()
            peak = torch.mps.driver_allocated_memory()
        temp = path.with_suffix(".tmp")
        temp.write_text(encode(snapshots))
        temp.replace(path)
        print(
            a.arm,
            n,
            key,
            len(snapshots),
            sum(len(r[k]) for r in snapshots for k in ("front", "down")),
            round(perf_counter() - start, 2),
            round(peak / 2**20),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--device", choices=("mps", "cpu", "cuda"), default="cpu")
    p.add_argument("--memory-gib", type=float, default=1.8)
    p.add_argument("--arm", choices=PROMPTS, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--queue", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    options = p.parse_args()
    if not np.isfinite(options.memory_gib) or options.memory_gib <= 0:
        p.error("positive device budget required")
    run(options)
