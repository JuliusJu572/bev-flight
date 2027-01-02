"""Optional local detector. No third-party code or weights are bundled."""

from pathlib import Path

import numpy as np


def world_boxes(prompts, weights: Path | None, device="cpu", threshold=0.12, *, memory_gib=3.0):
    if not weights or not weights.is_file():
        raise ValueError("provide a trusted local --weights checkpoint")
    import torch
    from ultralytics import YOLOWorld

    torch.set_num_threads(2)
    if device == "mps":
        torch.mps.set_per_process_memory_fraction(
            min(0.35, memory_gib * 2**30 / torch.mps.recommended_max_memory())
        )
    model = YOLOWorld(str(weights))
    model.set_classes(list(prompts))

    def predict(rgb):
        bgr = np.ascontiguousarray(np.rint(rgb[..., ::-1] * 255).clip(0, 255).astype("uint8"))
        result = model.predict(
            bgr, conf=threshold, iou=0.5, device=device, imgsz=512, verbose=False
        )[0]
        boxes = result.boxes
        return [
            (float(score), *map(float, box))
            for score, box in zip(boxes.conf.tolist(), boxes.xyxy.tolist(), strict=True)
        ]

    return predict


def multi_scale(predict):
    """Use full context plus four overlapping crops, preserving pixel coordinates.

    Repeated boxes are combined by maximum per visible cell in project_boxes.
    Crops do not contribute independent votes to the temporal consensus.
    """

    def boxes(frame):
        height, width = frame.shape[:2]
        out = list(predict(frame))
        h, w = round(height * 0.625), round(width * 0.625)
        for left in (0, width - w):
            for top in (0, height - h):
                for q, x, y, r, b in predict(frame[top : top + h, left : left + w]):
                    out.append((q, x + left, y + top, r + left, b + top))
        return out

    return boxes


def serve(*, tiles=False):
    """Optional local service for a user-supplied trusted model and Python env."""
    import argparse
    import base64
    import json
    import sys

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--serve", action="store_true", required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--words", nargs="+", required=True)
    a = p.parse_args()
    predict = world_boxes(a.words, a.weights, "cpu", 0.025)
    ready = dict(ready=a.words)
    if tiles:
        predict = multi_scale(predict)
        ready["wide"] = True
    print("BEVBOX " + json.dumps(ready), flush=True)
    for message in sys.stdin.buffer:
        raw = base64.b64decode(message.strip(), validate=True)
        rgb = np.frombuffer(raw, np.uint8).reshape(336, 512, 3)
        boxes = predict(rgb.astype(np.float32) / 255.0)
        print("BEVBOX " + json.dumps(dict(boxes=boxes), allow_nan=False), flush=True)


if __name__ == "__main__":
    serve()
