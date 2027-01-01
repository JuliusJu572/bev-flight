"""Optional local detector. No third-party code or weights are bundled."""

from pathlib import Path

import numpy as np


def world_boxes(prompts, weights: Path | None, device="cpu", threshold=0.12):
    if not weights or not weights.is_file():
        raise ValueError("provide a trusted local --weights checkpoint")
    import torch
    from ultralytics import YOLOWorld

    torch.set_num_threads(2)
    if device == "mps":
        torch.mps.set_per_process_memory_fraction(
            min(0.35, 3 * 2**30 / torch.mps.recommended_max_memory())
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
