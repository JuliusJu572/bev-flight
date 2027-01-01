"""Numerical agreement and CPU latency of the exact distributed artifacts."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from bevflight.vision.corpus import open_split
from bevflight.vision.experiment import batch, load_network
from bevflight.vision.portable import ASSETS, PortablePredictor, inputs


@torch.inference_mode()
def inspect(root):
    torch.set_num_threads(2)
    net = load_network(ASSETS / "temporal.safetensors").eval()
    onnx = PortablePredictor()
    dev = open_split(root, "dev")
    stats = {
        "parameters": sum(x.numel() for x in net.parameters()),
        "bytes": {p.name: p.stat().st_size for p in sorted(ASSETS.glob("*")) if p.is_file()},
    }
    for count in (1, 2, 3):
        errors = []
        for i in range(12):
            x, q, _, _ = batch(dev, [i], count, "cpu")
            scores, z = net(x, q)
            rgb = x[0].permute(0, 1, 3, 4, 2).contiguous().numpy()
            poses = q[0].numpy()
            logits, depth = onnx.session.run(None, inputs(rgb, poses))
            err = np.abs(depth - z.numpy())
            errors.append(
                [
                    float(err.max()),
                    float(err.mean()),
                    float((logits.argmax(2) != scores.numpy().argmax(2)).mean()),
                ]
            )
        stats[f"t{count}"] = dict(
            clips=12,
            max_depth_error_m=float(np.max(errors, axis=0)[0]),
            mean_depth_error_m=float(np.mean(errors, axis=0)[1]),
            label_disagreement=float(np.mean(errors, axis=0)[2]),
        )
    elapsed = []
    for i in range(115):
        start = time.monotonic()
        onnx(rgb, poses)
        if i >= 15:
            elapsed.append((time.monotonic() - start) * 1000)
    stats["cpu_1thread_ms"] = {
        "runs": 100,
        "p50": float(np.median(elapsed)),
        "p95": float(np.percentile(elapsed, 95)),
    }
    return stats


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("runs/corpus"))
    cli.add_argument("--out", type=Path, default=Path("runs/export.json"))
    a = cli.parse_args()
    d = inspect(a.root)
    print(d)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    a.out.write_text(json.dumps(d, indent=2) + "\n")
