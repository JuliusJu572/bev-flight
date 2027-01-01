"""Explain the long-route depth metric without silently dropping near-zero rays."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from bevflight.vision.corpus import open_split
from bevflight.vision.experiment import batch, load_network
from bevflight.vision.portable import ASSETS


@torch.inference_mode()
def by_distance(root):
    torch.set_num_threads(2)
    net = load_network(ASSETS / "temporal.safetensors").eval()
    data = open_split(root, "routes_test")
    edges = np.asarray([0, 0.1, 1, 5, 25, 65, 100, 150, 250])
    count = np.zeros(len(edges) - 1, dtype=np.int64)
    error, relative, hit = np.zeros((3, len(count)))
    for start in range(0, len(data[0]), 4):
        x, m, _, d = batch(data, np.arange(start, min(len(data[0]), start + 4)), 3, "cpu")
        _, pred = net(x, m)
        keep = d > 0
        gt = d[keep].numpy().astype(float)
        pts = pred[keep].numpy()
        delta = np.abs(pts - gt)
        count += np.histogram(gt, edges)[0]
        for values, buf in [
            (delta, error),
            (delta / gt, relative),
            (np.maximum(pts / gt, gt / pts) < 1.25, hit),
        ]:
            buf += np.histogram(gt, edges, weights=values.astype(float))[0]
    rows = []
    for i in range(len(count)):
        n = int(count[i])
        rows.append(
            dict(
                min_m=edges[i],
                max_m=edges[i + 1],
                pixels=n,
                mae_m=error[i] / n,
                abs_rel=relative[i] / n,
                delta1=hit[i] / n,
                rel_error_fraction=relative[i] / relative.sum(),
            )
        )
    return dict(
        all_absrel=relative.sum() / count.sum(),
        at_least_1m=relative[2:].sum() / count[2:].sum(),
        buckets=rows,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("runs/corpus"))
    cli.add_argument("--out", type=Path, default=Path("runs/depth.json"))
    args = cli.parse_args()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(by_distance(args.root), indent=2) + "\n")
