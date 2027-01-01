"""Locked synthetic splits. Score single and temporal inference on matching targets."""

import argparse
import json
from pathlib import Path

import torch

from bevflight.vision.corpus import open_split
from bevflight.vision.experiment import evaluate, load_network
from bevflight.vision.portable import ASSETS


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("runs/corpus"))
    cli.add_argument("--out", type=Path, default=Path("runs/vision.json"))
    cli.add_argument("--model", type=Path, default=ASSETS / "temporal.safetensors")
    cli.add_argument("--threads", type=int, default=2)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    net = load_network(args.model)
    results = {}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for split in ("test", "near_test", "routes_test"):
        data = open_split(args.root, split)
        for shift in (False, True):
            for frames in (1, 3):
                key = f"{split}_{'shift' if shift else 'clean'}_{frames}"
                record = evaluate(net, data, frames, shift=shift)
                results[key] = record
                print(
                    key, *(round(record[k], 5) for k in ("miou", "abs_rel", "delta_1")), flush=True
                )
        args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
