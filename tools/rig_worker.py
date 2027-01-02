"""Local optional detector process. Input is just a fixed-size pair of RGB byte arrays."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
from pair_boxes import SIZE, VOCAB, WEIGHTS, WORDS, encode, model


def send(**payload):
    print("RIG " + encode(payload), end="", flush=True)


def serve(args):
    predict, memory, versions = model(args)
    send(ready=True, prompts=WORDS, groups=VOCAB, weights=WEIGHTS, versions=versions, size=SIZE)
    count = SIZE * SIZE * 6
    while packet := sys.stdin.buffer.read(count):
        if len(packet) != count:
            raise ValueError("incomplete RGB pair")
        a = np.frombuffer(packet, dtype=np.uint8).reshape(2, SIZE, SIZE, 3)
        boxes = predict(a)
        live, reserved = memory()
        send(rgb=hashlib.sha256(packet).hexdigest(), boxes=boxes, live=live, driver=reserved)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--device", choices=("mps", "cpu", "cuda"), default="cpu")
    p.add_argument("--memory-gib", type=float, default=1.8)
    serve(p.parse_args())
