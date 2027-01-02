"""Store a static optional temporal head at three physical weight precisions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from export_pack import export_one


def export(head, out):
    out.mkdir(exist_ok=True, parents=True)
    files = {}
    for precision in ("fp32", "fp16", "fp8", "fp8fit"):
        path = out / (precision + ".onnx")
        entry = export_one(head, path, None, precision)
        print(precision, entry["bytes"], entry["smoke_max_abs"], entry["fp8_tensors"], flush=True)
        files[path.name] = entry
    meta = dict(
        files=files,
        precision_note="FP8 uses E4M3FN convolution weights, per output channel, cast to float32 before convolution.",
    )
    (out / "manifest.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export(args.head, args.out)
