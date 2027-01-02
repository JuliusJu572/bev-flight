"""Export small static pairs to CPU ONNX and check numerical agreement."""

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from safetensors.torch import load_file

from bevflight.vision.export import _clear_metadata
from bevflight.vision.urban_model import (
    BasicColumns,
    ColumnNet,
    ScanColumns,
    ScanView,
    TemporalColumns,
    ViewNet,
)


def export(root, name, model, shape, outputs):
    model.load_state_dict(load_file(str(root / f"{name}.safetensors")))
    model.eval()
    path = root / f"{name}.onnx"
    data = torch.rand(*shape)
    torch.onnx.export(
        model,
        (data,),
        str(path),
        input_names=["features"],
        output_names=outputs,
        opset_version=18,
        dynamo=True,
        external_data=False,
    )
    graph = onnx.load(str(path))
    _clear_metadata(graph)
    onnx.checker.check_model(graph)
    onnx.save(graph, str(path))
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    actual = session.run(None, {"features": data.numpy()})
    with torch.inference_mode():
        for a, b in zip(actual, model(data), strict=True):
            np.testing.assert_allclose(a, b.numpy(), atol=0.0005, rtol=0.0001)
    print(name, "ok", path.stat().st_size, "bytes")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("runs/models"))
    cli.add_argument("--scan", action="store_true", help="export the two range fusion heads")
    args = cli.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(37)
    if args.scan:
        export(args.root, "scan", ScanView(), (2, 23, 64, 96), ["logits", "depth"])
        export(args.root, "refined", ScanColumns(), (1, 43, 96, 96), ["logits", "top", "ground"])
        if (args.root / "temporal.safetensors").is_file():
            export(args.root, "temporal", TemporalColumns(), (1, 50, 96, 96), ["logits"])
        raise SystemExit(0)
    export(args.root, "view", ViewNet(), (2, 9, 64, 96), ["logits", "depth"])
    basic = "layers.0.0.weight" in load_file(str(args.root / "columns.safetensors"))
    export(
        args.root,
        "columns",
        BasicColumns() if basic else ColumnNet(),
        (1, 14 if basic else 22, 96, 96),
        ["logits", "top", "ground"],
    )
