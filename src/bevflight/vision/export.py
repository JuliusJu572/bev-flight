"""Build a fixed-shape, self-contained ONNX graph for the six-image example."""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx
import torch
from torch import nn

from .experiment import load_network
from .portable import ASSETS


class ExportModel(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, rgb, relative):
        return self.net(rgb, relative, relative=True)


def _clear_metadata(message):
    """Keep the distributable graph free of build-host paths and stack traces."""
    if hasattr(message, "metadata_props"):
        del message.metadata_props[:]
    if hasattr(message, "doc_string"):
        message.doc_string = ""
    for descriptor, value in message.ListFields():
        if descriptor.message_type is not None:
            if descriptor.is_repeated:
                for item in value:
                    _clear_metadata(item)
            else:
                _clear_metadata(value)


def export(checkpoint: Path, output: Path):
    net = load_network(checkpoint)
    wrapper = ExportModel(net).eval()
    x = torch.zeros(1, 3, 2, 3, 64, 96)
    relative = torch.eye(4).repeat(1, 3, 2, 1, 1)
    output.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (x, relative),
            str(output),
            input_names=["rgb", "relative"],
            output_names=["logits", "depth_m"],
            opset_version=18,
            dynamo=True,
            external_data=False,
        )
    model = onnx.load(str(output))
    _clear_metadata(model)
    onnx.checker.check_model(model)
    onnx.save(model, str(output), save_as_external_data=False)
    print(f"parameters={sum(p.numel() for p in net.parameters())} bytes={output.stat().st_size}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ASSETS / "temporal.safetensors")
    parser.add_argument("--output", type=Path, default=Path("runs/temporal.onnx"))
    args = parser.parse_args()
    export(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
