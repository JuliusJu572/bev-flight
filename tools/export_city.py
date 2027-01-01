"""Export a 192 × 128 nadir-input model. No semantic mask in the demo files."""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx
import torch
from safetensors.torch import load_file

from bevflight.vision.city_model import CityNet
from bevflight.vision.export import _clear_metadata


def export(source, out):
    torch.set_num_threads(2)
    net = CityNet()
    net.load_state_dict(load_file(str(source)))
    net.eval()
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        net,
        (torch.zeros(1, 3, 128, 192),),
        str(out),
        input_names=["rgb"],
        output_names=["labels", "centers"],
        opset_version=18,
        dynamo=True,
        external_data=False,
    )
    model = onnx.load(str(out))
    _clear_metadata(model)
    onnx.checker.check_model(model)
    onnx.save(model, str(out))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, default=Path("runs/swiss/city.safetensors"))
    cli.add_argument("--out", type=Path, default=Path("runs/swiss/city.onnx"))
    a = cli.parse_args()
    export(a.model, a.out)
