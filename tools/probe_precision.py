"""Probe the trained first convolution with one Zürich RGB/range observation.

This reports the dtype accepted by the PyTorch device, not whether a device
uses native arithmetic internally. A failed conversion is never replaced by
a CPU result. Full end-to-end drift is measured by assess_deploy.py.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import conv2d

from bevflight.vision.city_renderer import load_mesh_tile
from bevflight.vision.runtime import setup
from bevflight.vision.urban import Networks
from bevflight.vision.urban_features import anchors, inputs
from bevflight.zurich import HELD, cameras, capture, pose


@torch.inference_mode()
def measure(root, device):
    net = Networks(root / "compact", "cpu")
    layer = next(m for m in net.models[0].modules() if isinstance(m, torch.nn.Conv2d))
    scene = load_mesh_tile(root, HELD[0])
    state = next(iter(pose(scene, np.random.default_rng(17412), frames=5)))
    rgb, depth, *_ = capture(scene, state, 17412, surround=True)
    features = inputs(rgb[:2], anchors(depth[:2]), state, cameras(state, False))
    x = torch.from_numpy(features).float()
    results = {}
    for name in ("float32", "float16", "float8_e4m3fn", "float8_e5m2"):
        stage = "dtype"
        try:
            dtype = getattr(torch, name)
            stage = "transfer"

            def cast(t, dtype=dtype):
                return t.to(dtype).to(device) if t is not None else None

            a, b, c = cast(x), cast(layer.weight), cast(layer.bias)
            stage = "convolution"
            out = conv2d(a, b, c, layer.stride, layer.padding, layer.dilation, layer.groups)
            stage = "readback"
            if out.device.type != device:
                raise RuntimeError("unexpected fallback")
            real = out.float().cpu()
            if name == "float32":
                reference = real
            results[name] = dict(
                accepted=True,
                dtype=str(out.dtype),
                device=out.device.type,
                finite=bool(real.isfinite().all()),
                shape=list(out.shape),
                max_drift=float(abs(reference - real).max()),
            )
        except (TypeError, RuntimeError, AttributeError, NotImplementedError) as exc:
            if name == "float32":
                raise
            results[name] = dict(
                accepted=False, stage=stage, reason=str(exc).splitlines()[0][:300]
            )
    return dict(
        torch=str(torch.__version__),
        device=device,
        os=platform.system(),
        machine=platform.machine(),
        tile=HELD[0],
        input_shape=list(x.shape),
        weights=list(layer.weight.shape),
        results=results,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    cli.add_argument("--root", type=Path, default=Path("examples/zurich"))
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    result = measure(args.root, setup(args.device, memory_gib=3.0))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["results"])


if __name__ == "__main__":
    main()
