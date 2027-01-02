"""Build small ONNX packs with exact camera and rotation batch sizes.

Each deployment contains only the active stages. FP8 uses physical E4M3FN
initializers and one scale per output channel. An explicit cast back to
float32 precedes each convolution. This tests storage and rounding, without
making the runtime depend on a native FP8 convolution kernel.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from bevflight.vision.deployment import PARTS


def resize_batch(graph, batch):
    """These fixed graphs have only NCHW batches and spatial scale factors."""
    for node in graph.graph.node:
        if node.op_type not in {
            "Conv",
            "Mul",
            "Sigmoid",
            "Add",
            "Split",
            "Slice",
            "Resize",
            "Concat",
            "Tanh",
            "Min",
            "Clip",
            "Log",
            "Sub",
        }:
            raise ValueError(f"inspect batch dependency before exporting {node.op_type}")
    for v in (*graph.graph.input, *graph.graph.output):
        dims = v.type.tensor_type.shape.dim
        if len(dims) != 4:
            raise ValueError("only NCHW inputs and outputs supported")
        dims[0].dim_value = batch
    del graph.graph.value_info[:]
    return onnx.shape_inference.infer_shapes(graph, strict_mode=True)


def channel_scale(data, dtype, vmax, *, fit=False):
    """Compress each output channel without using poses or labels.

    Floating exponents make rounding periodic over one octave. The max
    coefficient can safely move between half scale and full scale here.
    Compare 32 mantissa alignments per channel and keep the original
    scale as a candidate. No extra metadata is needed on the device.
    """
    scale = np.max(np.abs(data), axis=(1, 2, 3), keepdims=True) / vmax
    scale = np.where(scale == 0, np.float32(1), scale).astype(np.float32)
    if not fit:
        return scale
    best = scale.copy()
    error = np.full_like(scale, np.inf)
    for factor in np.exp2(np.arange(32, dtype=np.float32) / 32):
        step = scale * factor
        restored = (data / step).clip(-vmax, vmax).astype(dtype).astype(np.float32) * step
        mse = np.sum((data - restored) ** 2, axis=(1, 2, 3), keepdims=True)
        best = np.where(mse < error, step, best)
        error = np.minimum(error, mse)
    return best


def weight8(model, *, fit=False):
    import ml_dtypes

    # Cast has supported native float8 inputs since opset 19. The original
    # graphs use the same non-quantized operators for the forward path.
    model = onnx.version_converter.convert_version(model, 19)
    # Float8 initializers also require the matching file format revision.
    model.ir_version = max(9, model.ir_version)
    g = model.graph
    weights = {node.input[1] for node in g.node if node.op_type == "Conv"}
    before = []
    e4m3 = ml_dtypes.float8_e4m3fn
    vmax = float(ml_dtypes.finfo(e4m3).max)
    for t in list(g.initializer):
        if t.name not in weights:
            continue
        if t.data_type != TensorProto.FLOAT or len(t.dims) != 4:
            raise ValueError("expected floating convolution kernels")
        name = t.name
        data = numpy_helper.to_array(t)
        scale = channel_scale(data, e4m3, vmax, fit=fit)
        packed = (data / scale).clip(-vmax, vmax).astype(e4m3)
        if not np.isfinite(packed.astype(np.float32)).all():
            raise ValueError("FP8 overflow")
        q = helper.make_tensor(
            name + ".e4", TensorProto.FLOAT8E4M3FN, list(t.dims), packed.tobytes(), raw=True
        )
        g.initializer.remove(t)
        g.initializer.extend((q, numpy_helper.from_array(scale, name + ".scale")))
        before.extend(
            [
                helper.make_node(
                    "Cast",
                    [q.name],
                    [name + ".expanded"],
                    to=TensorProto.FLOAT,
                    name=name + ".cast",
                ),
                helper.make_node(
                    "Mul", [name + ".expanded", name + ".scale"], [name], name=name + ".rescale"
                ),
            ]
        )
    if len(before) != 2 * len(weights):
        raise ValueError("missing convolution weights")
    original = list(g.node)
    del g.node[:]
    g.node.extend(before + original)
    return model


def cpu(path):
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    opt.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opt, providers=["CPUExecutionProvider"])


def run_batches(session, inputs):
    batch = session.get_inputs()[0].shape[0]
    outs = []
    for i in range(0, len(inputs), batch):
        sl = inputs[np.minimum(np.arange(i, i + batch), len(inputs) - 1)]
        outs.append(session.run(None, {"features": sl}))
    return [np.concatenate(items, 0)[: len(inputs)] for items in zip(*outs, strict=True)]


def export_one(source, output, batch, precision):
    graph = onnx.load(source)
    if batch is not None:
        graph = resize_batch(graph, batch)
    else:
        # The world-aligned decoder has a constant singleton batch and
        # shape-dependent channel gathers. Preserve its traced graph.
        if tuple(d.dim_value for d in graph.graph.input[0].type.tensor_type.shape.dim) != (
            1,
            64,
            80,
            80,
        ):
            raise ValueError("expected a single 80x80 fusion window")
        if precision != "fp32":
            graph = onnx.shape_inference.infer_shapes(graph, strict_mode=True)
    if precision == "fp16":
        from onnxruntime.transformers.float16 import convert_float_to_float16

        graph = convert_float_to_float16(graph, keep_io_types=True, disable_shape_infer=True)
        # The ORT converter appends input casts after their consumers.
        # Topologically sort before validation and serialization.
        g = graph.graph
        pending = list(g.node)
        del g.node[:]
        available = {t.name for t in [*g.input, *g.initializer]} | {""}
        while pending:
            ready = [n for n in pending if set(n.input) <= available]
            if not ready:
                raise ValueError("conversion left unreachable nodes")
            pending = [n for n in pending if not set(n.input) <= available]
            g.node.extend(ready)
            available.update(k for n in ready for k in n.output)
    elif precision in ("fp8", "fp8fit"):
        graph = weight8(graph, fit=precision == "fp8fit")
    elif precision != "fp32":
        raise ValueError("unknown storage format")
    onnx.checker.check_model(graph, full_check=True)
    onnx.save(graph, output)
    test = cpu(output)
    shape = test.get_inputs()[0].shape
    # Wiring check only. Accuracy is measured independently on mesh renders.
    random = np.random.default_rng(83).uniform(0.05, 0.95, shape).astype(np.float32)
    expected = run_batches(cpu(source), random)
    received = test.run(None, {"features": random})
    delta = []
    for actual, ref in zip(received, expected, strict=True):
        if ref.shape != actual.shape or not np.isfinite(actual).all():
            raise ValueError("invalid export output")
        if precision == "fp32":
            np.testing.assert_allclose(actual, ref, atol=0.0006, rtol=0.0001)
        delta.append(round(float(np.max(np.abs(actual - ref))), 7))
    return dict(
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        bytes=output.stat().st_size,
        input=shape,
        smoke_max_abs=delta,
        fp8_tensors=sum(t.data_type == TensorProto.FLOAT8E4M3FN for t in graph.graph.initializer),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("examples/zurich"))
    p.add_argument("--out", type=Path, default=Path("runs/deploy"))
    p.add_argument("--profiles", nargs="+", choices=tuple(PARTS), default=list(PARTS))
    p.add_argument(
        "--precision",
        nargs="+",
        choices=("fp32", "fp16", "fp8", "fp8fit"),
        default=["fp32", "fp16", "fp8"],
    )
    p.add_argument("--rotations", type=int, choices=(1, 2, 4), default=4)
    a = p.parse_args()
    for profile in a.profiles:
        turns = a.rotations if profile == "portable" else 1
        suffix = f"-r{turns}" if turns < 4 and profile == "portable" else ""
        for precision in a.precision:
            dest = a.out / (profile + "-" + precision + suffix)
            dest.mkdir(parents=True, exist_ok=True)
            entries = {}
            for name in PARTS[profile]:
                src = (
                    a.root
                    / ("mesh" if name in ("scan", "refined") else "compact")
                    / (name + ".onnx")
                )
                size = (5 if profile == "portable" else 2) if name in ("view", "scan") else turns
                entries[name] = export_one(src, dest / src.name, size, precision)
            obj = dict(
                profile=profile,
                precision=precision,
                rotations=turns,
                files=entries,
                bytes=sum(x["bytes"] for x in entries.values()),
                arithmetic={
                    "fp32": "float32",
                    "fp16": "float16 graph with float32 IO, provider may promote",
                    "fp8": "E4M3FN conv weights expanded to float32",
                    "fp8fit": "E4M3FN conv weights with channel MSE fit, expanded to float32",
                }[precision],
            )
            (dest / "manifest.json").write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
            print(dest.name, obj["bytes"], "bytes", flush=True)


if __name__ == "__main__":
    main()
