"""Deployment-only model packs. An ONNX pack needs no PyTorch or ML compiler."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .context import ContextNetworks
from .urban import Networks
from .urban_features import probabilities

PARTS = {"lite": ("view", "columns"), "portable": ("view", "scan", "refined")}
SLOTS = {"view": 0, "columns": 1, "scan": 2, "refined": 3}
SHAPES = {
    "view": (9, 64, 96),
    "columns": (22, 96, 96),
    "scan": (23, 64, 96),
    "refined": (43, 96, 96),
}


def execution_providers(coreml):
    """Request Core ML compilation only when available, with explicit CPU fallback."""
    import onnxruntime as ort

    providers = ["CPUExecutionProvider"]
    if coreml:
        if "CoreMLExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("CoreML execution provider unavailable")
        providers.insert(
            0,
            (
                "CoreMLExecutionProvider",
                {
                    "ModelFormat": "MLProgram",
                    "MLComputeUnits": "ALL",
                    "RequireStaticInputShapes": "1",
                },
            ),
        )
    return providers


class Pack(ContextNetworks):
    """Only the camera and BEV heads used by this profile are opened."""

    def __init__(
        self,
        folder: Path,
        profile: str,
        *,
        coreml=False,
        threads=1,
        trace_dir: Path | None = None,
        reuse_scan=False,
    ):
        import onnxruntime as ort

        self.meta = json.loads((folder / "manifest.json").read_text())
        self.device = "onnx"
        self.basic = self.temporal = False
        self.refine = self.surround = profile == "portable"
        self.turns = self.meta["rotations"]
        self.reuse_scan = bool(reuse_scan)
        if self.reuse_scan and not self.refine:
            raise ValueError("only Portable has the additional scan stage")
        self.last_image = None
        self.last_fraction = 0.0
        if (
            profile not in PARTS
            or self.meta["profile"] != profile
            or set(self.meta["files"]) != set(PARTS[profile])
            or threads not in range(1, 9)
            or self.turns not in ((1, 2, 4) if self.surround else (1,))
        ):
            raise ValueError("invalid deployment pack or profile")
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads
        opt.inter_op_num_threads = 1
        opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
        providers = execution_providers(coreml)
        self.models = {}
        for name in PARTS[profile]:
            path = folder / (name + ".onnx")
            rec = self.meta["files"][name]
            if hashlib.sha256(path.read_bytes()).hexdigest() != rec["sha256"]:
                raise ValueError(f"weight mismatch for {name}")
            if trace_dir is not None:
                opt.enable_profiling = True
                opt.profile_file_prefix = str(trace_dir / name)
            session = ort.InferenceSession(str(path), opt, providers=providers)
            if coreml and "CoreMLExecutionProvider" not in session.get_providers():
                raise RuntimeError("failed to initialize requested CoreML backend")
            items = session.get_inputs()
            count = (5 if self.surround else 2) if name in ("view", "scan") else self.turns
            if (
                len(items) != 1
                or items[0].name != "features"
                or items[0].type != "tensor(float)"
                or tuple(items[0].shape) != (count, *SHAPES[name])
            ):
                raise ValueError(f"wrong input shape or type in {name}")
            self.models[SLOTS[name]] = session

    def forward(self, stage, features):
        session = self.models[stage]
        if stage != 3 or self.turns == 1:
            return session.run(None, {"features": features})
        rotations = (0, 2) if self.turns == 2 else (0, 1, 2, 3)
        batch = np.concatenate([np.rot90(features, k, axes=(-2, -1)) for k in rotations])
        logits, top, floor = session.run(None, {"features": batch})

        def reduce(a):
            return np.mean(
                [
                    np.rot90(v, -k, axes=(-2, -1))
                    for k, v in zip(rotations, np.split(a, len(rotations)), strict=True)
                ],
                axis=0,
            )

        return np.log(reduce(probabilities(logits)).clip(1.0e-8)), reduce(top), reduce(floor)

    def infer(self, *args, **kwargs):
        if self.reuse_scan:
            from .compact_scan import infer

            return infer(self, *args, **kwargs)
        if self.refine:
            return super().infer(*args, **kwargs)
        return Networks.infer(self, *args, **kwargs)
