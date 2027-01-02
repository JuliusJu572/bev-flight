"""Two-stage Zurich inference and a finite, pose-aligned evidence window."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ..mapping import Observation, Posterior
from ..model import Land
from ..zurich import IDS, cameras, capture
from .urban_features import RANGE_ERROR, anchors, inputs, patch, probabilities


class Networks:
    """The frozen export uses ONNX Runtime. Training and Apple GPU runs use PyTorch."""

    def __init__(
        self, folder: Path, device="onnx", encoder=None, refine=None, *, surround=False, half=False
    ):
        self.device = device
        self.half = half
        if half and device == "onnx":
            raise ValueError("use an explicit FP16 ONNX pack")
        self.refine = refine is not None
        self.surround = surround
        self.temporal = self.refine and (refine / "temporal.safetensors").is_file()
        if device == "onnx":
            if encoder is not None:
                raise ValueError("the adapted encoder requires a PyTorch device")
            import onnxruntime as ort

            opt = ort.SessionOptions()
            opt.intra_op_num_threads = 1
            opt.inter_op_num_threads = 1
            self.models = [
                ort.InferenceSession(
                    str(folder / f"{n}.onnx"), opt, providers=["CPUExecutionProvider"]
                )
                for n in ("view", "columns")
            ]
            self.basic = self.models[1].get_inputs()[0].shape[1] == 14
            if self.refine:
                self.models.extend(
                    ort.InferenceSession(
                        str(refine / f"{n}.onnx"), opt, providers=["CPUExecutionProvider"]
                    )
                    for n in ("scan", "refined")
                )
            if self.temporal:
                self.models.append(
                    ort.InferenceSession(
                        str(refine / "temporal.onnx"), opt, providers=["CPUExecutionProvider"]
                    )
                )
        else:
            from safetensors.torch import load_file

            from .urban_model import BasicColumns, ColumnNet, ViewNet

            self.basic = "layers.0.0.weight" in load_file(str(folder / "columns.safetensors"))
            if encoder is None:
                view = ViewNet()
            else:
                import json

                from .transfer import AdaptedView, PyramidView

                config = folder / "training.json"
                specs = json.loads(config.read_text()) if config.exists() else {}
                constructor = PyramidView if specs.get("pyramid") else AdaptedView
                view = constructor(encoder, specs.get("scale", 4))
                if specs.get("sha256", view.encoder.digest) != view.encoder.digest:
                    raise ValueError("encoder mismatch")
            # The refinement path replaces the column readout entirely.
            self.models = [
                view,
                None if self.refine else (BasicColumns() if self.basic else ColumnNet()),
            ]
            for model, name in zip(self.models, ("view", "columns"), strict=True):
                if model is None:
                    continue
                model.load_state_dict(load_file(str(folder / f"{name}.safetensors")))
                model.eval()
                if half:
                    model.half()
                model.to(device)
            if self.refine:
                from .urban_model import ScanColumns, ScanView

                for model, name in [(ScanView(), "scan"), (ScanColumns(), "refined")]:
                    model.load_state_dict(load_file(str(refine / f"{name}.safetensors")))
                    if half:
                        model.half()
                    self.models.append(model.eval().to(device))

            if self.temporal:
                from .urban_model import TemporalColumns

                model = TemporalColumns()
                model.load_state_dict(load_file(str(refine / "temporal.safetensors")))
                if half:
                    model.half()
                self.models.append(model.eval().to(device))

    def correct(self, grid, state, estimate, history):
        if not self.temporal:
            return estimate
        from .temporal_columns import combine, local_patch

        detail = combine(estimate, history.frames)
        x, (v, u) = local_patch(grid, state, estimate.cells, detail)
        (logits,) = self.forward(4, x)
        p = probabilities(logits)[0][:, v, u].T
        # The learned semantic adjustment never changes the height envelope.
        return replace(estimate, probs=p)

    def forward(self, stage, features):
        if self.device == "onnx":
            if stage in (0, 2) and len(features) > 2:
                # Reuse the static two-camera export, discard the last padding item.
                batches = [
                    self.models[stage].run(
                        None, {"features": features[[i, min(i + 1, len(features) - 1)]]}
                    )
                    for i in range(0, len(features), 2)
                ]
                return tuple(
                    np.concatenate(items)[: len(features)] for items in zip(*batches, strict=True)
                )
            return self.models[stage].run(None, {"features": features})
        import torch

        with torch.inference_mode():
            inp = torch.from_numpy(features).to(
                self.device, dtype=torch.float16 if self.half else torch.float32
            )
            out = self.models[stage](inp)
            return tuple(y.cpu().float().numpy() for y in out)

    def infer(self, grid, state, rgb, sparse, x, y, returns):
        cams = cameras(state, self.surround)
        logits, depth = self.forward(0, inputs(rgb, sparse, state, cams))
        image_p = probabilities(logits)
        colour = rgb.astype(np.float32) / 127.5 - 1
        if self.refine:
            from .scan import condition, enrich

            signals, ids = condition(grid, state, rgb, x, y, returns, image_p, depth, cams)
            logits, depth = self.forward(2, signals)
            image_p = probabilities(logits)
        features = patch(
            grid, state, x, y, returns, image_p, depth, None if self.basic else colour, cams
        )
        if self.refine:
            encoded = enrich(grid, features, x, y, returns, ids, colour, image_p)
            logits, top, floor = self.forward(3, encoded[None])
        else:
            logits, top, floor = self.forward(1, features.tensor[None])
        v, u = features.indices
        posterior = probabilities(logits)[0][:, v, u].T
        single = Sample(
            y.astype(int) * grid.width + x,
            posterior,
            top[0, 0, v, u],
            floor[0, 0, v, u],
            returns,
            features.support,
            encoded[22:43, v, u].T.astype(np.float16) if self.temporal else None,
        )
        return single, image_p, depth[:, 0]


@dataclass(frozen=True)
class Sample:
    cells: np.ndarray
    probs: np.ndarray
    top: np.ndarray
    floor: np.ndarray
    returns: np.ndarray
    support: np.ndarray
    detail: np.ndarray | None = None
    appearance: np.ndarray | None = None


@dataclass(frozen=True)
class Estimate:
    cells: np.ndarray
    probs: np.ndarray
    mean: np.ndarray
    sigma: np.ndarray
    ceiling: np.ndarray
    ground: np.ndarray
    count: np.ndarray
    lower: np.ndarray

    def observation(self, grid):
        mask = np.zeros(grid.shape, bool)
        mask.flat[self.cells] = True

        def spread(values):
            layer = np.zeros(grid.shape, values.dtype)
            layer.flat[self.cells] = values
            return layer

        p = np.zeros((mask.size, len(Land)), np.float32)
        p[self.cells[:, None], IDS] = self.probs
        stats = Posterior(
            spread(self.mean), spread(self.sigma), spread(self.count), spread(self.lower)
        )
        return Observation(
            mask,
            spread(self.ground),
            spread(self.ceiling),
            p.reshape(*grid.shape, -1),
            posterior=stats,
        )


class History:
    """Each distinct timestamp contributes at most one sample per world cell.

    Frames are retained sparsely. Only current cells are written to the map.
    Cells leaving the footprint keep their last estimate in MapMemory.
    """

    def __init__(self, frames=5, max_age=6.0):
        if (
            type(frames) is not int
            or not 1 <= frames <= 64
            or not np.isfinite(max_age)
            or max_age <= 0
        ):
            raise ValueError("invalid frame window")
        self.frames = deque(maxlen=frames)
        self.max_age = max_age

    def add(self, time, sample):
        if not np.isfinite(time) or (self.frames and time <= self.frames[-1][0]):
            raise ValueError("timestamps must increase strictly")
        n = sample.cells.size
        if (
            sample.cells.ndim != 1
            or not np.issubdtype(sample.cells.dtype, np.integer)
            or sample.probs.shape != (n, len(IDS))
            or any(
                a.shape != (n,) for a in (sample.top, sample.floor, sample.returns, sample.support)
            )
            or (sample.detail is not None and sample.detail.shape != (n, 21))
            or (sample.appearance is not None and sample.appearance.shape != (n, 21))
        ):
            raise ValueError("invalid sample dimensions")
        if (sample.cells[1:] <= sample.cells[:-1]).any() or (sample.cells < 0).any():
            raise ValueError("one return per world cell in increasing order required")
        if (
            not all(np.isfinite(a).all() for a in vars(sample).values() if a is not None)
            or (sample.probs < 0).any()
            or not np.allclose(sample.probs.sum(1), 1, atol=0.0001)
        ):
            raise ValueError("invalid range or probability sample")
        while self.frames and time - self.frames[0][0] > self.max_age:
            self.frames.popleft()
        self.frames.append((time, sample))
        acc = np.zeros_like(sample.probs, dtype=float)
        weights = np.zeros(n)
        mean = np.zeros(n)
        scatter = np.zeros(n)
        floor = np.zeros(n)
        count = np.zeros(n, np.uint8)
        low, high = np.full(n, np.inf), np.full(n, -np.inf)
        for _, prev in self.frames:
            _, dst, src = np.intersect1d(
                sample.cells, prev.cells, assume_unique=True, return_indices=True
            )
            # Very oblique and untextured samples still carry range evidence.
            w = 0.2 + 0.8 * np.clip(prev.support[src], 0, 1)
            weights[dst] += w
            acc[dst] += w[:, None] * prev.probs[src]
            count[dst] += 1
            delta = prev.top[src] - mean[dst]
            mean[dst] += delta / count[dst]
            scatter[dst] += delta * (prev.top[src] - mean[dst])
            floor[dst] += prev.floor[src]
            low[dst] = np.minimum(low[dst], prev.returns[src])
            high[dst] = np.maximum(high[dst], prev.returns[src])
        p = acc / weights[:, None]
        # The noise model is a simulator contract, not a statistical guarantee
        # for real sensors. Inconsistent intervals keep the higher obstruction.
        sigma = np.sqrt((np.maximum(scatter, 0) + RANGE_ERROR**2 / 3) / count)
        consistent = high - low <= 2 * RANGE_ERROR
        # Project the mean onto the admissible range intersection. If the
        # specified bound holds this cannot increase absolute height error.
        mean = np.where(consistent, np.clip(mean, high - RANGE_ERROR, low + RANGE_ERROR), mean)
        certified = np.where(consistent, low, high) + RANGE_ERROR
        ceiling = np.maximum(certified, mean + sigma / np.sqrt(count))
        return Estimate(
            sample.cells,
            p,
            mean,
            sigma,
            ceiling,
            np.minimum(floor / count, mean),
            count,
            high - RANGE_ERROR,
        )

    @property
    def nbytes(self):
        return sum(a.nbytes for _, s in self.frames for a in vars(s).values() if a is not None)


class UrbanSensor:
    def __init__(self, scene, models, *, frames=5, seed=7, perturb=False):
        self.scene = scene
        self.models = models
        self.history = History(frames)
        self.seed = seed
        self.perturb = perturb
        self.last_frame = None
        self.latest = None
        self.single = None

    def __call__(self, state, time):
        rgb, depth, _, x, y, returns = capture(
            self.scene, state, self.seed + round(time * 1000), surround=self.models.surround
        )
        if self.perturb:
            rng = np.random.default_rng(self.seed + round(time * 1000) + 4932)
            rgb = np.clip(
                rgb * rng.uniform(0.75, 1.25, (len(rgb), 1, 1, 1)) + rng.normal(0, 6, rgb.shape),
                0,
                255,
            ).astype(np.uint8)
        self.single, p, estimated = self.models.infer(
            self.scene.grid, state, rgb, anchors(depth), x, y, returns
        )
        fused = self.history.add(time, self.single)
        self.latest = self.models.correct(self.scene.grid, state, fused, self.history)
        labels = p[:2].argmax(1)
        self.last_frame = (
            rgb[:2].astype(np.float32) / 255,
            np.where(labels == len(IDS), 0, estimated[:2]),
            np.append(IDS, np.uint8(Land.OTHER))[labels],
        )
        return self.latest.observation(self.scene.grid)
