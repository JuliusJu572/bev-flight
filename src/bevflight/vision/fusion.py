"""Optional small, world-aligned semantic readout after the two sensor stages.

Predictions are keyed to a measured top surface. The same model can consume
a camera pair or a ring. The additional readout never edits the return,
the confidence interval on height, the horizon, or the set of known cells.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from ..zurich import cameras
from .urban_features import probabilities

SIDE = 80
CHANNELS = 64


def patch_statistics(raw, valid, *, native=False):
    """Pool one masked 5 × 5 patch per column. Inputs are uint8 and bool."""
    if (
        raw.ndim != 3
        or raw.shape[1:] != (25, 3)
        or valid.shape != raw.shape[:2]
        or raw.dtype != np.uint8
        or valid.dtype != bool
    ):
        raise ValueError("expected uint8 patches and boolean visibility masks")
    if native:
        from _bevflight_texture import patch_stats

        result = patch_stats(np.ascontiguousarray(raw), np.ascontiguousarray(valid))
        values = np.frombuffer(result, np.float32).reshape(len(raw), 10)
        return values[:, :3], values[:, 3:6], values[:, 6:9], values[:, 9]
    pixels = raw.astype(np.float32) / 255.0
    mask = valid[..., None].astype(np.float32)
    n = mask.sum(1).clip(1.0)
    avg = (pixels * mask).sum(1) / n
    std = np.sqrt(((pixels - avg[:, None]) ** 2 * mask).sum(1) / n)
    luminance = pixels.mean(2)
    span = np.where(valid, luminance, 0.0).max(1) - np.where(valid, luminance, 1.0).min(1)
    mean = avg.mean(1, keepdims=True)
    chroma = (avg - mean) / (0.06 + mean)
    fraction = (pixels - luminance[..., None]) / (0.06 + luminance[..., None])
    deviation = np.sqrt(((fraction - chroma[:, None]) ** 2 * mask).sum(1) / n)
    return avg, std, deviation, span


def appearance(grid, state, views, x, y, height, *, native=False):
    """Sample a measured 5 m square in the most front-facing camera.

    Acknowledged limitation: a single measured height is not a mesh. A
    roof-edge pixel can belong to a facade, especially at a shallow angle.
    Repeated observations supply contrast and variation features for this
    case. A projection is never interpretable as a new range measurement.
    """
    import cv2

    if (
        grid.cell != 5.0
        or views.shape not in ((2, 64, 96, 3), (5, 64, 96, 3))
        or views.dtype != np.uint8
    ):
        raise ValueError("5 m grid and uint8 96 x 64 RGB frames required")
    x, y, height = map(np.asarray, (x, y, height))
    if x.ndim != 1 or not (x.shape == y.shape == height.shape):
        raise ValueError("one height per observed cell required")
    xyz = np.column_stack((grid.x0 + x * 5.0, grid.y0 + y * 5.0, height))
    cams = cameras(state, len(views) == 5)
    # Prefer a central view over an extreme frame edge, even near a seam.
    opts = []
    for cam in cams:
        uv, d = cam.project(xyz)
        border = np.abs((uv - cam.centre) / cam.centre).max(axis=1)
        opts.append(np.where((d > 0.5) & (border < 1.03), 1.1 - border, 0.0))
    a = np.asarray(opts)
    winner = a.argmax(axis=0)
    present = a.max(axis=0) > 0
    u, v = np.mgrid[-2:3, -2:3]
    offsets = np.column_stack((u.ravel(), v.ravel(), np.zeros(25)))
    values = np.zeros((len(x), 21), np.float32)
    for c, cam in enumerate(cams):
        idx = np.flatnonzero(present & (winner == c))
        if not len(idx):
            continue
        uv, depth = cam.project(xyz[idx, None, :] + offsets[None])
        valid = (
            (depth > 0.5)
            & (uv[..., 0] >= 0.0)
            & (uv[..., 0] <= cam.width - 1)
            & (uv[..., 1] >= 0.0)
            & (uv[..., 1] <= cam.height - 1)
        )
        patches = cv2.remap(
            views[c],
            uv.astype(np.float32),
            None,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        avg, std, deviation, span = patch_statistics(patches, valid, native=native)
        chroma = (avg - avg.mean(1, keepdims=True)) / (0.06 + avg.mean(1, keepdims=True))
        rel = avg.mean(1) - views[c].mean() / 255.0
        f = np.column_stack(
            (
                avg * 3 - 1,
                std * 7,
                chroma * 5,
                (patches[:, 12].astype(np.float32) / 255.0) * 3 - 1,
                deviation * 8,
                span * 2,
                (avg[:, 1] - avg[:, 0]) / (avg[:, 1] + avg[:, 0] + 0.05) * 5,
                rel * 3,
                valid.mean(1),
                np.log1p(np.maximum(depth[:, 12], 0.0)) * 0.3,
                a[c, idx],
            )
        )
        values[idx] = np.where(valid.any(1)[:, None], np.clip(f, -4, 4), 0.0)
    return values.astype(np.float16)


def _relief(u, v, z):
    import cv2

    layer = np.zeros((SIDE, SIDE), np.float32)
    seen = np.zeros_like(layer)
    layer[v, u] = z
    seen[v, u] = 1.0
    lo = np.where(seen > 0.0, layer, 1e6)
    hi = np.where(seen > 0.0, layer, -1e6)
    parts = []
    for k in (3, 7, 13):
        kernel = np.ones((k, k), np.uint8)
        low = cv2.erode(lo, kernel)[v, u]
        high = cv2.dilate(hi, kernel)[v, u]
        density = cv2.boxFilter(seen, -1, (k, k), borderType=cv2.BORDER_CONSTANT)[v, u]
        parts.extend(((z - low) / 8.0, (high - z) / 8.0, density))
    return parts


def indices(grid, state, cells):
    # Centre 50 m ahead so that the entire 300 m x 200 m footprint
    # fits for arbitrary yaw (half diagonal < 181 m).
    x, y, _ = state.position
    ix, iy = grid.index(x + 50.0 * np.cos(state.yaw), y + 50.0 * np.sin(state.yaw))
    j, i = np.divmod(cells, grid.width)
    v, u = j - iy + SIDE // 2, i - ix + SIDE // 2
    if ((u < 0) | (v < 0) | (u >= SIDE) | (v >= SIDE)).any():
        raise ValueError("sample outside 200/100/100 m footprint")
    return v, u


def features(grid, state, estimate, history):
    """Join a moving sensor window by cell ID, never by array offset."""
    ids = estimate.cells
    current = history.frames[-1][1]
    if not np.array_equal(current.cells, ids):
        raise ValueError("estimate and last observation disagree")
    n = len(ids)
    pooled = np.zeros((n, 21), np.float32)
    mass = np.zeros((n, 1), np.float32)
    second = np.zeros((n, 3), np.float32)
    sem = np.zeros((n, 6), np.float32)
    for _, sample in history.frames:
        if sample.appearance is None:
            raise ValueError("missing projected camera features")
        if sample is current:
            dst = src = slice(None)
        else:
            _, dst, src = np.intersect1d(
                ids, sample.cells, assume_unique=True, return_indices=True
            )
        texture = sample.appearance[src].astype(np.float32)
        w = texture[:, 18:19] * (0.25 + texture[:, 20:21])
        mass[dst] += w
        pooled[dst] += w * texture
        second[dst] += w * texture[:, :3] ** 2
        sem[dst] += np.abs(estimate.probs[dst] - sample.probs[src])
    scale = mass.clip(0.01)
    pooled /= scale
    spread = np.sqrt(np.maximum(0.0, second / scale - pooled[:, :3] ** 2))
    v, u = indices(grid, state, ids)
    z = estimate.mean.astype(np.float32)
    texture = current.appearance
    data = np.column_stack(
        (
            np.ones(n, np.float32),
            estimate.probs,
            current.probs,
            sem / estimate.count[:, None],
            pooled,
            spread,
            texture[:, :3],
            texture[:, 18],
            *_relief(u, v, z),
            estimate.count / 5.0,
            mass[:, 0] / 5.0,
            estimate.sigma,
            (z - estimate.ground) / 20.0,
            current.returns - z,
            (state.position[2] - z) / 60.0,
            current.support,
            estimate.ceiling - z,
        )
    )
    if data.shape != (n, CHANNELS):
        raise ValueError("feature schema mismatch")
    return np.clip(data, -4, 4).astype(np.float32), (v, u)


class Fusion:
    """Wrap a frozen image/column pair. The ONNX head is the only addition."""

    def __init__(
        self,
        base,
        head: Path,
        *,
        trace_dir: Path | None = None,
        coreml=False,
        threads=1,
        fast_texture=False,
    ):
        import hashlib
        import json

        import onnxruntime as ort

        from .deployment import execution_providers

        if threads not in range(1, 9):
            raise ValueError("invalid inference thread count")
        head = Path(head)
        manifest = head.parent / "manifest.json"
        if manifest.is_file():
            rec = json.loads(manifest.read_text())["files"].get(head.name)
            if not rec or rec["sha256"] != hashlib.sha256(head.read_bytes()).hexdigest():
                raise ValueError("fusion weight mismatch")
        self.fast_texture = bool(fast_texture)
        if self.fast_texture:
            import importlib.util

            if importlib.util.find_spec("_bevflight_texture") is None:
                raise ModuleNotFoundError(
                    "install ./accelerators/rays before requesting --fast-texture"
                )
        self.base = base
        self.surround = base.surround
        self.device = base.device
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        if trace_dir is not None:
            opts.enable_profiling = True
            opts.profile_file_prefix = str(trace_dir / "fusion")
        self.head = ort.InferenceSession(str(head), opts, providers=execution_providers(coreml))
        if coreml and "CoreMLExecutionProvider" not in self.head.get_providers():
            raise RuntimeError("failed to initialize CoreML for the fusion stage")
        inputs, outputs = self.head.get_inputs(), self.head.get_outputs()
        if (
            len(inputs) != 1
            or inputs[0].shape != [1, CHANNELS, SIDE, SIDE]
            or inputs[0].name != "features"
            or inputs[0].type != "tensor(float)"
            or len(outputs) != 1
            or outputs[0].shape != [1, 6, SIDE, SIDE]
        ):
            raise ValueError("wrong fusion interface")

    def infer(self, grid, state, rgb, sparse, x, y, returns):
        s, image, metric = self.base.infer(grid, state, rgb, sparse, x, y, returns)
        raw = appearance(grid, state, rgb, x, y, returns, native=self.fast_texture)
        return replace(s, appearance=raw), image, metric

    def correct(self, grid, state, estimate, history):
        e = self.base.correct(grid, state, estimate, history)
        data, (v, u) = features(grid, state, e, history)
        inputs = np.zeros((1, CHANNELS, SIDE, SIDE), np.float32)
        inputs[0][:, v, u] = data.T
        (logits,) = self.head.run(None, {"features": inputs})
        p = probabilities(logits)[0][:, v, u].T
        if not np.isfinite(p).all():
            raise ValueError("nonfinite semantic forecast")
        return replace(e, probs=p)
