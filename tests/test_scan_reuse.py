"""Guard semantic, depth, range and temporal invariants of the fused scan path."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PIL")
from bevflight.vision.compact_scan import compact_ids
from bevflight.vision.deployment import Pack
from bevflight.vision.fusion import Fusion
from bevflight.vision.urban import History
from bevflight.vision.urban_features import anchors
from bevflight.zurich import HELD, capture, load_tile, pose

ROOT = Path(__file__).resolve().parents[1] / "examples/zurich"


def test_compact_ids_no_wrapping():
    cells = np.array([0, 9, 150_000, 159_999])
    result = compact_ids(160_000, cells, np.array([9, -1, 0, 159_999, 150_000, 9]))
    np.testing.assert_array_equal(result, [1, -1, 0, 3, 2, 1])
    for bad in ([-2], [160_000], [1]):
        with pytest.raises(ValueError):
            compact_ids(160_000, cells, np.array(bad))
    with pytest.raises(ValueError):
        compact_ids(16, np.array([0, 3, 3]), np.array([0, 3]))
    with pytest.raises(ValueError):
        compact_ids(16, np.array([1, 0, 3]), np.array([0, 3]))


@pytest.mark.parametrize("precision", ["fp32", "fp8fit"])
def test_same_logits_depth_heights_and_history(precision):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("cv2")
    scene = load_tile(ROOT, HELD[1])
    model = Pack(ROOT / "deploy" / ("portable-" + precision + "-r1"), "portable")
    chain = Fusion(model, ROOT / "fusion" / (precision + ".onnx"))
    import importlib.util

    has_native = importlib.util.find_spec("_bevflight_texture") is not None
    histories = History(), History(), History()
    for t, state in enumerate(pose(scene, np.random.default_rng(71811), frames=3)):
        rgb, depth, _, x, y, returns = capture(scene, state, 8488 + t, surround=True)

        def run(reuse, h, t=t, state=state, rgb=rgb, depth=depth, x=x, y=y, returns=returns):
            model.reuse_scan = reuse
            s, p, d = chain.infer(scene.grid, state, rgb, anchors(depth), x, y, returns)
            f = chain.correct(scene.grid, state, h.add(t, s), h)
            return (
                p,
                d,
                model.last_image,
                model.last_fraction,
                *vars(s).values(),
                *vars(f).values(),
            )

        before = run(False, histories[0])
        after = run(True, histories[1])
        for a, b in zip(before, after, strict=True):
            np.testing.assert_array_equal(a, b)
        if has_native:
            chain.fast_texture = True
            native = run(True, histories[2])
            chain.fast_texture = False
            for a, b in zip(before, native, strict=True):
                np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("validity", [0.0, 0.11, 0.51, 0.99, 1.0])
def test_native_texture_agrees_at_edges_and_masked_cells(validity):
    pytest.importorskip("_bevflight_texture")
    from bevflight.vision.fusion import patch_statistics

    rng = np.random.default_rng(1257)
    views = rng.integers(0, 256, (513, 25, 3), dtype=np.uint8)
    views[0] = 255
    views[1] = 0
    views[2, :, 0] = 0
    mask = rng.random((len(views), 25)) < validity
    for interval in (slice(None), slice(None, None, -2)):
        a = patch_statistics(views[interval], mask[interval])
        b = patch_statistics(views[interval], mask[interval], native=True)
        for plain, fast in zip(a, b, strict=True):
            np.testing.assert_array_equal(plain, fast)


def test_native_texture_rejects_invalid_storage():
    lib = pytest.importorskip("_bevflight_texture")
    for p, m in [
        (bytes(74), bytes(25)),
        (bytes(75), bytes(24)),
        (bytes(76), bytes(25)),
        (bytes(75), bytes(26)),
        (np.zeros(75, np.uint16), bytes(50)),
    ]:
        with pytest.raises(ValueError):
            lib.patch_stats(p, m)
    assert lib.patch_stats(b"", b"") == b""
