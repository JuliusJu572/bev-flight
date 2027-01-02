"""A cached benchmark score is invalid if even one depth value changes."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnxruntime")
from bevflight.vision.pixel_head import Residual

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("reflight_cache", ROOT / "tools/reflight_cache.py")
cache = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cache)


@pytest.mark.parametrize("part", ["names-targeted/names", "square-pupil/head"])
def test_repeat_offline_only_after_exact_input_match(tmp_path, part):
    path = ROOT / "examples/zurich/paired" / (part + ".onnx")
    sess = Residual(path).sess
    reuse = cache.Reuse(tmp_path, path, sess)
    rng = np.random.default_rng(2202341)
    data = {
        "features": rng.random((2, 44, 96, 96), dtype=np.float32),
        "rgb": rng.random((2, 3, 480, 480), dtype=np.float32),
    }
    reference = sess.run(None, data)
    for values in (reuse.run(None, data), reuse.run(None, dict(reversed(list(data.items()))))):
        for item, result in zip(reference, values, strict=True):
            np.testing.assert_array_equal(item, result)
    assert (reuse.hits, reuse.runs) == (1, 1)
    data["features"][0, 0, 0, 0] = np.nextafter(data["features"][0, 0, 0, 0], np.float32(1))
    reuse.run(None, data)
    assert (reuse.hits, reuse.runs) == (1, 2)
    data["rgb"][0, 1, 1, 1] += 0.01
    reuse.run(None, data)
    assert (reuse.hits, reuse.runs) == (1, 3)
    assert len(list(tmp_path.rglob("*.npz"))) == 3
    for path in tmp_path.rglob("*.npz"):
        with np.load(path, allow_pickle=False) as old:
            entries = dict(old)
        entries[reuse.names[0]].flat[1] += 1
        np.savez(path, **entries)
    with pytest.raises(ValueError, match="cache body"):
        reuse.run(None, data)
