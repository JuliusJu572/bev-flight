"""The optional stored prior must retain probability and observation support."""

import hashlib
import json

import numpy as np
import pytest

from bevflight.model import Land
from bevflight.vision.alignment import FORMAT, NAMES, AlignedMap, pack_typed, unpack_typed
from bevflight.zurich import IDS


def gallery():
    gen = np.random.default_rng(740)
    seen = gen.random((200, 200)) > 0.047
    broad = gen.dirichlet([0.2, 1, 0.05, 0.1, 0.3, 1], size=seen.shape).astype(np.float32)
    part = broad[:, :, 3:4] * gen.dirichlet([0.3, 0.1, 0.2], size=seen.shape)
    return broad, part, seen


def test_unknown_observed_and_rare_subtype_roundtrip():
    p, t, seen = gallery()
    raw = pack_typed(p, t, seen)
    assert raw.nbytes == 320000
    assert np.all(raw[seen, :6].sum(-1) == 255)
    assert np.all(raw[seen, 6:].sum(-1) <= raw[seen, 3])
    main, types, again = unpack_typed(raw)
    assert np.array_equal(again, seen)
    np.testing.assert_allclose(main[~seen], 1.0 / 6)
    assert np.all(types[~seen] == 0)
    np.testing.assert_allclose(main[seen, 3], types[seen].sum(1), atol=1e-7)
    assert np.abs(main[seen] - p[seen]).max() < 1 / 255
    assert np.abs(types[seen] - t[seen]).max() < 2 / 255
    np.testing.assert_array_equal(
        pack_typed(
            main * seen[..., None] + (~seen)[..., None] / 6, types + (~seen)[..., None] / 18, again
        ),
        raw,
    )


def test_each_independent_map_is_verified_before_reading(tmp_path):
    p, t, seen = gallery()
    data = pack_typed(p, t, seen)
    path = tmp_path / "2678-1250.npz"
    np.savez_compressed(path, data=data)
    index = dict(
        format=FORMAT,
        class_ids=IDS.tolist(),
        subtypes=NAMES,
        mode="joint",
        tiles={path.stem: dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest())},
    )
    (tmp_path / "tiles.json").write_text(json.dumps(index))
    source = AlignedMap(tmp_path)
    box = (215, 540, 380, 660)
    crop = np.s_[108:132, 43:76]
    expected, typed, _ = unpack_typed(data)
    np.testing.assert_array_equal(
        source.probability(path.stem, box, Land.WATER), expected[crop][..., 3]
    )
    np.testing.assert_array_equal(source.typed(path.stem, box, "lake"), typed[crop][..., 1])
    with pytest.raises(ValueError):
        source.typed(path.stem, (214, 540, 380, 660), "pool")
    with pytest.raises(ValueError):
        source.read("../2678-1250")
    path.write_bytes(path.read_bytes() + b"modified")
    with pytest.raises(ValueError):
        source.read(path.stem)


def test_invalid_subtype_and_partial_unknowns_are_rejected():
    p, t, seen = gallery()
    with pytest.raises(ValueError):
        pack_typed(p, t * 1.5, seen)
    raw = pack_typed(p, t, seen)
    raw[1, 1] = [42, 42, 42, 42, 42, 42, 1, 0]
    with pytest.raises(ValueError):
        unpack_typed(raw)
    raw[1, 1] = [51, 51, 51, 0, 51, 51, 1, 1]
    with pytest.raises(ValueError):
        unpack_typed(raw)


def test_exact_ties_and_zero_water_remain_deterministic():
    main = np.array([[[1 / 6] * 6, [1, 0, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0]]])
    typed = np.array([[[1 / 18] * 3, [0, 0, 0], [1 / 3] * 3]])
    raw = pack_typed(main, typed, np.ones((1, 3), bool))
    assert raw[0, 0, :6].tolist() == [43, 43, 43, 42, 42, 42]
    assert raw[0, 1, 6:].tolist() == [0, 0]
    assert raw[0, 2, 6:].tolist() == [85, 85]
