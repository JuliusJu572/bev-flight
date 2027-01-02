"""Verify bounded graph reuse with the actual portable camera graph."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

ort = pytest.importorskip("onnxruntime")

ROOT = Path(__file__).resolve().parents[1]
GRAPH = ROOT / "examples/zurich/compact/view.onnx"


@pytest.fixture
def exercise(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    from graph_memory import GraphMemory

    o = ort.SessionOptions()
    o.intra_op_num_threads = o.inter_op_num_threads = 1
    session = ort.InferenceSession(str(GRAPH), o, providers=["CPUExecutionProvider"])
    x = np.random.default_rng(83).normal(size=session.get_inputs()[0].shape).astype(np.float32)
    reference = session.run(None, {"features": x})
    size = sum(v.nbytes for v in reference)
    return GraphMemory, session, x, reference, size


def test_held_output_cannot_be_mutated_by_a_later_flight(exercise):
    cls, session, x, ref, size = exercise
    memory = cls(size)
    cached = memory.session(session, GRAPH)
    first = cached.run(None, {"features": x})
    first[0].fill(0)
    hit = cached.run(None, {"features": x})
    for a, b in zip(hit, ref, strict=True):
        assert a.tobytes() == b.tobytes()
    hit[-1].fill(-1)
    assert cached.run(None, {"features": x})[-1].tobytes() == ref[-1].tobytes()
    assert (memory.hits, memory.calls, memory.peak) == (2, 3, size)
    # Even a single representable step forces a fresh forward pass.
    delta = x.copy()
    delta.flat[0] = np.nextafter(delta.flat[0], np.float32(np.inf))
    cached.run(None, {"features": delta})
    assert memory.hits == 2 and memory.used == size
    cached.run(None, {"features": x})
    assert memory.hits == 2 and memory.calls == 5
    memory.clear()
    assert not memory.used and not memory.data and memory.calls == 0


def test_small_capacity_session_and_output_selection_are_isolated(exercise):
    cls, session, x, ref, size = exercise
    memory = cls(size - 1)
    f = memory.session(session, GRAPH)
    for _ in range(2):
        f.run(None, {"features": x})
    assert not memory.hits and not memory.used
    memory = cls(size * 2)
    f, g = (memory.session(session, GRAPH) for _ in range(2))
    f.run(None, {"features": x})
    g.run(None, {"features": x})
    assert memory.calls == 2 and memory.hits == 0
    sample = g.run([session.get_outputs()[1].name], {"features": x})
    assert sample[0].tobytes() == ref[1].tobytes()
    assert memory.calls == 2
    with pytest.raises(ValueError):
        cls(-1)


def test_long_scans_retain_bounded_disk_entries_and_discard_them(exercise, tmp_path):
    cls, session, x, _, size = exercise
    cache = cls(size, disk=2 * size, folder=tmp_path)
    graph = cache.session(session, GRAPH)
    a, b, c, d = [np.ascontiguousarray(x + i) for i in range(4)]
    values = []
    for data in (a, b, c, d):
        values.append(graph.run(None, {"features": data}))
    assert (cache.hits, cache.used, cache.bytes_written) == (0, size, 2 * size)
    for k in (0, 1, 3, 0):
        y = graph.run(None, {"features": (a, b, c, d)[k]})
        for q, expected in zip(y, values[k], strict=True):
            assert q.dtype == expected.dtype and q.tobytes() == expected.tobytes()
            q.fill(-1)
    assert (cache.disk_reads, cache.hits) == (3, 4)
    storage = cache.stream
    storage.seek(0)
    storage.write(b"\x00" * 128)
    with pytest.raises(OSError, match="bad graph"):
        graph.run(None, {"features": a})
    cache.clear()
    assert storage.closed and not cache.slices and not list(tmp_path.iterdir())
    graph.run(None, {"features": a})
    assert cache.hits == 0 and cache.stream is None
