"""Bounded, per-launch ONNX reuse for matched *offline* experiments.

The key includes every named input (shape, dtype, bytes) and the model
fingerprint. Only an unmodified CPU session with all outputs is eligible.
Never key on time, task, camera name, tile, predicted class or controls.
This module isn't in the installed package and is never used for timing
deployment. It holds only numeric outputs from trusted local files.
"""

from __future__ import annotations

import hashlib
import os
import platform
from collections import OrderedDict
from contextlib import ExitStack, contextmanager
from tempfile import TemporaryFile

import numpy as np
from reflight_cache import feed_hash


@contextmanager
def private_spill(folder):
    with TemporaryFile(dir=folder, buffering=0) as store:
        yield store


class GraphMemory:
    def __init__(self, capacity, *, disk=0, folder=None):
        if capacity < 0 or disk < 0:
            raise ValueError("expected a nonnegative byte budget")
        self.capacity = capacity
        self.budget = disk
        self.directory = folder
        self.stack = ExitStack()
        self.stream = None
        self.serial = 0
        self.clear()

    def close(self):
        if self.stream is not None:
            self.stack.close()
            self.stream = None
        self.slices = {}
        self.disk_reads = self.bytes_written = 0

    def clear(self):
        self.close()
        self.data = OrderedDict()
        self.used = self.peak = self.hits = self.calls = 0

    def spill(self, key, size, values):
        """Keep an evicted exact CPU result at most once until this launch ends.

        The strictly bounded file has no external name or deserialiser.
        Shapes and dtype live in RAM. Truncation and bit errors are fatal.
        Do not promote hits, which would expel the end of a long sequence.
        """
        if not size or self.bytes_written + size > self.budget or key in self.slices:
            return
        if self.stream is None:
            self.stream = self.stack.enter_context(private_spill(self.directory))
        raw = b"".join(x.tobytes(order="C") for x in values)
        start = self.bytes_written
        if len(raw) != size or self.stream.write(raw) != size:
            raise OSError("short graph spill")
        self.slices[key] = (
            start,
            size,
            hashlib.sha256(raw).digest(),
            [(x.dtype, x.shape, x.nbytes) for x in values],
        )
        self.bytes_written += size

    def recall(self, key):
        if key not in self.slices:
            return None
        start, size, stamp, layout = self.slices[key]
        if hasattr(os, "pread"):
            raw = os.pread(self.stream.fileno(), size, start)
        else:
            self.stream.seek(start)
            raw = self.stream.read(size)
            self.stream.seek(self.bytes_written)
        if len(raw) != size or hashlib.sha256(raw).digest() != stamp:
            raise OSError("bad graph spill")
        cursor = 0
        result = []
        for dtype, shape, n in layout:
            part = memoryview(raw)[cursor : cursor + n]
            result.append(np.frombuffer(part, dtype=dtype).reshape(shape).copy())
            cursor += n
        self.hits += 1
        self.disk_reads += 1
        return result

    def lookup(self, key):
        self.calls += 1
        if self.capacity == 0 or key not in self.data:
            return self.recall(key)
        self.data.move_to_end(key)
        self.hits += 1
        return [v.copy() for v in self.data[key][1]]

    def keep(self, key, outputs):
        if any(v.dtype.hasobject for v in outputs):
            raise ValueError("non-numeric output")
        size = sum(v.nbytes for v in outputs)
        if not size or size > self.capacity:
            return
        if key in self.data:
            self.used -= self.data.pop(key)[0]
        while self.used + size > self.capacity:
            old_key, (amount, arrays) = self.data.popitem(last=False)
            self.spill(old_key, amount, arrays)
            self.used -= amount
        self.data[key] = size, tuple(v.copy() for v in outputs)
        self.used += size
        self.peak = max(self.peak, self.used)

    def session(self, ort_session, graph):
        return CPUForward(ort_session, graph, self)


class CPUForward:
    def __init__(self, session, graph, memory):
        import onnxruntime as ort

        if session.get_providers() != ["CPUExecutionProvider"]:
            raise ValueError("cache restricted to CPU graph comparisons")
        self.session = session
        self.memory = memory
        self.base = hashlib.sha256(graph.read_bytes())
        # The instance salt prevents sharing between sessions with different
        # CPU optimization options, even if the files are byte-identical.
        memory.serial += 1
        self.base.update(
            repr(
                (ort.__version__, ort.get_build_info(), platform.machine(), memory.serial)
            ).encode()
        )

    def get_inputs(self):
        return self.session.get_inputs()

    def run(self, outputs, data):
        if outputs is not None or not self.memory.capacity:
            return self.session.run(outputs, data)
        key = feed_hash(self.base, data).digest()
        memo = self.memory.lookup(key)
        if memo is not None:
            return memo
        value = self.session.run(None, data)
        self.memory.keep(key, value)
        return value
