"""Column-wise temporal deltas for the browser's measured BEV snapshots.

Keep exactly the existing viewer precision (uint8 probabilities and decimetres
for the surface). This transform operates on the already exported records,
never on the inputs to flight or scoring. The matching decoder is in maps.js.
"""

from __future__ import annotations

import base64
import zlib

import numpy as np


def _indices(bounds):
    bounds = np.asarray(bounds, dtype=np.int64).reshape(-1, 2)
    lengths = bounds[:, 1] - bounds[:, 0] + 1
    if np.any(lengths < 1) or np.any(bounds[1:, 0] <= bounds[:-1, 1]):
        raise ValueError("expected sorted disjoint visible runs")
    offset = np.cumsum(lengths) - lengths
    return np.arange(lengths.sum()) + np.repeat(bounds[:, 0] - offset, lengths)


def _dm(values):
    scaled = np.rint(values * 10)
    if (
        np.min(scaled, initial=0) < -32768
        or np.max(scaled, initial=0) > 32767
        or not np.allclose(scaled / 10, values, rtol=0, atol=1e-8)
    ):
        raise ValueError("surface is outside signed decimetre range")
    return scaled.astype(np.int16)


def _delta(ids):
    return (
        np.diff(np.asarray(ids, dtype=np.int64), prepend=0).astype("<i4").view("u1").reshape(-1, 4)
    )


def _as_bytes(a):
    return (
        a.astype("<i2").view("u1").reshape(len(a), -1)
        if len(a)
        else np.empty((0, a.shape[1] * 2), np.uint8)
    )


def pack_maps(run):
    """Return a shallow copy. The original can still feed other viewers."""
    frames = run["maps"]
    if not frames or any(not f["evidence"] or not f["band"] for f in frames):
        return run
    length = run["grid"]["width"] * run["grid"]["height"]
    cells = np.zeros((length, 12), np.uint8)
    floors = np.zeros((length, 2), np.int16)
    heights = np.zeros(length, np.int16)
    # The previous class and local terrain are useful predictors. They never
    # leave this run, and the encoder does not consult the simulator's truth.
    labels = np.zeros(length, np.uint8)
    used = np.zeros(length, bool)
    slot = np.zeros(256, np.uint8)
    slot[[0, 4, 3, 2, 1, 8]] = np.arange(6)
    streams = [[] for _ in range(5)]
    maps = []
    for frame in frames:
        row = dict(frame)
        visible = row.pop("visible")
        ids = _indices(visible)
        values = np.frombuffer(base64.b64decode(row.pop("evidence")), np.uint8).reshape(-1, 11)
        band = np.frombuffer(base64.b64decode(row.pop("band")), np.uint8)
        obs = np.column_stack((values, band))
        changes = np.asarray(row.pop("update"), float).reshape(-1, 5)
        u = changes[:, 0].astype(np.int64)
        removed = row.pop("remove")
        above = np.asarray(row.pop("air"), float).reshape(-1, 2)
        a = above[:, 0].astype(np.int64)
        if len(obs) != len(ids) or len(np.unique(u)) != len(u) or len(np.unique(a)) != len(a):
            raise ValueError("invalid snapshot shape or repeated delta")
        z = _dm(changes[:, 1:3])
        clearance = _dm(above[:, 1])
        streams[0].append(_delta(visible))
        streams[1].append(_delta(removed))
        # For new cells predict ground from the last transmitted cell in
        # this frame (zero for the first), then obstacle height above ground.
        # All integer differences wrap, so even a poor predictor is lossless.
        fresh = ~used[u]
        used[u] = True
        dz = z - floors[u]
        if len(z):
            before = np.roll(z[:, 0], 1)
            before[0] = 0
            dz[fresh, 0] = z[fresh, 0] - before[fresh]
            dz[fresh, 1] = z[fresh, 1] - z[fresh, 0]
        kinds = changes[:, 3].astype(np.uint8)
        streams[2].append(
            np.column_stack(
                (_delta(u), _as_bytes(dz), kinds - labels[u], changes[:, 4].astype(np.uint8))
            )
        )
        streams[3].append(
            np.column_stack((_delta(a), _as_bytes((clearance - heights[a])[:, None])))
        )
        floors[u] = z
        labels[u] = kinds

        # Keep all six rounded probabilities. The dominant component is
        # predictable from the others and a residual around their sum of 255.
        prev = cells[ids]
        diff = obs - prev
        diff[np.arange(len(ids)), slot[labels[ids]]] = diff[:, 0]
        diff[:, 0] = obs[:, :6].sum(axis=1, dtype=np.uint8) + np.uint8(1)
        # Counts tend to increase to five. Measurement means stay close to
        # the upper envelope. Preserve every outlier and every missing vote.
        diff[:, 9] = obs[:, 9] - np.minimum(prev[:, 9] + 1, 5)
        shift = (
            obs[:, 6].astype(np.int16) + (obs[:, 7].astype(np.int16) << 8) - 1000 - floors[ids, 1]
        )
        diff[:, 6] = shift & 255
        diff[:, 7] = (shift >> 8) + (diff[:, 6] >> 7)
        streams[4].append(diff)
        heights[a] = clearance
        cells[ids] = obs
        row["sizes"] = [len(visible), len(removed), len(u), len(a), len(ids)]
        maps.append(row)
    # Column order keeps equal-byte runs together even for large footprints.
    codec = zlib.compressobj(6)
    chunks = []
    for index, batches in enumerate(streams):
        columns = np.vstack(batches).T
        for hi in {2: (5, 7), 3: (5,)}.get(index, ()):
            # Cancel sign extension in the high byte of small height changes.
            columns[hi] += columns[hi - 1] >> 7
        for column in columns:
            chunks.append(codec.compress(column.tobytes()))
    chunks.append(codec.flush())
    return dict(
        run,
        maps=maps,
        map_transform=2,
        map_columns=base64.b64encode(b"".join(chunks)).decode("ascii"),
    )


def _pack_deltas(a):
    x = np.diff(a, axis=0, prepend=np.zeros_like(a[:1]))
    return x.view(np.uint8).reshape(len(x), -1).T.tobytes()


def _parse_deltas(raw, dtype, cols):
    n = np.dtype(dtype).itemsize * cols
    a = np.frombuffer(raw, np.uint8).reshape(n, -1).T.copy().view(dtype)
    return np.cumsum(a, axis=0, dtype=dtype)


def pack_layers(run):
    """Reversible transport for the viewer’s decimal telemetry and terrain.

    Every control row and every truth cell is retained. If a custom export
    uses other precision or dimensions, keep the JSON representation.
    """
    if "layers" in run or not {"grid", "truth", "ticks", "dynamics"} <= run.keys():
        return run
    terrain = run["truth"]
    n = run["grid"]["width"] * run["grid"]["height"]
    steps = len(run["ticks"])
    fields = ("ground", "top", "cost", "labels")
    if (
        not 0 < steps <= 1000000
        or not 0 < n <= 4000000
        or len(run["dynamics"]) != steps
        or any(len(terrain.get(k, ())) != n for k in fields)
        or any(len(r) != 19 for r in run["ticks"])
        or any(len(r) != 10 for r in run["dynamics"])
    ):
        return run
    truth = np.column_stack([terrain[k] for k in fields])
    if truth.shape != (n, 4) or not np.isfinite(truth).all():
        return run
    unit = np.array([10.0, 10.0, 100.0, 1.0])
    fixed = np.rint(truth * unit)
    if np.abs(fixed).max() > 32767 or not np.array_equal(fixed / unit, truth):
        return run
    rows = np.column_stack((np.asarray(run["ticks"], float), np.asarray(run["dynamics"], float)))
    if rows.shape != (steps, 29):
        return run
    mask = np.isnan(rows)
    rows[mask] = 0.0
    scaled = np.rint(rows * 10000)
    if np.abs(scaled).max() > 2147483647 or not np.array_equal(scaled / 10000, rows):
        return run
    scaled[mask] = -2147483648
    fixed = fixed.astype("<i2")
    fixed[:, 1] -= fixed[:, 0]
    raw = _pack_deltas(fixed) + _pack_deltas(scaled.astype("<i4"))
    payload = base64.b64encode(zlib.compress(raw, 6)).decode("ascii")
    keep = {k: v for k, v in terrain.items() if k not in ("ground", "top", "labels", "cost")}
    out = {k: v for k, v in run.items() if k not in ("dynamics", "ticks")}
    return dict(out, truth=keep, layers=dict(rows=steps, z=payload))


def restore_layers(run):
    """Independent reader for audits and non-browser applications."""
    if "layers" not in run:
        return run
    out = run.copy()
    block = out.pop("layers")
    n = out["grid"]["width"] * out["grid"]["height"]
    m = block["rows"]
    if not 0 < m <= 1000000 or not 0 < n <= 4000000:
        raise ValueError("unexpected terrain or telemetry length")
    size = 8 * n + 116 * m
    reader = zlib.decompressobj()
    raw = reader.decompress(base64.b64decode(block["z"], validate=True), size + 1)
    if len(raw) != size or not reader.eof or reader.unused_data:
        raise ValueError("unexpected terrain or telemetry length")
    state = _parse_deltas(raw[: 8 * n], "<i2", 4)
    state[:, 1] += state[:, 0]
    out["truth"] = dict(
        out["truth"],
        ground=(state[:, 0] / 10.0).tolist(),
        top=(state[:, 1] / 10.0).tolist(),
        cost=(state[:, 2] / 100.0).tolist(),
        labels=state[:, 3].tolist(),
    )
    scaled = _parse_deltas(raw[8 * n :], "<i4", 29)
    ticks = (scaled / 10000.0).astype(object)
    ticks[scaled == -2147483648] = None
    out["ticks"] = ticks[:, :19].tolist()
    out["dynamics"] = ticks[:, 19:].tolist()
    return out
