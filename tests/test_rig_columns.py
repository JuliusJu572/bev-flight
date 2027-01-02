"""Does the dual-view map protect unknown space, chronology and optical Z?"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PIL")
pytest.importorskip("cv2")

from bevflight.model import FlightState, Grid, Land
from bevflight.surface_flight import exact_word
from bevflight.vision.ground_pair import Box
from bevflight.vision.rig_columns import Window, observe
from bevflight.vision.rig_fusion import adjust, layer
from bevflight.vision.rig_pair import Packet, Prediction
from bevflight.vision.urban import Estimate


def situation():
    g = Grid(15, 15, 5.0, 2.5, 2.5)
    x = np.tile(np.arange(g.width), g.height)
    y = np.repeat(np.arange(g.height), g.width)
    surface = np.zeros(len(y), np.float32)
    s = FlightState((37.5, 37.5, 31.0), yaw=0.1, pitch=-0.081, roll=0.04)
    p = np.zeros((len(x), 6), np.float32)
    p[:, 3] = 0.9
    p[:, 0] = 0.1
    cols = Estimate(
        np.arange(len(x)),
        p,
        surface,
        surface + 0.3,
        surface + 0.8,
        surface,
        np.full(len(x), 3),
        surface - 0.8,
    )
    f = np.zeros((2, 7, 96, 96), np.float32)
    f[:, 3], f[:, 0] = 0.87, 0.13
    pred = Prediction(f, np.full((2, 96, 96), 30, np.float32), cols, (0, 1))
    rgb = np.zeros((2, 480, 480, 3), np.uint8)
    rgb[0, ..., 2] = 138
    rgb[1, ..., 1] = 142
    packet = Packet(rgb, np.full((2, 12, 12), 32, np.float32), x, y, surface)
    return g, s, pred, packet


def test_shift_equivariance_and_camera_isolation():
    g, s, pred, packet = situation()
    a = observe(g, s, packet, pred)
    shifted = replace(g, x0=g.x0 + 3738.0, y0=g.y0 - 1536.0)
    pose = replace(s, position=tuple(np.add(s.position, (3738.0, -1536.0, 0))))
    b = observe(shifted, pose, packet, pred)
    assert np.array_equal(a.appearance, b.appearance)
    assert np.allclose(a.probs, b.probs)
    assert np.count_nonzero(a.support) > 0
    for c in (0, 1):
        single = replace(pred, enabled=(c,))
        before = observe(g, s, packet, single)
        rgb = packet.rgb.copy()
        rgb[1 - c] = 255
        after = observe(g, s, replace(packet, rgb=rgb), single)
        assert np.array_equal(before.appearance, after.appearance)


def test_history_expires_and_does_not_turn_occlusion_into_free_space():
    g, s, pred, packet = situation()
    h = Window()
    first, indices = h.sample(g, s, 0, packet, pred)
    for t in range(1, 6):
        rgb = np.full_like(packet.rgb, t * 15)
        h.sample(g, s, t, replace(packet, rgb=rgb), pred)
    assert len(h.frames) == 5 and h.frames[0][0] == 1
    with pytest.raises(ValueError):
        h.sample(g, s, 5, packet, pred)
    restarted, idx = h.sample(g, s, 12, packet, pred)
    assert len(h.frames) == 1 and np.array_equal(idx, indices)
    assert np.array_equal(restarted, first)
    mask = packet.x % 2 == 0
    expected = replace(pred, columns=Estimate(*(v[mask] for v in vars(pred.columns).values())))
    current = replace(packet, x=packet.x[mask], y=packet.y[mask], returns=packet.returns[mask])
    out, indices = h.sample(g, s, 13, current, expected)
    assert len(out) == mask.sum() == len(indices[0])
    with pytest.raises(ValueError):
        h.sample(g, s, 14, current, pred)
    with pytest.raises(ValueError):
        Window(0)


def test_ground_correction_obeys_visibility_slope_and_substrate():
    g, pose, pred, _ = situation()
    columns = layer(g, pred.columns)
    origin = np.array(pose.position)
    p = pred.probability[0, :, :1, :5].copy()
    d = np.full((1, 5), 29.0, np.float32)
    z = np.full_like(d, 31.0)
    z[0, 1] = 12.0
    p[:, 0, 2] = 0
    p[1, 0, 2] = 1
    rays = np.zeros((1, 5, 3))
    rays[..., 2] = -1
    rays[0, 3] = [1, 0, -0.1]
    rays[0, 4] = [3, 0, -1]
    out, adjusted, selected = adjust(g, origin, rays, p, d, np.full_like(d, 1.0), z, columns)
    assert selected.tolist() == [[True, False, False, False, False]]
    assert 29.0 < adjusted[0, 0] < 31.0
    assert np.array_equal(adjusted[0, 1:], d[0, 1:])
    assert np.allclose(out.sum(0), 1)
    assert np.allclose(out[:, 0, 4], p[:, 0, 4])
    # A wall or a single local hit is not a horizontal water plane.
    for scenario in ("wall", "once"):
        table = columns.copy()
        if scenario == "wall":
            table[:, 1] = table[:, 3]
            table[:, 3] = 0
        else:
            table[:, 8] = 1
        _, fixed, mask = adjust(g, origin, rays, p, d, np.full_like(d, 1.0), z, table)
        assert not mask.any() and np.array_equal(fixed, d)


def test_exact_detector_noun_filters_synonyms_without_reordering():
    row = [
        Box(w, Land.WATER, 0.31, (12.0, 7.0, 31.0, 18.0))
        for w in ("river", "water", "lake", "swimming pool")
    ]
    packet = SimpleNamespace(rgb=object())

    def stream(rgb):
        assert rgb is packet.rgb
        return (row, [])

    detect = exact_word(stream, "pool")
    front, down = detect(packet.rgb)
    assert [b.word for b in front] == [b.word for b in row]
    assert [b.kind for b in front] == [Land.OTHER] * 3 + [Land.WATER]
    assert front[-1] is row[-1] and not down
    assert all(b.kind == Land.WATER for b in row)
