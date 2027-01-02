"""Sensor, probability, safety and leakage boundaries for the Zürich pipeline."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bevflight.exploration import Detection, Search
from bevflight.mapping import Observation, WorldMap
from bevflight.memory import MapMemory
from bevflight.mission import Mission, Rule
from bevflight.model import FlightState, Grid, Land
from bevflight.navigation import Policy
from bevflight.simulation import pack_evidence

pytest.importorskip("PIL")
from bevflight.vision.urban import History, Networks, Sample, UrbanSensor
from bevflight.vision.urban_features import anchors
from bevflight.zurich import BLIND, HELD, IDS, MORE, TRAIN, capture, load_tile, pose
from bevflight.zurich_flights import scenario

ROOT = Path(__file__).resolve().parents[1] / "examples" / "zurich"


def sample(ids=(0, 1), z=10.0, support=1.0, label=1):
    n = len(ids)
    a = np.full(n, z, dtype=float)
    return Sample(
        np.array(ids, int),
        np.eye(6)[np.full(n, label)],
        a,
        np.minimum(a, 2.0),
        a.copy(),
        np.full(n, support),
    )


def test_nonconsecutive_world_ids_and_finite_window():
    h = History(5)
    h.add(0, sample((0, 3), 9.6, 0, 1))
    s = h.add(1, sample((2, 3), 10.4, 1, 3))
    assert s.count.tolist() == [1, 2]
    assert s.probs[1, 1] == pytest.approx(1 / 6)
    assert s.probs[1, 3] == pytest.approx(5 / 6)
    assert s.mean[1] == pytest.approx(10)
    assert (s.ceiling >= 10).all()
    for i in range(2, 6):
        s = h.add(i, sample((2, 3), 10.0, 1, 3))
    assert s.count.tolist() == [5, 5]
    assert s.probs[1, 1] == 0
    assert s.sigma[1] < 0.35
    assert h.add(15, sample()).count.tolist() == [1, 1]


def test_bad_frames_do_not_evict_good_evidence():
    h = History(2)
    h.add(1, sample())
    for invalid in [
        sample((1, 1)),
        sample((2, 0)),
        sample(z=np.nan),
        replace(sample(), probs=np.ones((2, 6))),
        replace(sample(), floor=np.zeros(3)),
    ]:
        with pytest.raises(ValueError):
            h.add(2, invalid)
    with pytest.raises(ValueError):
        h.add(1, sample())
    assert h.add(2, sample()).count.tolist() == [2, 2]


def test_known_static_bound_survives_window_and_conflict():
    grid = Grid(2, 1)
    m = WorldMap(grid)
    h = History(2)
    for t, z in enumerate([9.3, 10.1, 10.7, 10.5]):
        s = h.add(t, sample(z=z))
        m.update(s.observation(grid), t)
        assert np.all(m.top >= 10.0) and np.all(m.top <= 10.751)
    assert m.count.tolist() == [[2, 2]]
    assert np.all(m.top <= 10.051)
    # Disjoint intervals indicate a bad bound. Retain the higher obstruction.
    s = h.add(4, sample(z=26))
    m.update(s.observation(grid), 4)
    assert np.all(m.top >= 26.75)
    assert np.all(m.mean <= m.top)


def test_probability_and_height_record_corresponds_to_visible_cells():
    grid = Grid(4, 3)
    h = History(5)
    m = WorldMap(grid)
    h.add(1, sample((2, 9), z=10.0, label=3))
    s = h.add(2, sample((2, 6, 9), z=10.4, label=1))
    m.update(s.observation(grid), 2)
    mission = Mission((Rule(Land.BUILDING, "avoid", 2.0, 10.0),))
    packed = pack_evidence(m, SimpleNamespace(mission=mission))
    data = np.frombuffer(packed, np.uint8).reshape(-1, 11)
    np.testing.assert_array_equal(data[:, 9], s.count)
    np.testing.assert_allclose(data[:, :6] / 255, s.probs, atol=1 / 255)
    assert data[1, 10] == 64
    z = (data[:, 6] + 256.0 * data[:, 7]) / 10 - 100
    np.testing.assert_allclose(z, s.mean, atol=0.051)
    assert np.array_equal(np.flatnonzero(m.visible), s.cells)


def test_admissible_interval_with_asymmetric_samples():
    h = History(5)
    for t, z in enumerate((9.27, 10.7, 10.7, 10.7, 10.7)):
        s = h.add(t, sample(z=z))
    assert np.all(s.mean <= 10.021) and np.all(s.mean >= 9.949)
    assert np.all(s.ceiling >= 10.0)


def test_cost_is_continuous_at_label_flip_and_exclusion_is_independent():
    g = Grid(5, 1)
    avoid = Rule(Land.BUILDING, "avoid", 2.0, 10.0)
    follow = Rule(Land.WATER, "follow", 3.0, 10.0)
    evidence = np.zeros(g.shape)
    evidence[0, 0] = 0.49
    a = avoid.probability_cost(evidence, g.cell)
    assert a[0, 0] == pytest.approx(0.98)
    assert a[0, 1] == pytest.approx(0.98 * np.exp(-2.5 / 10))
    assert np.all(np.diff(a) < 0)
    assert np.all(np.diff(follow.probability_cost(evidence, g.cell)) > 0)
    b = avoid.probability_cost(evidence * (0.51 / 0.49), g.cell)
    assert b[0, 0] - a[0, 0] == pytest.approx(0.04, abs=1.0e-6)
    plan = Mission((avoid,), roof_cells=(3,))
    labels = np.zeros(g.shape, int)
    probs = np.zeros((*g.shape, len(Land)), float)
    field = plan.field(
        g, labels, labels.astype(bool), probs=probs, probabilistic=True, cost_only=True
    )
    assert field.blocked[0, 3] and field.cost[0, 3] == pytest.approx(2.0)
    assert not field.blocked[0, 0]


def test_coarse_mask_retains_roof_votes_not_softmax_tails():
    g = Grid(8, 4)
    w = WorldMap(g)
    values = np.zeros((*g.shape, len(Land)))
    values[:, :, Land.OTHER] = 0.999
    values[:, :, Land.BUILDING] = 0.001
    values[1, 6, [Land.OTHER, Land.BUILDING]] = [0.02, 0.98]
    visible = np.ones(g.shape, bool)
    visible[0, 0] = False
    w.update(Observation(visible, np.zeros(g.shape), np.ones(g.shape), values), 0)
    memory = MapMemory(g, keep=1.0)
    for _ in range(3):
        memory.store(w, (1000.0, 1000.0, 20.0))
        w = memory.snapshot()
    assert not w.known[0, 0] and w.approx[1, 1]
    rule = Mission((Rule(Land.BUILDING, "exclude", 2.0, 5.0),))
    field = rule.field(
        g, w.labels, w.known, probs=w.probs, approx=w.approx, class_bits=w.class_bits
    )
    assert not field.blocked[0, 1] and field.blocked[2, 4]
    assert len(memory.coarse) == 2 and len(memory.fine) == 0


def test_scan_turn_and_final_hover_use_separate_rules():
    s = Search("clay tennis courts", [(20.0, 0.0, 10.0), (40.0, 0.0, 10.0)], turn_lead=5.0)
    sensor = SimpleNamespace(detection=None)
    assert s.update(FlightState((16.0, 0.0, 10.0)), 0, sensor, False) == "scan leg"
    assert s.update(FlightState((37.0, 0.0, 10.0)), 1, sensor, False) is None
    sensor.detection = Detection((50, 50), (40.0, 1.0, 2.0), 0.85, "seed")
    for t, x in enumerate([20.0, 20.0, 24.0, 24.0], 2):
        s.update(FlightState((x, 0.0, 10.0)), t, sensor, False)
    assert not s.locked and len(s.votes) == 2
    assert s.update(FlightState((29.0, 0.0, 10.0)), 6, sensor, False) == "target confirmed"
    assert s.locked and s.goal == (40.0, 1.0, 10.0)


@pytest.mark.parametrize(
    "bad", [dict(heuristic_weight=0.9), dict(horizon_penalty=-1), dict(horizon_distance=np.nan)]
)
def test_invalid_planning_budget(bad):
    with pytest.raises(ValueError):
        Policy(**bad)


def test_training_and_evaluation_tiles_disjoint():
    assert len(set((*TRAIN, *MORE, *HELD, *BLIND))) == 21
    for tile in HELD:
        scene = load_tile(ROOT, tile)
        assert scene.grid.shape == (200, 200)
        assert np.all(scene.top >= scene.ground)
        assert set(np.unique(scene.semantic)) <= set(IDS)


def test_original_sensors_align_and_dense_targets_are_excluded():
    rng = np.random.default_rng(417)
    scene = load_tile(ROOT, HELD[0])
    state = pose(scene, rng, frames=1)[0]
    pair = capture(scene, state, 37)
    ring = capture(scene, state, 37, surround=True)
    for j in range(len(pair)):
        np.testing.assert_array_equal(pair[j], ring[j][:2] if j < 3 else ring[j])
    rgb, d, labels, x, y, h = ring
    assert rgb.shape == (5, 64, 96, 3)
    assert anchors(d).shape == (5, 8, 12)
    different = replace(scene, semantic=np.zeros_like(scene.semantic))
    other = capture(different, state, 37, surround=True)
    for j in (0, 1, 3, 4, 5):
        np.testing.assert_array_equal(ring[j], other[j])
    assert not np.array_equal(labels, other[2])
    assert np.max(np.abs(scene.top[y, x] - h)) <= 0.75001


def test_portable_predictions_chained_into_map_without_global_truth():
    pytest.importorskip("moderngl")
    pytest.importorskip("onnxruntime")
    net = Networks(ROOT / "balanced", refine=ROOT / "scan", surround=True)
    scene = scenario(ROOT, "grove", viewer=False)
    sensor = UrbanSensor(scene, net)
    m = WorldMap(scene.grid)
    for i in range(3):
        state = replace(
            scene.initial,
            position=(scene.initial.position[0] + i * 3, *scene.initial.position[1:]),
        )
        m.update(sensor(state, float(i)), float(i))
    assert int(m.count.max()) == 3
    assert np.all(m.top[m.known] >= scene.top[m.known] - 1e-5)
    assert not m.known.all() and np.all(m.weight[~m.known] == 0)
    assert np.allclose(m.probs[m.known].sum(axis=1), 1)
    assert np.any((m.probs[m.known] > 0) & (m.probs[m.known] < 1))


def test_tracking_margin_preserves_boundary_safety():
    from bevflight.geometry import Envelope
    from bevflight.model import Limits
    from bevflight.navigation import tracking_margin

    g = Grid(5, 5, 5.0, 2.5, 2.5)
    lim = Limits(z_min=20, z_max=35)
    env = Envelope(g, np.full(g.shape, 10.0), lim)
    points = np.array([[7.5, 12.5, 25.0], [12.5, 12.5, 35.0], [17.5, 12.5, 35.0]])
    moved = tracking_margin(points, env, 0.10)
    assert moved[:, 2] == pytest.approx([25.0, 34.9, 34.9])
    assert points[1, 2] == 35
    assert env.clear_path(moved)
    # A roof that consumes the available headroom vetoes the inward shift.
    env.required[2, 3] = 34.96
    assert env.clear_path(points)
    assert tracking_margin(points, env, 0.1) is points
    env.limits = replace(lim, z_min=35)
    assert tracking_margin(points, env, 0.1) is points
    with pytest.raises(ValueError):
        Policy(altitude_reserve=-1)


def test_expansion_and_second_geographic_check_are_disjoint():
    from bevflight.zurich_splits import EXPANSION, RESERVE

    assert len(set((*TRAIN, *MORE, *HELD, *BLIND, *EXPANSION, *RESERVE))) == 37
    assert len(EXPANSION) == len(RESERVE) == 8


def test_semantic_readout_respects_missing_returns_and_depth_conflicts():
    from bevflight.vision.context import projected_views

    sample = SimpleNamespace(cells=np.array([1, 3]), probs=np.eye(6, dtype=np.float32)[[1, 3]])
    image = np.zeros((1, 7, 1, 5), dtype=np.float32)
    image[:, 0] = 0.8
    image[:, 6] = 0.2
    ids = np.array([[[1, -1, 3, 2, 3]]])
    measured = np.full(ids.shape, 12.0)
    predicted = np.array([[[12, 12, 12, 12, 120]]])
    before = sample.probs.copy()
    out = projected_views(2, 2, sample, image, predicted, ids, measured)
    assert out.sum(1) == pytest.approx(np.ones_like(measured))
    assert (out[:, 6] == image[:, 6]).all()
    assert out.argmax(1).tolist() == [[[1, 0, 3, 0, 0]]]
    np.testing.assert_array_equal(out[:, :, :, [1, 3]], image[:, :, :, [1, 3]])
    np.testing.assert_array_equal(before, sample.probs)
    assert image[:, 1].sum() == 0
    with pytest.raises(ValueError):
        projected_views(2, 2, sample, image, predicted, ids + 5, measured)


def test_rotation_ensemble_exact_inverse_on_unequal_channels_and_batches():
    from bevflight.vision.context import reduce_symmetries, symmetries

    x = np.arange(3 * 4 * 7 * 7).reshape(3, 4, 7, 7).astype(float)
    y = symmetries(x)
    assert y.shape == (12, 4, 7, 7)
    np.testing.assert_array_equal(x, reduce_symmetries(y))
    with pytest.raises(ValueError):
        symmetries(x[:, :, 1:])
    with pytest.raises(ValueError):
        reduce_symmetries(y[:11])


def test_context_projection_does_not_add_extra_observations():
    pytest.importorskip("moderngl")
    pytest.importorskip("onnxruntime")
    from bevflight.vision.context import ContextNetworks

    net = ContextNetworks(ROOT / "balanced", "onnx", refine=ROOT / "scan", surround=True)
    scene = scenario(ROOT, "bend", viewer=False)
    sensor = UrbanSensor(scene, net, frames=5)
    sensor(scene.initial, 0)
    assert sensor.latest.count.max() == 1
    assert sensor.latest.count.min() == 1
    assert 0 < net.last_fraction <= 1
    sensor(scene.initial, 1)
    assert sensor.latest.count.max() == 2
    assert len(sensor.history.frames) == 2
    np.testing.assert_allclose(sensor.latest.probs.sum(1), 1, atol=1e-5)
