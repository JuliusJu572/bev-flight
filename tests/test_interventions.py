"""Evidence interventions affect the intended variables and leave inputs intact."""

from pathlib import Path

import numpy as np
import pytest

from bevflight.mapping import Observation, Posterior, WorldMap
from bevflight.model import Grid, Land

pytest.importorskip("PIL")


@pytest.fixture
def interventions(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    from stress_map import perturb_map

    return perturb_map


@pytest.fixture
def sample():
    p = np.zeros((1, 2, len(Land)))
    p[..., Land.BUILDING] = 0.4
    p[..., Land.TREE] = 0.15
    p[..., Land.WATER] = 0.45
    stats = Posterior(
        np.full((1, 2), 20.1),
        np.ones((1, 2)) * 0.2,
        np.ones((1, 2), int) * 5,
        np.full((1, 2), 19.7),
    )
    return Observation(
        np.array([[True, False]]),
        np.ones((1, 2)) * 12,
        np.array([[20.4, 20.5]]),
        p,
        posterior=stats,
    )


def test_equalised_classes_keep_all_height_and_total_obstacle_mass(interventions, sample):
    mixed = interventions(sample, "ambiguous_obstacles")
    assert mixed.semantic[0, 0, Land.BUILDING] == pytest.approx(0.275)
    assert mixed.semantic[0, 0, Land.TREE] == pytest.approx(0.275)
    assert mixed.semantic[0, 0, Land.WATER] == 0.45
    assert sample.semantic[0, 0, Land.BUILDING] == 0.4
    assert mixed.posterior is sample.posterior and mixed.top is sample.top
    nothing = interventions(sample, "no_classes")
    assert nothing.semantic[0, 0, Land.OTHER] == 1
    np.testing.assert_allclose(nothing.semantic.sum(axis=-1), 1)
    np.testing.assert_array_equal(nothing.semantic[0, 1], sample.semantic[0, 1])
    assert interventions(sample, "no_proximity") is sample
    with pytest.raises(ValueError):
        interventions(sample, "unregistered")


@pytest.mark.parametrize(
    ("name", "delta"), [("high_envelope", 2), ("low_envelope", -2), ("low_without_proximity", -2)]
)
def test_correlated_datum_error_preserves_existing_uncertainty(interventions, sample, name, delta):
    fault = interventions(sample, name)
    np.testing.assert_allclose(fault.top - sample.top, [[delta, 0]])
    np.testing.assert_allclose(fault.ground - sample.ground, [[delta, 0]])
    for key in ["mean", "lower"]:
        np.testing.assert_allclose(
            getattr(fault.posterior, key) - getattr(sample.posterior, key), [[delta, 0]]
        )
    assert fault.posterior.sigma is sample.posterior.sigma
    assert fault.semantic is sample.semantic
    m = WorldMap(Grid(2, 1))
    m.update(fault, 0)
    assert m.top[0, 0] == pytest.approx(20.4 + delta)


def test_a_mean_alone_cannot_move_the_top_bound(interventions, sample):
    fault = interventions(sample, "low_mean")
    assert fault.posterior.mean[0, 0] == pytest.approx(18.1)
    m = WorldMap(Grid(2, 1))
    m.update(fault, 0)
    assert m.mean[0, 0] == pytest.approx(19.7)
    assert m.top[0, 0] == pytest.approx(20.4)
