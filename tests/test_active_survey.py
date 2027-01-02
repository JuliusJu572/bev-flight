"""A strong map prior on its own must never trigger a turn."""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PIL")
from bevflight.active_survey import roof_score
from bevflight.command import Request
from bevflight.mapping import Observation, Posterior
from bevflight.model import FlightState, Grid, Land


def test_wide_corroboration_requires_range_rgb_and_neighbours():
    g = Grid(64, 40)
    p = FlightState((50.0, 100.0, 80.0))
    chart = np.zeros(g.shape, np.float32)
    chart[18:23, 36:41] = 0.9
    prob = chart * 0.54
    alive = np.ones(g.shape, bool)
    measured = np.full(g.shape, 14.0)
    count = np.full(g.shape, 2)
    sem = np.zeros((*g.shape, len(Land)))
    sem[..., Land.BUILDING] = prob
    sem[..., 0] = 1.0 - prob
    view = alive.copy()
    f = Observation(
        alive,
        measured - 8,
        measured + 1,
        sem,
        posterior=Posterior(measured, measured * 0.02, count, measured - 1),
    )
    assert roof_score(g, p, f, prob, view, chart)[0][20, 39]
    assert not roof_score(g, p, f, 0.0 * prob, view, chart)[0].any()
    assert not roof_score(g, p, f, prob, view, chart * 0.65)[0].any()
    isolated = chart.copy() * 0.0
    isolated[20, 39] = 0.99
    assert not roof_score(g, p, f, isolated, view, chart)[0].any()
    assert not roof_score(g, p, f, prob, view, isolated)[0].any()
    for channel in (alive, view, count):
        saved = channel.copy()
        channel[:] = 1 if channel is count else 0
        assert not roof_score(g, p, f, prob, view, chart)[0].any()
        channel[:] = saved
    # The closest supported column is centred at x=180 m. 175 m is inclusive.
    at_limit = FlightState((5.0, 100.0, 80.0))
    assert roof_score(g, at_limit, f, prob, view, chart)[0][20, 36]
    for pose in (FlightState((4.99, 100.0, 80.0)), FlightState((50.0, 100.0, 80.0), yaw=np.pi)):
        assert not roof_score(g, pose, f, prob, view, chart)[0].any()


def test_survey_examples_are_coordinate_free_inputs_from_the_panel():
    root = Path(__file__).resolve().parents[1]
    source = json.loads((root / "reports/command-tasks.json").read_text())
    catalog = json.loads((root / "examples/zurich/survey.json").read_text())
    tasks = {
        k: q
        for k, q in source.items()
        if (root / "examples/zurich" / q["tile"] / "geometry.json").is_file()
    }
    assert len(catalog) == 20 and catalog == tasks
    for rec in catalog.values():
        req = Request.from_json(rec)
        assert req.route().start == req.start
        assert not {"goal", "end", "reference", "label", "passed"}.intersection(rec)
