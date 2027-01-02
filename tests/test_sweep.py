"""The new survey can build colour evidence only where the range sensor saw."""

from dataclasses import replace

import numpy as np
import pytest

from bevflight.model import FlightState, Grid
from bevflight.vision.camera import Camera, rig
from bevflight.vision.sweep import Mosaic, nadir

pytest.importorskip("cv2")


def test_nadir_stabilisation_and_cell_orthorectification():
    grid = Grid(4, 3, 5, 12.5, 22.5)
    state = FlightState((20, 27.5, 30), (8, 2, 1), 1.7, 0.1, 0.2)
    cam = nadir(state)
    xyz = np.array([[21, 27.5, 20], [20, 29, 20], [20, 27.5, 20]])
    xy, depth = cam.project(xyz)
    assert xy[0, 0] > cam.centre[0] and xy[1, 1] < cam.centre[1]
    np.testing.assert_allclose(xy[2], cam.centre)
    np.testing.assert_allclose(depth, 10)
    # Exactly two pixels per metre onto an uneven input grid.
    toy = Camera(40, 30, 20, np.array(state.position), cam.rotation)
    v, u = np.indices((toy.height, toy.width))
    rgb = np.stack([u, v, u + v], axis=-1).astype(np.uint8)
    sweep = Mosaic(grid)
    ids = np.delete(np.arange(grid.width * grid.height), 5)
    z = np.full_like(ids, 20, dtype=float)
    assert sweep.add(toy, rgb, ids, z) == 11
    photo, hits, top = sweep.finish()
    # Hidden cell in a north-up image must stay neutral, never filled using neighbours.
    assert hits[1, 1] == 0 and np.isnan(top[1, 1])
    expected = rgb.copy()
    expected[10:20, 10:20] = 112
    np.testing.assert_array_equal(photo, expected)
    np.testing.assert_allclose(top[hits > 0], 20, atol=1e-5)
    # A second exposure, with matching geometry and different colour.
    assert sweep.add(toy, rgb + 8, ids, z) == 11
    photo, hits, _ = sweep.finish()
    expected[expected != 112] += 4
    np.testing.assert_array_equal(photo, expected)
    assert np.all(hits[hits > 0] == 2)


def test_projection_rejects_stale_ids_bad_attitude_and_unobservable_surfaces():
    grid = Grid(3, 3, 5, 2.5, 2.5)
    s = FlightState((7.5, 7.5, 30), (0, 0, 0), 0)
    m = Mosaic(grid)
    c = replace(nadir(s), width=14, height=14, focal=16)
    rgb = np.zeros((14, 14, 3), np.uint8)
    assert m.add(c, rgb, [4], [31]) == 0
    assert m.add(c, rgb, [0, 4, 8], [23, 23, 23]) == 1
    assert m.hits[4] == 1 and m.hits.sum() == 1
    with pytest.raises(ValueError):
        m.add(c, rgb, [4, 4], [23, 23])
    with pytest.raises(ValueError):
        m.add(c, rgb, [2], [np.nan])
    with pytest.raises(ValueError):
        m.add(rig(s, 14, 14)[0], rgb, [4], [20])
    assert m.hits.sum() == 1


def test_oblique_patch_votes_upward_surfaces_and_excludes_no_return_cells():
    grid = Grid(3, 3, 5, 2.5, 2.5)
    m = Mosaic(grid)
    cam = nadir(FlightState((7.5, 7.5, 50), (0, 0, 0), 0.0))
    img = np.full((cam.height, cam.width, 3), 40, np.uint8)
    m.add(cam, img, [3, 4], [20, 21])
    m.add(cam, np.full_like(img, 220), [4], [49.4])
    photo, hits, z = m.finish()
    assert hits[1, 0] == 1 and hits[1, 1] == 1
    assert np.isnan(z[1, 2]) and np.isclose(z[1, 1], 21)
    # The camera cannot see the whole 5 m patch when just 60 cm above it.
    np.testing.assert_array_equal(photo[10:20, :20], 40)
    np.testing.assert_array_equal(photo[10:20, 20:], 112)


def test_prior_retains_probability_and_unknown_mass(tmp_path):
    import hashlib
    import json

    from bevflight.model import Land
    from bevflight.vision.chart import Chart
    from bevflight.vision.swath_map import SOURCE, SurveyMap, pack
    from bevflight.zurich import IDS, INDEX

    key = "2677-1250"
    target = tmp_path / (key + ".npz")
    p = np.zeros((200, 200, 6))
    p[..., INDEX[Land.ROAD]] = 0.4
    p[..., INDEX[Land.WATER]] = 0.6
    seen = np.zeros((200, 200), bool)
    seen[2, 1] = True
    stored = pack(p, seen)
    np.savez(target, prob=stored)
    info = dict(
        source=SOURCE,
        mode="relief",
        class_ids=IDS.tolist(),
        tiles={key: dict(sha256=hashlib.sha256(target.read_bytes()).hexdigest())},
    )
    (tmp_path / "tiles.json").write_text(json.dumps(info))
    # A survey map cannot be mislabeled as the conventional aerial decoder.
    with pytest.raises(ValueError):
        Chart(tmp_path)
    prior = SurveyMap(tmp_path)
    water = prior.probability(key, (5, 10, 15, 15), Land.WATER)
    np.testing.assert_allclose(water, [[0.6, 1 / 6]])
    p[0, 1, 0] = 0.02
    with pytest.raises(ValueError):
        pack(p, seen)
    np.savez(target, prob=stored[::-1])
    with pytest.raises(ValueError, match="mismatch"):
        prior.probability(key, (5, 10, 15, 15), Land.WATER)


def test_swath_is_bidirectional_and_soft():
    from bevflight.vision.swath import Swath

    g = Grid(21, 21, 5, 2.5, 2.5)
    start = (12.5, 52.5, 180)
    end = (92.5, 52.5, 180)
    d, r = Swath(start, end).prices(g)
    other, opposite = Swath(end, start).prices(g)
    np.testing.assert_allclose(d, other)
    np.testing.assert_allclose(r, opposite)
    assert d[10, 10] == 0 and d[10, 0] > 0 and d[8, 10] < d[5, 10]
    assert np.max(d) <= 4.2 and np.isfinite(r).all()


def test_moving_survey_point_does_not_complete_the_patrol_early():
    from bevflight.vision.coverage import LEAD, RENEW, RollingPatrol

    points = ((800, 0, 180), (800, 160, 180), (0, 160, 180))

    def aircraft(x, y=0):
        return FlightState((x, y, 180), (0, 0, 0), 0)

    nav = RollingPatrol((0, 0, 180), points)
    assert nav.goal == (LEAD, 0, 180) and not nav.locked
    assert nav.update(aircraft(0), 0, None, False) == "start swath"
    assert nav.update(aircraft(LEAD - RENEW - 1), 5, None, False) is None
    assert nav.update(aircraft(LEAD - RENEW), 10, None, False) == "advance survey"
    assert nav.leg == 0 and not nav.locked
    # A full stop at the moving point does not count as a corner.
    assert nav.update(aircraft(nav.goal[0]), 11, None, True) == "advance survey"
    assert nav.leg == 0
    nav.update(aircraft(700), 13, None, False)
    assert nav.goal == points[0] and nav.leg == 0
    nav.update(aircraft(800), 25, None, True)
    assert nav.leg == 1 and not nav.locked and nav.goal == points[1]
    nav.update(aircraft(800, 160), 48, None, True)
    assert nav.leg == 2 and not nav.locked and nav.goal[0] < 800
    for i in range(5):
        if nav.pending:
            nav.update(aircraft(nav.goal[0], 160), 60 + i, None, True)
    assert nav.locked and nav.goal == points[-1] and nav.leg == 2
    assert sum(e["reason"] == "checkpoint" for e in nav.events) == 2
