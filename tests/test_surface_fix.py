"""Physical camera geometry and negative controls for surveyed and live fixes."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PIL")
from bevflight.model import FlightState, Grid, Land
from bevflight.vision.ground_pair import Box
from bevflight.vision.paired_cues import Tick, fuse
from bevflight.vision.pixel_head import Refined
from bevflight.vision.rig_pair import Prediction, body_lift, full_rig, to_world
from bevflight.vision.surface_fix import Tracks, prior_grid
from bevflight.vision.urban import Estimate
from bevflight.zurich import INDEX


def track(mode="hybrid", prior=None, noun=None):
    grid = Grid(31, 31)
    reader = SimpleNamespace(quality=np.ones((2, 96, 96), np.float32))
    return Tracks(mode, reader, grid, Land.WATER, prior, noun)


def observe(
    t, flight, x, *, pix=True, visible=True, count=4, z=0.0, boxes=False, lake=True, columns=None
):
    grid = flight.grid
    pose = FlightState((x, 75.0, 40.0), roll=-0.07, pitch=0.025, yaw=0.05)
    cells = np.arange(grid.width * grid.height) if visible else np.array([], dtype=int)
    p = np.zeros((len(cells), 6), np.float32)
    p[:, INDEX[Land.WATER]] = 1
    a = np.zeros(len(cells), np.float32)
    estimate = Estimate(cells, p, a + z, a + 0.5, a + z + 1, a + z, a + count, a + z - 1)
    sem = np.zeros((2, 7, 96, 96), np.float32)
    sem[:, 6] = 1
    depth = np.zeros((2, 96, 96), np.float32)
    detections = ([], [])
    for j, cam in enumerate(full_rig(pose)):
        uv, d = cam.project([75, 75, z])
        u, v = np.floor(uv / 5).astype(int)
        if not (0 <= u < 96 and 0 <= v < 96):
            continue
        if pix:
            sem[j, 6, v, u] = 0
            sem[j, INDEX[Land.WATER], v, u] = 1
            depth[j, v, u] = d
        if boxes:
            detections[j].append(
                Box("water", Land.WATER, 0.9, (5 * u, 5 * v, 5 * u + 5, 5 * v + 5))
            )
    kind = np.zeros((2, 4, 96, 96), np.float32)
    kind[:, 2 if lake else 1] = 1
    reader = flight.reader
    reader.head = SimpleNamespace(
        image_head=SimpleNamespace(subtypes=kind, wet=np.ones_like(depth)),
        map=SimpleNamespace(types=columns),
    )
    reader.frame = Refined(
        Prediction(sem, depth, estimate, (0, 1)), np.ones_like(depth) * 0.1, depth
    )
    raw = Tick(t, pose, *([None] * 7), (), detections, ())
    return flight.advance(raw)


def test_two_synchronized_pixels_one_vote_and_three_positions_in_one_cell():
    bank = track()
    assert observe(0, bank, 40)[0] == 1
    assert observe(1, bank, 42.99)[0] == 0
    assert observe(2, bank, 43)[0] == 2
    assert observe(3, bank, 40)[0] == 0
    assert observe(4, bank, 46) == (3, 15 * 31 + 15)
    assert [r["time"] for r in bank.confirmed] == [0, 2, 4]
    for row in bank.confirmed:
        assert {o["camera"] for o in row["observations"]} == {"front", "down"}
        pose = FlightState(**row["pose"])
        for o in row["observations"]:
            cam = full_rig(pose)[int(o["camera"] == "down")]
            body = body_lift(pose, cam, o["pixel"], o["optical_z"])
            np.testing.assert_allclose(body, o["body"])
            np.testing.assert_allclose(to_world(pose, body), o["world"])
    world, body = fuse(bank.confirmed, bank.last.state)
    assert np.linalg.norm(world - [75, 75, 0]) < 0.8
    np.testing.assert_allclose(to_world(bank.last.state, body), world)
    with pytest.raises(ValueError):
        observe(4, bank, 49)


@pytest.mark.parametrize("kw", [{"pix": False}, {"visible": False}, {"count": 1}, {"lake": False}])
def test_chart_and_boxes_cannot_supply_a_missing_pose_or_wrong_subtype(kw):
    bank = track("pair", np.ones((31, 31)), "lake")
    for t in range(5):
        assert observe(t, bank, 40 + 3 * t, boxes=True, **kw)[0] < 3
    assert not bank.confirmed


def test_prior_is_a_joint_probability_and_unseen_is_explicit():
    grid = Grid(2, 2)
    p = np.zeros((2, 2, 6), np.float32)
    p[0, 0, INDEX[Land.WATER]] = 0.4
    p[0, 0, INDEX[Land.TREE]] = 0.6
    types = np.zeros((2, 2, 3), np.float32)
    types[0, 0] = [0.1, 0.25, 0.05]
    q = prior_grid(grid, p, Land.WATER, "lake", types)
    assert not q.flags.writeable
    np.testing.assert_allclose(q, [[0.25, -1], [-1, -1]])
    with pytest.raises(ValueError):
        prior_grid(grid, p, Land.WATER, "lake", types * 2.5)
    with pytest.raises(ValueError):
        prior_grid(grid, None, Land.WATER, "lake", types)
    with pytest.raises(ValueError):
        prior_grid(grid, p, Land.ROAD, "lake", types)


def test_distinct_altitude_layers_and_stale_shots_cannot_confirm():
    bank = track()
    for t, z in enumerate((0, 8, 16)):
        assert observe(t, bank, 40 + 3 * t, z=z)[0] < 3
    assert observe(8, bank, 49)[0] == 1
    assert not bank.confirmed


def test_box_requirement_and_detector_free_run():
    strict = track("pair")
    dense = track("dense")
    for t in range(3):
        assert observe(t, strict, 40 + 3 * t)[0] < 3
        n, _ = observe(t, dense, 40 + 3 * t, boxes=True)
    assert n == 3 and all(not v["box"] for v in dense.confirmed)
    assert observe(3, strict, 49, boxes=True)[0] == 3
    assert max(v["box"] for v in strict.confirmed) > 0.5


def test_online_column_veto_at_missing_survey_even_with_boxes():
    pytest.importorskip("cv2")
    from bevflight.vision.wet_regions import RegionalTracks

    b = track()
    unseen = np.zeros((31, 31, 3), np.float32)
    bare = np.full(b.grid.shape, -1.0, np.float32)
    seen = unseen.copy()
    seen[12:19, 12:19, 0] = 0.8
    rider = RegionalTracks("pair", b.reader, b.grid, bare, "lake", unseen)
    for i in range(5):
        assert observe(i, rider, 40 + 3 * i, boxes=True, columns=seen)[0] < 3
    assert not rider.confirmed
    river = RegionalTracks("pair", b.reader, b.grid, bare, "river", unseen)
    for i in range(3):
        n, k = observe(i, river, 40 + 3 * i, boxes=True, columns=seen, lake=False)
    assert n == 3 and k == 15 * 31 + 15
    assert all(not r["region"]["survey_supported"] for r in river.confirmed)
    assert all(r["region"]["local_types"][0] > 0.79 for r in river.confirmed)


@pytest.mark.parametrize(
    "kw", [dict(pix=False), dict(visible=False), dict(lake=False), dict(count=1)]
)
def test_area_without_valid_live_pixels_never_counts_as_a_vote(kw):
    pytest.importorskip("cv2")
    from bevflight.vision.wet_regions import RegionalTracks

    b = track()
    cells = np.zeros((31, 31, 3), np.float32)
    cells[..., 1] = 1
    reader = RegionalTracks("pair", b.reader, b.grid, cells[..., 1], "lake", cells)
    for i in range(4):
        assert observe(i, reader, 40 + 3 * i, boxes=True, columns=cells, **kw)[0] < 3
    assert not reader.confirmed


def test_isolated_alias_and_neighbouring_lake_do_not_make_river():
    pytest.importorskip("cv2")
    from bevflight.vision.wet_regions import regions

    p = np.zeros((17, 17, 3), np.float32)
    p[4:13, 4:13, 1] = 0.96
    p[7:10, 8] = [0.95, 0, 0]
    q = regions(p, "river")
    assert not q.credible.any()
    assert regions(p, "lake").credible[6, 7]
    isolated = np.zeros_like(p)
    isolated[3, 3, 0] = 1
    assert not regions(isolated, "river").credible.any()
    isolated[3, 3, 1] = 0.1
    with pytest.raises(ValueError):
        regions(isolated, "river")
