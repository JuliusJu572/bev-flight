"""A public mission reopens without hidden scene labels or the trainer."""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PIL")

from bevflight.course_cli import main, registered, source, speed_cap
from bevflight.route_io import encode_route, read_route

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples/zurich"


def test_all_public_handoffs_keep_motion_inputs():
    for family, directory, count in (("review", "extended", 288), ("transfer", "transfer24", 360)):
        catalog = ROOT / "reports" / directory / "tasks.json"
        tasks = json.loads(catalog.read_bytes())["tasks"]
        assert len(tasks) == count
        for name, v in tasks.items():
            k, route, launch, seed, perturb = registered(ROOT / "reports", family + "/" + name)
            assert (k, seed, perturb) == (name, v["seed"], v["perturb"])
            assert encode_route(route, launch) == v["task"]
            assert route.speed <= speed_cap(route) <= 21 and launch[1] <= speed_cap(route)


def test_advertised_denominator_and_integrity_of_public_survey():
    from hashlib import sha256

    f = DATA / "returns"
    packs = json.loads((f / "tiles.json").read_bytes())
    assert len(packs) == 79
    actual = 0
    for tile, record in packs.items():
        path = f / tile / "returns.npz"
        assert sha256(path.read_bytes()).hexdigest() == record["range_sha256"]
        with np.load(path, allow_pickle=False) as d:
            assert set(d.files) == {"hits", "top"}
            seen = d["hits"] > 0
            assert seen.shape == (200, 200)
            assert np.array_equal(np.isfinite(d["top"]), seen)
            assert int(seen.sum()) == record["cells"]
            actual += int(seen.sum())
    assert actual == 3002309


def test_source_is_registered_but_cannot_supply_hidden_cells(tmp_path):
    pytest.importorskip("moderngl")
    route, _ = read_route(ROOT / "examples/missions/bend-glare.json")
    f = tmp_path / route.tile
    f.mkdir()
    (f / "tile.json").write_text('{"datum_m":0}')
    heights, map_prior = source(DATA, tmp_path, route)
    assert heights.nbytes == 3 * 124 * 187
    assert np.all(heights.surface_dm[heights.count == 0] == 0)
    assert map_prior.source_label.endswith("context")
    water = map_prior.probability(route.tile, route.crop, route.rules[0].kind)
    assert water.shape == heights.count.shape and water.max() > 0.7
    assert np.all((water >= 0) & (water <= 1))


def test_fixed_cases_refuse_extra_noise_or_wrong_split():
    with pytest.raises(ValueError):
        registered(ROOT / "reports", "../unknown")
    with pytest.raises(ValueError):
        registered(ROOT / "reports", "review/low-87")
    with pytest.raises(SystemExit):
        main(["--case", "transfer/low-16", "--seed", "2"])
