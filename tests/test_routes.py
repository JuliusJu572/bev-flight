"""The mission handoff is independent of the search target scorer."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("PIL")

from bevflight.gallery import FAMILIES, FAMILY, expected_status, projected
from bevflight.gallery import GALLERY as ROUTES
from bevflight.mission import Rule
from bevflight.model import Land
from bevflight.route_io import encode_route, parse_route, read_route
from bevflight.zurich_flights import scenario

BASE = Path(__file__).resolve().parents[1]
SAMPLES = BASE / "examples" / "missions"


def test_every_visual_mission_round_trips():
    assert set(ROUTES) | {"bend-glare"} == {p.stem for p in SAMPLES.glob("*.json")}
    for name, route in ROUTES.items():
        a, b = read_route(SAMPLES / f"{name}.json")
        assert route == a and b == (0.0, 2.0, 0.0)
        launch = (45.0, 3.0, -5.0)
        assert parse_route(encode_route(a, launch)) == (route, launch)


def test_perturbed_river_launch_keeps_the_same_route_and_changes_the_deadline():
    route, launch = read_route(SAMPLES / "bend-glare.json")
    assert route == replace(ROUTES["bend"], timeout=210.0)
    assert launch == (16.0, 3.0, -4.0)
    assert parse_route(encode_route(route, launch)) == (route, launch)


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("tile", "../../etc"),
        ("tile", "2680-1248/subdir"),
        ("crop", [1, 5, 600, 715]),
        ("start", [-5, 4, 25]),
        ("goal", [200, 300, 26]),
        ("band", [26, 24]),
        ("band", [20, 27]),
        ("timeout_s", float("nan")),
        ("cruise_mps", 0),
        ("forbid_roofs", "false"),
        ("launch", {"pitch_deg": 95}),
        ("no_fly_boxes", [[5, 0, 1, 8]]),
        ("rules", [dict(kind="rail", effect="avoid")]),
        ("rules", [dict(kind="water", effect="follow", scale=-1)]),
        ("rules", [dict(kind="water", effect="follow", weight=True)]),
        ("frob", False),
    ],
)
def test_rejects_invalid_fields(key, bad):
    data = encode_route(ROUTES["grove"])
    data[key] = bad
    with pytest.raises((KeyError, TypeError, ValueError)):
        parse_route(data)


def test_search_has_only_legs_and_a_known_detector():
    a = encode_route(ROUTES["zurich"])
    assert not {"goal", "via"}.intersection(a)
    a["search"]["target"] = "红土网球场"
    assert parse_route(a)[0] == ROUTES["zurich"]
    with pytest.raises(ValueError, match="survey legs"):
        parse_route(dict(a, goal=a["start"]))
    a["search"]["target"] = "unknown concept"
    with pytest.raises(ValueError, match="no visual detector"):
        parse_route(a)
    a["search"]["target"] = "clay tennis courts"
    a["search"]["legs"] = []
    with pytest.raises(ValueError, match="at least one"):
        parse_route(a)


def test_json_rejects_two_versions_of_the_same_field(tmp_path):
    path = tmp_path / "task.json"
    path.write_text('{"tile":"2679-1250","tile":"2680-1248"}')
    with pytest.raises(ValueError, match="duplicate"):
        read_route(path)


def test_hard_rules_survive_preferences_off():
    rule = Rule(Land.BUILDING, "exclude")
    base = ROUTES["closures"]
    route = replace(base, rules=(rule, Rule(Land.WATER, "follow")), roofs=True)
    scene = scenario(
        BASE / "examples" / "zurich", "custom", viewer=False, rules=False, route=route
    )
    assert scene.mission.rules == (rule,)
    assert scene.mission.no_fly_boxes == base.boxes
    assert scene.mission.roof_cells


def test_export_is_parseable_without_inference(tmp_path):
    from bevflight.zurich_cli import main

    dest = tmp_path / "route.json"
    assert main(["--scene", "canal", "--export-mission", str(dest), "--profile", "large"]) == 0
    assert json.loads(dest.read_text()) == encode_route(ROUTES["canal"])


def test_distinct_physical_endpoints_across_entire_gallery():
    from itertools import combinations
    from math import dist

    assert set(FAMILY) == set(ROUTES)
    assert len(ROUTES) == sum(map(len, FAMILIES.values())) >= 60
    assert all(len(names) >= 2 for names in FAMILIES.values())
    points = [projected(r.tile, p) for r in ROUTES.values() for p in (r.start, r.end)]
    # No altitude-only or reverse-direction duplicates, even across tiles.
    assert min(dist(a, b) for a, b in combinations(points, 2)) >= 30
    for key, r in ROUTES.items():
        assert (FAMILY[key] == "refusal") == (expected_status(key) != "arrived")
        if FAMILY[key] == "fixed":
            assert r.band[0] == r.band[1]
        if FAMILY[key] == "patrol":
            assert len(r.via) >= 2
        if FAMILY[key] == "relief":
            assert abs(r.start[2] - r.end[2]) >= 50
        if FAMILY[key] == "roofs":
            assert r.roofs


def test_challenge_manifest_uses_original_geometry():
    from bevflight.zurich_flights import ROUTES as reference

    assert ROUTES["closures"].start[:2] != reference["closures"].start[:2]
    assert ROUTES["comfort"].end[:2] != reference["comfort"].end[:2]
    assert ROUTES["river"] == replace(reference["river"], timeout=300.0)
    assert reference["river"].timeout == 210.0
