"""Validate both published flight logs and detect real calibration/clock faults."""

import json
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE = runpy.run_path(str(ROOT / "tools/check_landmark.py"))


def load(key, changed=None):
    def read(name):
        path = ROOT / "examples/onboard" / name
        if path.name == "localization.json" and changed:
            r = json.loads(path.read_bytes())
            changed(r)
            return json.dumps(r).encode()
        return path.read_bytes()

    return MODULE["inspect"](read, key)


@pytest.mark.parametrize("key,run", [("building", "adaptive"), ("pond", "named")])
def test_accepted_rays_reproduce_the_recorded_turn(key, run):
    report = json.loads((ROOT / "reports/paired/reprojection.json").read_bytes())["trials"][run]
    sample = ROOT / "examples/onboard"
    v = MODULE["inspect"](lambda item: (sample / item).read_bytes(), key, report)
    assert v["time"] == report["time"]
    assert [h["camera"] for h in v["rays"]] == [h["camera"] for h in report["checks"]]
    assert [h["box"] for h in v["rays"]] == [h["supported"] for h in report["checks"]]
    assert v["body"] == pytest.approx(report["body"], abs=1e-7)


def test_simultaneous_views_do_not_double_the_vote():
    a = load("building")
    b = load("pond")
    assert len(a["rays"]) == 5 and a["poses"] == 4 and a["boxed"] == 5
    assert len(b["rays"]) == 3 and b["poses"] == 3 and b["boxed"] == 0
    assert b["body"][1] < 0 < a["body"][1]


def test_wrong_camera_calibration_is_not_accepted():
    def shift(log):
        log["proof"][-1]["observations"][0]["pixel"][0] += 5

    with pytest.raises(ValueError, match="camera lift"):
        load("building", shift)


def test_a_nearby_exposure_cannot_replace_the_original_pose():
    def delay(log):
        log["proof"][0]["time"] += 0.1

    with pytest.raises(ValueError, match="aircraft position"):
        load("pond", delay)


def test_remove_box_without_fabricating_another():
    def swap(log):
        log["proof"][-1]["observations"][0]["box_index"] = -1

    with pytest.raises(ValueError, match="unattributed"):
        load("building", swap)


@pytest.mark.parametrize("axis", ["yaw", "pitch", "roll"])
def test_attitude_mismatch_cannot_move_a_landmark(axis):
    def rotate(log):
        log["proof"][-1]["pose"][axis] += 0.03

    with pytest.raises(ValueError, match="orientation"):
        load("building", rotate)
