"""A compact flight export must preserve the camera proof and the no-turn control."""

import json
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def observer(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    return runpy.run_path(str(ROOT / "tools/check_decisions.py"))["check"]


@pytest.fixture(scope="module")
def proof():
    key = "new_absent-01"
    path = ROOT / "docs/decisions" / (key + ".js")
    case = json.loads(path.read_bytes()[9:-3])
    for f in case["series"]:
        del f["rgb"]
    record = dict(
        key=key,
        original=case["series"],
        grid=case["grid"],
        visibility=case["visibility"],
        arms=[dict(name=name, **case["arms"][name]) for name in case["start"]],
    )
    return json.dumps(record)


def test_fused_fix_preserves_a_misclassification(tmp_path, observer, proof):
    path = tmp_path / "comparison.json"
    path.write_text(proof)
    arms = observer(path)["arms"]
    assert arms["adaptive-hybrid"]["rays"] == 0
    other = arms["compact-pair"]
    assert other["status"] == "false_turn"
    assert other["rays"] == 3 and other["boxed"] == 1 and other["classes"] == [5, 5, 5]
    assert max(other["errors"]) < 1 < max(other["offsets"])


@pytest.mark.parametrize(
    "mutation,reason",
    [
        ("prefix", "camera vs recorded pose"),
        ("camera", "body coordinates"),
        ("duplicate", "duplicate or unsampled"),
        ("column", "BEV column"),
        ("box", "box does not support"),
        ("depth", "surface checks"),
        ("fused", "final body coordinates"),
        ("stop", "no fix but turned"),
        ("confidence", "incorrect box weight"),
        ("score", "fused point"),
    ],
)
def test_reject_corrupt_exports(tmp_path, observer, proof, mutation, reason):
    doc = json.loads(proof)
    a, b = doc["arms"]
    ray = a["rays"][-1]
    frame = doc["original"][int(ray["time"])]
    if mutation == "prefix":
        frame["pose"]["position"][0] += 1.0
    elif mutation == "camera":
        ray["camera"] = "down"
    elif mutation == "duplicate":
        a["rays"].append(ray)
    elif mutation == "column":
        a["point"]["cell"] += 1
    elif mutation == "box":
        ray["label"] = "lake"
    elif mutation == "depth":
        ray["z"] += 5
    elif mutation == "fused":
        a["point"]["body"][1] *= -1
    elif mutation == "stop":
        b["steps"] = [[1, "right", 100]]
    elif mutation == "confidence":
        ray["weight"] /= 2
    elif mutation == "score":
        ray["quality"] /= 2
    path = tmp_path / "comparison.json"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match=reason):
        observer(path)
