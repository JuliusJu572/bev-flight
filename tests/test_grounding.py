"""Prompt adapters are optional and never consume a reference class image."""

from types import SimpleNamespace

import numpy as np
import pytest

from bevflight.model import FlightState
from bevflight.vision.camera import rig
from bevflight.vision.grounding import (
    KEYS,
    TAGS,
    BoxGate,
    ClipRanker,
    GroundingView,
    TextGate,
    ground_box,
    target,
)


def test_target_phrases_do_not_silently_drop_negation_or_constraints():
    assert target("飞到红土网球场。") == KEYS[0]
    assert target("please find the clay tennis courts!") == KEYS[0]
    assert target("请寻找带跑道的体育场") == KEYS[1]
    assert target(" Fly to an athletics stadium.") == KEYS[1]
    for phrase in (
        "避开红土网球场",
        "do not fly to the stadium",
        "fly to a school",
        "体育场，然后降落",
        "",
    ):
        with pytest.raises(ValueError):
            target(phrase)


def sample():
    cam = rig(FlightState((240, 325, 90), yaw=0.5), 384, 256)[1]
    rgb = np.zeros((cam.height, cam.width, 3), np.float32)
    depth = np.full(rgb.shape[:2], 70, np.float32)
    image = SimpleNamespace(rgb=rgb, depth=depth, semantic=np.ones_like(depth))
    return cam, GroundingView.observed(image)


def test_sparse_projection_and_rejection():
    camera, image = sample()
    assert not hasattr(image, "semantic")
    assert np.count_nonzero(image.depth) == 384 * 256 // 64
    valid = (0.91, 130.0, 80.0, 254.0, 176.0)
    boxes = [(1, 0, 5, 60, 60), (0.93, 80, 80, 81, 83), valid]
    hits = BoxGate(lambda rgb: boxes)
    obj = hits(camera, image, 0)
    assert obj.uv == (192.0, 128.0)
    np.testing.assert_allclose(obj.point, camera.unproject(np.array(obj.uv), 70.0))
    assert hits.records[0]["boxes"] == 3
    assert not ground_box(camera, image.depth, boxes, 0.95)
    assert not ground_box(camera, np.zeros_like(image.depth), boxes, 0.4)
    depth = image.depth.copy()
    depth[:, 4::16] *= 2
    assert not ground_box(camera, depth, boxes, 0.4)


def test_clip_must_match_before_geometry_can_run():
    camera, image = sample()
    score = np.zeros(len(TAGS))
    score[:2] = [0.1, 0.9]
    gate = TextGate(KEYS[0], lambda rgb: score)
    count = []
    gate.propose = lambda c, x: count.append(1)
    assert gate(camera, image, 1) is None and not count
    score[:] = 0.70 / (len(TAGS) - 1)
    score[0] = 0.30
    assert gate(camera, image, 2) is None and not count
    score[:] = 0.04
    score[0] = 0.60
    assert gate(camera, image, 3) is None and count == [1]
    assert gate.records[-1]["accepted"] and not gate.records[-1]["proposal"]
    score[1] = np.nan
    with pytest.raises(ValueError):
        gate(camera, image, 4)


def test_local_model_checked_before_deserialisation(tmp_path):
    path = tmp_path / "ViT-B-32.pt"
    path.write_bytes(b"not the published OpenAI checkpoint")
    with pytest.raises(ValueError, match="digest"):
        ClipRanker(path)
