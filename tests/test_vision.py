"""Optional checks run when the vision extras are installed."""

import importlib.util

import numpy as np
import pytest

from bevflight import FlightState
from bevflight.vision.camera import rig

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")


@pytest.fixture(autouse=True, scope="module")
def bound_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(min(3, old))
    yield
    torch.set_num_threads(old)


def test_moving_camera_reprojection_matches_analytic_geometry():
    from bevflight.vision.temporal import projection, reproject

    past = rig(FlightState((20.0, 40.0, 30.0)), 32, 24)[1]
    now = rig(FlightState((22.0, 40.0, 30.0)), 32, 24)[1]
    matrices = torch.tensor(np.stack([projection(past), projection(now)])[None])
    d = torch.full((1, 24, 32), 30.0)
    grid, z, valid = reproject(d, matrices)
    uv = np.array([10.0, 12.0])
    expected, metric = past.project(now.unproject(uv, 30.0))
    observed = (grid[0, 0, 12, 10].numpy() + 1.0) * np.array([16, 12]) - 0.5
    np.testing.assert_allclose(observed, expected, atol=1e-4)
    assert valid[0, 0, 12, 10]
    assert float(z[0, 0, 12, 10]) == pytest.approx(float(metric), abs=1e-4)


def test_both_past_frames_have_gradients_and_one_frame_falls_back():
    from bevflight.vision.model import joint_loss
    from bevflight.vision.temporal import TemporalPredictor

    torch.manual_seed(3)
    net = TemporalPredictor().eval()
    rgb = torch.rand(1, 3, 2, 3, 32, 48, requires_grad=True)
    poses = torch.eye(4).repeat(1, 3, 2, 1, 1)
    classes, z = net(rgb, poses)
    assert z.shape == (1, 2, 32, 48)
    loss = joint_loss(
        classes[0], z[0], torch.zeros_like(z[0], dtype=torch.long), torch.ones_like(z[0]) * 14.0
    )
    loss.backward()
    assert (rgb.grad.abs().sum((0, 2, 3, 4, 5)) > 0).all()
    assert net.gate[0].weight.grad.abs().sum() > 0
    with torch.no_grad():
        scores, depth = net(rgb[:, -1:], poses[:, -1:])
        baseline = net.encoder(rgb[0, -1])
    torch.testing.assert_close(scores[0], baseline[0])
    torch.testing.assert_close(depth[0], baseline[1])


@pytest.mark.skipif(not importlib.util.find_spec("transformers"), reason="optional Qwen3.5 extra")
def test_offline_qwen_taps_and_lora_roundtrip(tmp_path):
    import json

    from safetensors.torch import save_file
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

    from bevflight.vision.model import JointPredictor
    from bevflight.vision.qwen import Qwen35Features, add_lora, load_local_visual, merge_lora

    torch.manual_seed(22)
    config = dict(
        depth=4,
        hidden_size=32,
        num_heads=4,
        intermediate_size=64,
        out_hidden_size=64,
        patch_size=8,
        spatial_merge_size=2,
        temporal_patch_size=2,
        num_position_embeddings=64,
    )
    visual = Qwen3_5VisionModel(Qwen3_5VisionConfig(**config))
    (tmp_path / "config.json").write_text(json.dumps({"vision_config": config}))
    save_file(
        {"model.visual." + k: t for k, t in visual.state_dict().items()},
        str(tmp_path / "weights.safetensors"),
    )
    tower = load_local_visual(tmp_path)
    with pytest.raises(ValueError):
        Qwen35Features(tower, (1, 32))
    add_lora(tower, rank=2)
    features = Qwen35Features(tower)
    model = JointPredictor(features).eval()
    x = torch.rand(2, 3, 32, 48)
    taps = features(x)
    assert len(taps) == 4 and taps[0].shape == (2, 32, 4, 6)
    opt = torch.optim.SGD([p for p in tower.parameters() if p.requires_grad], lr=0.01)
    model(x)[1].mean().backward()
    assert any(p.grad.abs().sum() > 0 for p in tower.parameters() if p.requires_grad)
    opt.step()
    with torch.no_grad():
        before = model(x)[1]
        merge_lora(tower)
        after = model(x)[1]
    torch.testing.assert_close(before, after, atol=3e-5, rtol=3e-5)
    assert all(not block._forward_hooks for block in tower.blocks)


def test_quick_prefix_is_deterministic_and_never_reused_as_a_full_split(tmp_path):
    from bevflight.vision.corpus import generate, open_split, prepare

    prepare(tmp_path, "wide", limit=2)
    expected = generate("wide", 1)
    for actual, reference in zip(open_split(tmp_path, "wide"), expected, strict=True):
        assert len(actual) == 2
        np.testing.assert_array_equal(actual[1], reference)
    with pytest.raises(ValueError, match="different size"):
        prepare(tmp_path, "wide")
    assert len(open_split(tmp_path, "wide")[0]) == 2


def test_torch_second_stage_matches_onnx_with_and_without_history():
    pytest.importorskip("onnxruntime")
    from dataclasses import replace

    from bevflight.simulation import make_sensor
    from bevflight.vision.runtime import setup
    from bevflight.world import load_scene

    scene = load_scene("canal")
    portable = make_sensor(scene, "two-stage")
    torch_sensor = make_sensor(scene, "torch-bev", device=setup("auto", memory_gib=3))
    for i in range(3):
        state = replace(scene.initial, position=(20 + 3 * i, 85, 25))
        a, b = portable(state, float(i)), torch_sensor(state, float(i))
        seen = a.visible & b.visible
        assert seen.sum() > 20
        assert np.mean(a.visible == b.visible) > 0.99
        assert np.mean(np.abs(a.top[seen] - b.top[seen])) < 0.05
        assert np.mean(a.semantic[seen].argmax(1) == b.semantic[seen].argmax(1)) > 0.99


def test_memory_budget_and_unavailable_device(monkeypatch):
    from bevflight.vision.runtime import setup

    with pytest.raises(ValueError):
        setup("auto", memory_gib=0)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.mps, "recommended_max_memory", lambda: 16 * 2**30)
    fractions = []
    monkeypatch.setattr(torch.mps, "set_per_process_memory_fraction", fractions.append)
    assert setup("auto", memory_gib=3) == "mps"
    assert setup("mps", memory_gib=15) == "mps"
    assert fractions == [3 / 16, 0.45]
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(ValueError, match="unavailable"):
        setup("mps")
