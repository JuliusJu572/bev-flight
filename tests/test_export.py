"""Optional network regression tests for the exact shipped checkpoints."""

import numpy as np
import pytest

from bevflight.vision.portable import ASSETS, PortablePredictor, inputs

pytest.importorskip("onnxruntime")


def test_padding_and_unknown_columns():
    from bevflight.mapping import Observation
    from bevflight.vision.bev import Refiner

    rgb = np.zeros((1, 2, 64, 96, 3), np.float32)
    matrices = np.tile(np.eye(4, dtype=np.float32), (1, 2, 1, 1))
    relative = inputs(rgb, matrices)["relative"]
    assert not relative[0, :2].any()
    top = np.full((7, 9), np.nan)
    top[1, 5] = 12
    semantic = np.zeros((7, 9, 18), np.float32)
    semantic[1, 5, 4] = 1
    obs = Observation(
        np.isfinite(top), np.zeros_like(top), top, semantic, free_above=np.full_like(top, np.inf)
    )
    out = Refiner()(obs)
    assert np.isnan(out.top[~obs.visible]).all()
    assert out.top[1, 5] >= 12 and out.ground[1, 5] <= out.top[1, 5]
    assert np.allclose(out.semantic[obs.visible].sum(1), 1)
    assert np.array_equal(out.visible, obs.visible)


def test_packaged_graph_and_torch_agree_during_startup():
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from dataclasses import replace

    from bevflight.vision.camera import projection, render, rig
    from bevflight.vision.experiment import load_network
    from bevflight.world import load_scene

    s = load_scene("canal")
    rgb = []
    poses = []
    torch.set_num_threads(2)
    p = PortablePredictor()
    net = load_network(ASSETS / "temporal.safetensors").eval()
    assert (ASSETS / "temporal.onnx").stat().st_size + (ASSETS / "bev.onnx").stat().st_size < 2**20
    for i in range(3):
        views = rig(replace(s.initial, position=(20 + 3 * i, 85, 25)))
        rgb.append([render(s, c).rgb for c in views])
        poses.append([projection(c) for c in views])
        images = np.asarray(rgb)
        matrices = np.asarray(poses)
        with torch.no_grad():
            a, d = net(
                torch.tensor(images).permute(0, 1, 4, 2, 3)[None], torch.tensor(matrices)[None]
            )
        b, z = p.session.run(None, inputs(images, matrices))
        assert np.mean(a.numpy().argmax(2) != b.argmax(2)) < 0.001
        assert np.mean(np.abs(d.numpy() - z)) < 0.002


def test_attention_and_delta_are_trainable():
    torch = pytest.importorskip("torch")
    from bevflight.vision.advanced import build_network

    torch.manual_seed(123)
    torch.set_num_threads(2)
    model = build_network("range-delta")
    x = torch.rand(1, 3, 2, 3, 32, 48, requires_grad=True)
    poses = torch.eye(4).repeat(1, 3, 2, 1, 1)
    score, depth = model(x, poses)
    (score.square().mean() + depth.mean()).backward()
    assert model.memory.write.weight.grad.abs().sum() > 0
    assert (x.grad.abs().sum((0, 2, 3, 4, 5)) > 0).all()
    assert any(
        p.grad is not None and p.grad.abs().max() > 0
        for name, p in model.named_parameters()
        if "qkv" in name
    )
