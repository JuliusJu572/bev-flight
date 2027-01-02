"""Safety and identity of the paired water-cue experiments."""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PIL")
pytest.importorskip("cv2")

from bevflight.basin import BasinInspector, candidates, context_map
from bevflight.model import FlightState, Grid, Land
from bevflight.vision.inspection import Inspector, inspection_camera
from bevflight.water_pair import pair
from bevflight.zurich import INDEX

ROOT = Path(__file__).resolve().parents[1]


def test_only_the_water_noun_can_differ_across_a_pair():
    src = ROOT / "reports/hydro"
    labels = []
    for name in ["pairs", "new-launches"]:
        catalog = json.loads((src / (name + ".json")).read_text())
        for k, v in catalog.items():
            spec = pair(v)
            assert k.startswith(spec["asked"].kind + "-")
            cmd = spec["asked"].request
            assert cmd == spec["foil"].request
            a, b = (int(i) for i in cmd.tile.split("-"))
            labels.append((1000 * a + cmd.start[0], 1000 * b + cmd.start[1]))
    assert len(labels) == len(set(labels)) == 144
    delta = np.subtract(np.array(labels)[:, None, :], np.array(labels)[None, :, :])
    dist = np.linalg.norm(delta, axis=2)
    assert dist[np.triu_indices(len(labels), k=1)].min() >= 55
    v = catalog["pool-04"]
    for bad in [v["asked"], dict(v["foil"], seed=1), dict(v["foil"], yaw_deg=-40)]:
        with pytest.raises(ValueError):
            pair(dict(v, foil=bad))


def test_unmapped_water_must_not_magically_certify_a_subtype():
    cover = np.zeros((100, 100, 7), np.float32)
    rgb = np.zeros((100, 100), np.float32)
    rgb[10:14, 10:14] = 0.9
    rgb[65:68, 60:63] = 0.89
    rgb[65:68, 70:73] = 0.84
    ponds, basins = candidates(cover, rgb)
    assert ponds.sum() == 16 and basins.sum() == 18
    assert not (ponds & basins).any()
    inferred = context_map("pool", cover, rgb, np.zeros_like(rgb))
    assert inferred[66, 61] > 0.75 and inferred[11, 11] == 0
    # A mapped road invalidates one of two similarly shaped patches.
    # The isolated survivor also loses its evidence for a basin cluster.
    cover[65:68, 60:63, 0] = 0.95
    assert not candidates(cover, rgb)[1].any()
    # A nearby static water body takes precedence over a bright anonymous patch.
    cover[15:20, 8:13, 2] = 1
    assert not candidates(cover, rgb)[0].any()
    with pytest.raises(ValueError):
        candidates(cover, rgb + 1)


def test_each_pool_view_keeps_exactly_one_posterior_per_visible_patch():
    pytest.importorskip("onnxruntime")
    root = ROOT / "examples/zurich"
    camera = BasinInspector(root)
    frame = FlightState((122.5, 122.5, 45))
    g = Grid(75, 75, 5, 2.5, 2.5)
    intrinsics = inspection_camera(frame)
    rgb = (
        np.random.default_rng(180)
        .uniform(size=(intrinsics.height, intrinsics.width, 3))
        .astype("f")
    )
    x = np.arange(24, 59)
    y = np.full_like(x, 25)
    z = np.full(len(x), 25.0)
    z[-3] = np.nan
    observation = (g, frame, intrinsics, rgb, x, y, z)
    ids, p, coverage = camera.predict(*observation)
    assert len(ids) == len(set(ids)) == len(x) - 1 and len(x) - 3 not in ids
    np.testing.assert_allclose(p.sum(-1), 1, atol=2e-6)
    probs = []
    for key in ["inspection-focus", "inspection-context", "inspection"]:
        k, post, seen = Inspector(root / key / "surface.onnx").predict(*observation)
        np.testing.assert_array_equal(ids, k)
        np.testing.assert_array_equal(coverage, seen)
        probs.append(post)
    scores = np.stack(probs)
    expert = np.argmax(scores[..., INDEX[Land.WATER]], axis=0)
    np.testing.assert_allclose(p, scores[expert, np.arange(len(ids))], atol=1e-7)


def test_diagnostics_keep_even_the_false_turn_and_each_missed_vote():
    folder = ROOT / "reports/hydro"
    stored = json.loads((folder / "gate-audit.json").read_text())
    cases = stored["cases"]
    keys = set()
    for panel in ("ensemble", "new-ensemble"):
        trials = json.loads((folder / (panel + ".json")).read_text())
        for name, v in trials["pairs"].items():
            for side, r in v.items():
                if r["passed"]:
                    continue
                key = f"{panel}/{name}/{side}"
                keys.add(key)
                q = cases[key]
                assert q["trace_sha256"] == r["archive"]
                assert q["outcome"] == r["outcome"]
                steps = [q["three"][k] for k in stored["layers"]]
                assert steps == sorted(steps, reverse=True)
                assert (q["diagnostic"] == "unexpected_cue") == (r["outcome"] == "false_turn")
    assert set(cases) == keys
