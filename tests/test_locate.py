"""Camera-only runs are explicit. A prior and boxes require separate opt-ins."""

import pytest

pytest.importorskip("PIL")
from bevflight.locate_cli import earlier, mission, parse, parser


def test_default_is_live_and_prefers_development_calibration():
    settings = parse(parser(), [])
    assert settings.reader == "surface" and settings.mode == "dense"
    assert settings.frames and settings.prior is None
    _, request, name = mission(settings)
    assert name is None
    assert earlier(settings, request) == (None, None, None)
    assert not parse(parser(), ["--small", "path"]).frames
    assert parse(parser(), ["--small", "path", "--frames"]).frames
    assert not parse(parser(), ["--crops"]).frames


def test_detector_and_named_mission_independent():
    a = parse(parser(), ["--weights", "weights", "--named"])
    assert a.mode == "hybrid" and a.prior is None and a.frames
    _, request, name = mission(a)
    assert name and name.request == request
    assert parse(parser(), ["--weights", "w", "--mode", "pair"]).mode == "pair"


@pytest.mark.parametrize(
    "flags",
    [
        "--crops --frames",
        "--reader regions",
        "--reader registered --registration current",
        "--registration temporal --crops",
        "--registration geometry --small private-path",
        "--reader registered --frames",
        "--reader registered --crops",
        "--reader registered --prior context",
        "--reader reobserve",
        "--weights w --mode dense",
        "--mode pair",
        "--mode hybrid",
    ],
)
def test_inconsistent_provenance_is_an_error(flags):
    with pytest.raises(SystemExit):
        parse(parser(), flags.split())


def test_saved_exposures_are_lossless_and_ordered(tmp_path):
    import hashlib
    from types import SimpleNamespace

    import numpy as np

    from bevflight.optical_record import Recorded, checked, signature
    from bevflight.vision.rig_pair import Packet

    class Feed:
        def __init__(self):
            self.trace = []
            self.detector = SimpleNamespace(log=[])
            self.swap = False

        def paired(self, state, t, packet, common):
            self.trace.append(dict(t=t))
            raw = (packet.rgb[::-1] if self.swap else packet.rgb).tobytes()
            self.detector.log.append(dict(rgb=hashlib.sha256(raw).hexdigest()))

    class Reader(Recorded, Feed):
        pass

    img = np.random.default_rng(23).integers(0, 256, size=(2, 480, 480, 3), dtype=np.uint8)
    v = np.zeros(7)
    packet = Packet(img, np.ones((2, 12, 12)), v, v, v)
    sensor = Reader(folder=tmp_path)
    sensor.paired(None, 0, packet, None)
    rows = list(checked(tmp_path, sensor.inputs, sensor.detector.log))
    assert (
        rows == [img.tobytes()] and sensor.inputs[0]["down"] == hashlib.sha256(img[1]).hexdigest()
    )
    with pytest.raises(ValueError, match="synchronized"):
        signature(rows[0][:-1], 0)
    sensor.swap = True
    with pytest.raises(ValueError, match="consume"):
        sensor.paired(None, 1, packet, None)
    (tmp_path / "0000.rgb").write_bytes(img[::-1].tobytes())
    with pytest.raises(ValueError, match="different exposure"):
        list(checked(tmp_path, sensor.inputs, sensor.detector.log[:1]))


def test_typed_region_study_has_no_silent_map_or_boxes():
    flags = ["--named", "--reader", "regions", "--registration", "temporal"]
    a = parse(parser(), flags)
    assert a.mode == "dense" and a.frames and a.prior is None and a.small is None
    _, request, name = mission(a)
    assert name.kind == "lake" and earlier(a, request) == (None, None, None)
