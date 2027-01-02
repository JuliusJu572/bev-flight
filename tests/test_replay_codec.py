"""Round-trip measured cells including negative terrain and large ID deltas."""

import base64
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from bevflight.replay_codec import pack_layers, pack_maps, restore_layers


def sample():
    maps = []
    for i in range(6):
        ids = [0, 1, 2, 91_012, 91_013] if i != 2 else [2, 3, 4]
        maps.append(
            dict(
                time=i,
                new=1,
                bytes=282,
                update=[
                    [j, (10 * i - 52) / 10, (258 - 10 * i) / 10, 3, int(i > 3)]
                    for j in reversed(ids)
                ],
                remove=[3, 4] if i == 3 else [],
                visible=[0, 2, 91_012, 91_013] if i != 2 else [2, 4],
                air=[[n, (2 + 10 * i) / 10] for n in ids[::2]] if i % 2 else [],
                evidence=base64.b64encode(
                    bytes((v + 29 * i) % 256 for v in range(len(ids) * 11))
                ).decode(),
                band=base64.b64encode(bytes((254 + i) % 256 for _ in ids)).decode(),
            )
        )
    return dict(grid=dict(width=401, height=321), maps=maps)


def test_web_columns():
    original = sample()
    encoded = pack_maps(original)
    assert original == sample()
    assert encoded["map_columns"] and all("update" not in f for f in encoded["maps"])
    original["maps"][0]["band"] = None
    assert pack_maps(original) is original


@pytest.mark.skipif(
    not shutil.which("node"), reason="optional browser codec cross-check uses Node 20+"
)
@pytest.mark.parametrize("make, pack", [(sample, pack_maps), (lambda: log(), pack_layers)])
def test_player_decodes_the_measurements(make, pack):
    if int(subprocess.check_output(["node", "-p", "process.versions.node.split('.')[0]"])) < 20:
        pytest.skip("requires DecompressionStream")
    original = make()
    encoded = pack(original)
    source = (Path(__file__).parents[1] / "src/bevflight/maps.js").read_text("utf8")
    source += '\nconst d=JSON.parse(require("fs").readFileSync(0,"utf8"));restoreMaps(d).then(()=>console.log(JSON.stringify(d)))'
    result = subprocess.run(
        ["node", "-e", source],
        input=json.dumps(encoded),
        text=True,
        capture_output=True,
        check=True,
        timeout=12,
    )
    assert json.loads(result.stdout) == original


def test_out_of_range():
    d = sample()
    d["maps"][0]["update"][0][1] = 3276.8
    with pytest.raises(ValueError, match="decimetre"):
        pack_maps(d)


def log():
    return dict(
        grid=dict(width=2, height=2),
        truth=dict(
            ground=[-3276.7, 3276.7, -3.4, -13.8],
            top=[3276.7, 3276.7, 10.0, 89.0],
            cost=[0.0, 15.24, -4.9, 3.6],
            labels=[12, 3, 2, 1],
            metadata="retained",
        ),
        ticks=[[v, None, 0.0001] + list(range(16)) for v in [214748.3647, -214748.3647, None, 0]],
        dynamics=[[-11.1445, 3.1, None, -1.0003, 0.1, 1, 2, 3, 4, i] for i in range(4)],
    )


def test_terrain_control_and_nulls():
    original = log()
    encoded = pack_layers(original)
    assert "layers" in encoded and "ticks" not in encoded
    assert restore_layers(encoded) == log() == original
    encoded["layers"]["rows"] -= 1
    with pytest.raises(ValueError, match="length"):
        restore_layers(encoded)


def test_arbitrary_precision_preserved():
    data = log()
    data["truth"]["cost"][0] = 2.9999
    assert pack_layers(data) is data
    data = log()
    data["ticks"][0].pop()
    data["dynamics"][0].append(0)
    assert pack_layers(data) is data


def test_shared_script_and_styles(tmp_path):
    from bevflight.report import web_shell

    source = Path(__file__).parents[1] / "src/bevflight/replay.html"
    data = source.read_text(encoding="utf8")
    page = web_shell(data, tmp_path)
    assert "player.js?v=" in page and "player.css?v=" in page
    assert "startReplay(__FLIGHT_DATA__)" in page
    assert "__FLIGHT_DATA__" not in (tmp_path / "player.js").read_text()
    assert web_shell(data, tmp_path) == page
    assert web_shell(data.replace("__MAPS_JS__", "another version"), tmp_path) != page
