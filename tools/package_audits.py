"""Pack replay evidence without publishing private caches or executable binaries.

All inputs are enumerated from the scored run. Each ZIP has a stable central
directory and a file manifest. Use --check to compare a published bundle to
the reports, without access to a private training cache.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

from distribute import BASE, VERSION, digest

REPORTS = BASE / "reports"
TITLES = {
    "landmark-audit": "landmarks",
    "water-words": "water",
    "sweeps": "sweeps",
    "extended": "extended",
    "onboard": "onboard",
}
ORIGIN = "https://github.com/JuliusJu572/bev-flight"
NOTICE = f"""BEV Flight v{VERSION} · Zürich · Simulation only / 仅供仿真研究
Maps, survey and imagery ©swisstopo. Additional land cover ©Kanton Zürich,
GIS-ZH, Amtliche Vermessung (AV 401.1). Retain source credit. Weak labels
can be incorrect or stale. These are not instructions for real flight.
地图和航片 ©swisstopo，部分地表覆盖来自苏黎世州 GIS-ZH。请保留来源。
本项目的自定义非商业许可只约束原创材料，第三方地理数据各自的条款继续有效。
Original code and modelling contributions use the custom source-available
license in LICENSE. Third-party data retain their own terms.
Source / 源码   {ORIGIN}/tree/v{VERSION}
Inputs / 数据   {ORIGIN}/blob/v{VERSION}/DATA.md
Notices / 署名  {ORIGIN}/blob/v{VERSION}/THIRD_PARTY.md
Commands / 复现 {ORIGIN}/blob/v{VERSION}/EXPERIMENTS.md
The SHA256SUMS file lists the uncompressed contents below this directory.
"""
INSTRUCTIONS = {
    "onboard": """Open Zurich-RGB-Building.html or Zurich-RGB-Pond.html to inspect lossless detector
inputs, hashes and the individual rays. Those two files reconstruct the original
RGB from the logged poses and check the detector hashes. Run python3 check_ports.py .
to check five extra recordings made with the live surface head. Each rgb/*.rgb
file is a front 480x480x3 RGB8 image followed immediately by the down image.
The same bytes are stored only once. locate.json includes the SHA-256 values.
在 Zurich-RGB-Building.html 和 Zurich-RGB-Pond.html 中可以查看两次飞行的
前视与下视原始像素。这些图按记录的位姿重建，并与检测进程的摘要逐对核对。
另有五次在线复跑，输入直接留存。运行 python3 check_ports.py . 复核。这些复跑
仍然只涉及同两次起飞条件。水面复跑使用了单独标注的巡测与州地类辅助。
Open Zurich-Onboard-Adaptive.html at 5 s. Compare the right-hand camera
feeds with the body coordinates. In Zurich-Onboard-Lake.html seek to 10 s.
There were zero accepted box rays in the latter example. The source layer
codes this small pond as lake. See reprojection.json for the measurements.
Run python3 check_landmark.py . --pixels to reproduce all body coordinates.
This independent check only requires Python 3.10 or later. No training,
map, detector, network or third-party library is needed.
Each directory holds 10 Hz states, reference commands, the complete search,
per-shutter RGB checksums when YOLO ran, and the accepted pixel evidence.
The evidence comes from two unique requests with repeat trials. The rigid
cameras use simulated sparse range and noisy visible surface observations.
Run tools/live_reprojection.py on the original run tree to rebuild the
independent audit. No detector weights, private paths or training caches.
双击两个网页，分别跳到第 5 秒和第 10 秒。建筑案例有检测框支持，后者靠前视
多帧语义与测距。源图将这一小片池塘归入湖类。每个文件夹是一份在线飞行记录。
五次运行只对应两条不同指令。统计时不可重复计数。
进入解压后的 onboard 目录，运行 python3 check_landmark.py . --pixels
只需 Python 3.10 以上标准库即可复算投影与机体位置。语义正确性还需单独检查。
""",
    "landmark-audit": """Open Zurich-Landmark-Audit.html. Keep cues/ beside it. All 576 original
requests have four matched trials. The replay includes failures and
absent-target controls. The same start replayed four times counts once.
本地打开 Zurich-Landmark-Audit.html，保留同级 cues 文件夹。
""",
    "water-words": """Open Zurich-Water-Words.html to compare 144 pairs over two launch panels.
Zurich-Pool-Turns.html gives a full 3D replay for the second panel's pool-04.
Each water-pairs/ entry has the pre-grade record and a gzip JSON file.
track contains [t,x,y,z,yaw,vx,vy,vz] at 10 Hz in seconds, metres and radians.
proof holds camera WebPs, pixel projections and scores. revisions are A* plans.
For command strings and final grades see reports/hydro/ in the repository.
两个网页可以直接双击打开。压缩日志另保留了机载图像、投影、轨迹和每次规划。
""",
    "sweeps": """Open Zurich-Mapping-Flights.html. sweeps/ holds original camera mosaics,
noisy measured column tops, counts, 10 Hz positions and shutter information.
One 45-tile acquisition set per method and a separate, one-tile pilot.
The first-sighting/ arrays give camera indices for the initial survey.
sweep-flights/ keeps every 10 Hz point, dynamics, metrics and planning event
in the downstream experiment. It omits the redundant 3D city, camera feeds
and map snapshots. See src/bevflight/report.py for display column meanings.
Extract the three folders into runs/ to rebuild the interactive view.
双击网页可对照测绘航迹和后续任务。重建时请将三个数据目录解压到 runs/。
""",
    "extended": """Open Zurich-Route-Challenge.html to explore the 288 new mission pairs.
guarded/20/ covers sixteen 1 km tiles. tracks/ contains all four arms.
standard and heading use every task. local and aerial rerun follow tasks only.
state contains 10 Hz ENU samples. Units are seconds, metres and radians.
The names of all 21 columns are in protocol.json under recipe.columns.
plans columns are time, expanded nodes and the three C2 join errors.
memory is sensor time, live map bytes and newly observed cell count.
The matching report rows are JSON. Never load a reference label as a sensor.
双击网页查看新增的 288 项任务。每条记录含状态量、控制请求、重规划事件和地图内存。
""",
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


class Writer:
    def __init__(self, z, root):
        self.zip = z
        self.root = root + "/"
        self.index = {}

    def add(self, name, data, expected=None):
        name = str(name)
        if (
            name in self.index
            or name.startswith("/")
            or ".." in PurePosixPath(name).parts
            or "\\" in name
            or name.endswith(".DS_Store")
        ):
            raise ValueError("unsafe or duplicate member " + name)
        binary = data.read_bytes() if isinstance(data, Path) else data
        check = sha(binary)
        if expected and check != expected:
            raise ValueError("changed evidence " + name)
        self.index[name] = check
        info = ZipInfo(self.root + name, (2027, 1, 1, 0, 0, 0))
        info.external_attr = 0o100644 << 16
        compressed = Path(name).suffix in (".npz", ".jpg", ".gz")
        self.zip.writestr(info, binary, compress_type=ZIP_STORED if compressed else ZIP_DEFLATED)


def start(w, name):
    w.add("START.txt", (NOTICE + "\n" + INSTRUCTIONS[name]).encode())
    for path in ("LICENSE", "DECLAUDE.md", "LICENSES/zh-CN.md", "LICENSES/MIT-v0.1.0.txt"):
        w.add(path, BASE / path)


def landmarks(w, a):
    root = a.players / "landmarks"
    for key in ("Zurich-Landmark-Audit.html", "files.json"):
        w.add(key, root / key)
    manifest = read(root / "files.json")
    if len(manifest) != 631:
        raise ValueError("expected all requests and tiles")
    for k, h in sorted(manifest.items()):
        name = "cues/" + k + ".js"
        w.add(name, root / name, h)


def water_records():
    folder = REPORTS / "hydro"
    for variant, h in read(folder / "exhibits.json")["results"].items():
        path = folder / (variant + ".json")
        if digest(path) != h:
            raise ValueError("stale word results")
        for name, pair in read(path)["pairs"].items():
            for side, row in pair.items():
                yield "water-pairs/" + variant + "/" + name + "-" + side + ".json", row


def water(w, a):
    for name in ("Zurich-Water-Words.html", "Zurich-Pool-Turns.html"):
        w.add(name, a.players / name)
    for name, r in water_records():
        record = read(a.storage / name)
        if any(r[k] != v for k, v in record.items()):
            raise ValueError("ungraded trace does not match the grade")
        w.add(name, a.storage / name)
        w.add(name + ".gz", a.storage / (name + ".gz"), r["archive"])


def recording(w, folder, name, row, *, history=False):
    data = read(folder / name / "log.json")
    if data["row"] != row["row"] or data["key"] != name.name:
        raise ValueError("wrong mapping sortie " + str(name))
    for leaf, field in [
        ("log.json", None),
        ("mosaic.jpg", "rgb_sha256"),
        ("returns.npz", "range_sha256"),
        ("first.npz", "first_sha256"),
    ]:
        if field and field not in row:
            if leaf == "first.npz":
                continue
            raise ValueError("missing ground sample")
        w.add(name / leaf, folder / name / leaf, None if not field else row[field])
    if history:
        extra = Path("first-sighting") / (name.name + ".npz")
        w.add(extra, folder / extra)


def compact(f):
    """Keep raw telemetry and evaluated curves. No reprediction, no frame thinning."""
    with gzip.open(f, "rt") as stream:
        r = json.load(stream)
    for key in ("maps", "truth", "feeds"):
        del r[key]
    return gzip.compress(
        json.dumps(r, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode(),
        mtime=0,
        compresslevel=6,
    )


def sweeps(w, a):
    name = "Zurich-Mapping-Flights.html"
    w.add(name, a.players / name)
    folder = REPORTS / "sweeps"
    for key, r in read(folder / "pilot.json").items():
        recording(w, a.storage, Path("sweeps/pilot") / key, r)
    for part in ("", "rolling", "guarded/20", "guarded/12", "guarded/8"):
        for panel in ("train", "district", "expansion"):
            for key, r in read(folder / part / (panel + ".json")).items():
                recording(w, a.storage, Path("sweeps") / part / key, r, history=not part)
            if panel == "train":
                continue
            for arm in (("local", "cells") if not part else ()) + ("rgb", "relief", "transfer"):
                scores = read(folder / part / "flights" / panel / (arm + ".json"))["cases"]
                for key, r in scores.items():
                    file = Path("sweep-flights") / part / panel / arm / (key + ".json")
                    if r != read(a.storage / file):
                        raise ValueError("wrong downstream trial")
                    w.add(file, a.storage / file)
                    movie = file.with_suffix(".json.gz")
                    w.add(movie, compact(a.storage / movie))
            print("packed", part or "original", panel, len(w.index), flush=True)


def extended(w, a):
    name = "Zurich-Route-Challenge.html"
    w.add(name, a.players / name)
    folder = REPORTS / "extended"
    for name in ("protocol.json", "tasks.json"):
        w.add(name, folder / name)
    for area in ("valley", "east"):
        for key, r in read(folder / (area + "-patrol.json")).items():
            recording(w, a.storage / "extended", Path("guarded/20") / key, r)
    for arm in ("heading", "standard", "local", "aerial"):
        for key, r in read(folder / (arm + ".json"))["cases"].items():
            file = Path("tracks") / arm / (key + ".json")
            src = a.storage / "extended" / file
            if read(src) != r:
                raise ValueError("different first pass")
            w.add(file, src)
            w.add(file.with_suffix(".npz"), src.with_suffix(".npz"), r["trace_sha256"])


ONBOARD = {
    "baseline": "rig-live-pair-mps",
    "adaptive": "live-adaptive-pair-mps",
    "adaptive-cpu": "live-adaptive-pair-cpu",
    "named": "live-named-mps",
    "dense": "demo-temporal",
}


def onboard_index():
    report = REPORTS / "paired/reprojection.json"
    rows = read(report)["trials"]
    if set(rows) != set(ONBOARD) or not all(t["strict"] for t in rows.values()):
        raise ValueError("unexpected flight selection")
    yield "reprojection.json", digest(report)
    for k, directory in ONBOARD.items():
        for name, h in rows[k]["hashes"].items():
            if Path(name).name != name or Path(name).suffix not in (".json", ".csv"):
                raise ValueError("unexpected online record")
            yield directory + "/" + name, h


def camera_files():
    folders = {
        "compact": "pupil-frames-trace",
        "boxed": "pupil-frames-pair",
        "small": "small-pair",
        "named": "pupil-frames-typed-hybrid",
        "typed-control": "pupil-frames-typed-dense",
    }

    report = REPORTS / "paired/locate.json"
    yield "locate.json", report, digest(report)
    inputs = REPORTS / "paired/inputs.json"
    yield "inputs.json", inputs, digest(inputs)
    checker = BASE / "tools/check_ports.py"
    yield checker.name, checker, digest(checker)
    for row in read(inputs)["examples"].values():
        p = BASE / "docs/onboard" / ("rgb-" + row["source"] + ".html")
        yield row["file"], p, digest(p)
    kept = set()
    for key, row in read(report)["trials"].items():
        p = Path("locate-" + folders[key])
        for file, h in row["hashes"].items():
            if Path(file).name != file or Path(file).suffix not in (".json", ".csv"):
                raise ValueError("unsafe live file")
            yield "locate/" + key + "/" + file, p / file, h
        for i, f in enumerate(row["inputs"]):
            h = f["rgb"]
            if h not in kept:
                yield "rgb/" + h + ".rgb", p / "rgb" / f"{i:04d}.rgb", h
                kept.add(h)


def onboard(w, a):
    w.add("check_landmark.py", BASE / "tools/check_landmark.py")
    for name, file, h in camera_files():
        w.add(name, file if file.is_absolute() else a.storage / file, h)
    for name, h in onboard_index():
        source = REPORTS / "paired" if name == "reprojection.json" else a.storage
        w.add(name, source / name, h)
    for code in ("Flight", "Adaptive", "Lake"):
        filename = f"Zurich-Onboard-{code}.html"
        w.add(filename, a.players / filename)


def verify(path, name):
    root = TITLES[name] + "/"
    with ZipFile(path) as z:
        lines = z.read(root + "SHA256SUMS").decode().splitlines()
        lookup = {s[66:]: s[:64] for s in lines}
        if len(z.infolist()) != len(lookup) + 1 or set(z.namelist()) != {
            root + "SHA256SUMS",
            *(root + k for k in lookup),
        }:
            raise ValueError("unexpected, missing or duplicate file")
        for f, h in lookup.items():
            if sha(z.read(root + f)) != h:
                raise ValueError("corrupt asset " + f)
        if name == "landmark-audit":
            hashes = json.loads(z.read(root + "files.json"))
            if len(hashes) != 631 or any(
                lookup["cues/" + k + ".js"] != h for k, h in hashes.items()
            ):
                raise ValueError("missing landing evidence")
        elif name == "water-words":
            if sum(f.endswith(".json.gz") for f in lookup) != 1152:
                raise ValueError("missing water recordings")
            for k, r in water_records():
                if lookup[k + ".gz"] != r["archive"]:
                    raise ValueError("bad proof " + k)
        elif name == "sweeps":
            if (
                sum(f.endswith(".json.gz") for f in lookup) != 816
                or sum(f.endswith("mosaic.jpg") for f in lookup) != 226
                or sum(f.startswith("first-sighting/") for f in lookup) != 45
            ):
                raise ValueError("expected 226 surveys and 816 flight traces")
        elif name == "onboard":
            from check_landmark import read_bundle
            from check_ports import verify as verify_ports

            read_bundle(lambda k: z.read(root + k))
            verify_ports(lambda k: z.read(root + k))
            for file, _, h in camera_files():
                if lookup.get(file) != h:
                    raise ValueError("wrong input proof " + file)
            if lookup["check_landmark.py"] != digest(BASE / "tools/check_landmark.py"):
                raise ValueError("different coordinate checker")
            for key, value in onboard_index():
                if lookup.get(key) != value:
                    raise ValueError("unverified online record " + key)
            for code in ("Flight", "Adaptive", "Lake"):
                if f"Zurich-Onboard-{code}.html" not in lookup:
                    raise ValueError("missing offline viewer")
        elif name == "extended":
            if sum(f.startswith("tracks/") and f.endswith(".npz") for f in lookup) != 768:
                raise ValueError("missing flight dynamics")
            for arm in ("standard", "heading", "local", "aerial"):
                records = read(REPORTS / "extended" / (arm + ".json"))["cases"]
                for k, r in records.items():
                    if lookup[f"tracks/{arm}/{k}.npz"] != r["trace_sha256"]:
                        raise ValueError("wrong flight dynamics")
    print(name, len(lookup), path.stat().st_size, digest(path), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundles", nargs="+", choices=list(TITLES))
    p.add_argument("--storage", type=Path, default=BASE / "runs")
    p.add_argument("--players", type=Path, default=BASE / "runs/players")
    p.add_argument("--out", type=Path, default=BASE / "runs/dist")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    for name in a.bundles:
        path = a.out / ("bev-flight-" + name + ".zip")
        if a.check:
            verify(path, name)
            continue
        temp = path.with_suffix(".tmp")
        with ZipFile(temp, "w") as z:
            w = Writer(z, TITLES[name])
            start(w, name)
            {
                "landmark-audit": landmarks,
                "water-words": water,
                "sweeps": sweeps,
                "extended": extended,
                "onboard": onboard,
            }[name](w, a)
            sums = "".join(h + "  " + k + "\n" for k, h in sorted(w.index.items()))
            w.add("SHA256SUMS", sums.encode())
        verify(temp, name)
        temp.replace(path)


if __name__ == "__main__":
    main()
