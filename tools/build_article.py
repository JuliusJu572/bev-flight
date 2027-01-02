"""Render the Chinese and English project reports and interactive articles."""

from __future__ import annotations

import argparse
from pathlib import Path

from article import (
    braking,
    closing,
    commands,
    controls,
    cues,
    districts,
    efficiency,
    evidence,
    follows,
    onboard,
    panels,
    registration,
    reprojection,
    survey_maps,
    sweeps,
    turns,
    water,
)
from article.layout import REPO, REV, ROOT, Article


def run(a: Article):
    t = a.t
    folder = ROOT / "examples/zurich"
    nbytes = sum(
        file.stat().st_size for k in ("compact", "mesh") for file in (folder / k).glob("*.onnx")
    )
    a.p(
        t(
            f"便携版的四份 ONNX 文件加起来约 {nbytes / 2**20:.2f} MiB。这只是模型文件，运行时内存还要包括相机、地图和推理库。图集和主成绩来自更大的 Large 配置。以下命令用便携版演示，轨迹会有差别。先准备 Python 3.10 或更高版本和能创建 OpenGL 上下文的环境。",
            f"The portable profile ships four ONNX files totalling {nbytes / 2**20:.2f} MiB. Runtime memory also includes the camera renderer, maps and inference library. The gallery and primary scores use Large. These commands use Portable, so paths may differ. Use Python 3.10 or newer and a working OpenGL context.",
        )
    )
    a.code(f"""git clone --depth 1 --branch {REV} {REPO}.git
cd bev-flight
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[city]'
bevflight zurich --scene grove --profile portable --lang {a.lang} --out runs/grove""")
    a.p(
        t(
            "双击 runs/grove/replay.html 即可离线查看。完整回放支持逐次跳转到重规划时刻、检查三轴曲线和回放前视及下视图。若编译器可用，安装本地 C 扩展能加速搜索。处理包与外部编码器的下载、显存预算和复测命令见实验说明。",
            "Open runs/grove/replay.html offline. The full player can jump between replans, inspect all three motion axes and replay the front and downward cameras. An optional native extension speeds up planning. The experiment guide covers the data package, encoders, memory budget and evaluation commands.",
        )
    )
    a.links(
        (t("在图集里选一条", "Pick a route"), "web/routes.html?lang=" + a.lang),
        (t("编辑任务", "Edit a mission"), "web/plan.html?case=grove&lang=" + a.lang),
        (t("复现实验", "Reproduce the results"), "EXPERIMENTS.md"),
        (t("下载发布包", "Release downloads"), f"{REPO}/releases/tag/{REV}"),
    )


def limits(a: Article):
    t = a.t
    a.links(
        (t("查看 21 次失败诊断", "Read all 21 diagnoses"), t("FAILURES.zh-CN.md", "FAILURES.md")),
        (t("逐项反事实记录", "Counterfactual logs"), "reports/failures.json"),
    )
    a.p(
        t(
            "这套代码只在仿真中闭环。地图按年更新，实景会变化。模拟器已知位姿和传感器参数，还提供有界测距。控制端是带速度滞后、加速度与加加速度限制的质点模型，每 0.1 秒积分一次。它没有动力系统、风场、实机接口或适航验证。不要把演示航线用于真实飞行。",
            "The loop runs entirely in simulation. The map is a historical survey and the world changes. Pose and calibration are known, and range error is bounded. A point mass with velocity lag, acceleration and jerk limits is integrated every 0.1 seconds. There is no propulsion model, wind, aircraft interface or airworthiness validation. Do not use the demo routes for real flight.",
        ),
        "note",
    )


def license_note(a: Article):
    t = a.t
    a.p(
        t(
            "自 v0.2.0 起，原创部分使用自定义非商业源码可用许可。禁止军事用途和为 Claude 训练。分发或提供网络服务时须按相同许可提供相应源码。旧版已授出的 MIT 权利和第三方材料各自的授权继续有效。地图与航片 ©swisstopo。部分实验还使用了苏黎世州 GIS-ZH 的 AV 401.1 地表覆盖数据。可选的 Depth Anything V2 权重单独获取。",
            "Original contributions from v0.2.0 use a custom noncommercial source-available license. Military uses and training Claude are prohibited. Redistribution and network service require corresponding source under the same license. Existing MIT grants and third-party terms remain in place. Maps and imagery ©swisstopo. Selected studies also use AV 401.1 land cover from Kanton Zürich, GIS-ZH. Optional Depth Anything V2 weights are obtained separately.",
        ),
        "licenseBox",
    )
    a.links(
        (t("许可说明", "License"), t("LICENSES/zh-CN.md", "LICENSE")),
        ("DeClaude", "DECLAUDE.md"),
        (t("第三方材料", "Third-party notices"), "THIRD_PARTY.md"),
    )


def build(dest, zh, draft):
    a = Article(zh)
    t = a.t
    docs = dest / "docs"
    gallery = None if draft else evidence.load("gallery")
    if not draft and (not (docs / "records.js").is_file() or len(gallery) != 69):
        raise ValueError("build all replays, catalog and records first")
    actions = {
        "flow": lambda: panels.flow(a),
        "collection": lambda: (
            evidence.collection(a)
            if not draft or (ROOT / "reports/collection.json").exists()
            else None
        ),
        "geometry": lambda: panels.geometry(a),
        "city": lambda: panels.city(a),
        "probe": lambda: panels.probes(a, gallery) if gallery else None,
        "band": lambda: panels.band(a),
        "cost": lambda: panels.cost(a),
        "cases": lambda: a.links(
            (t("最窄处怎么走", "Tight passage"), "case/grove"),
            (t("沿河对照", "River comparison"), "case/bend"),
            (t("避开屋顶", "Avoid roofs"), "case/campus"),
        ),
        "comfort": lambda: evidence.comfort(a, gallery),
        "pace": lambda: evidence.pace(a) if not draft else None,
        "bend-release": lambda: turns.release(a) if not draft else None,
        "course-recovery": lambda: turns.recovery(a) if not draft else None,
        "blind-bend": lambda: turns.blind_bend(a) if not draft else None,
        "road-link": lambda: turns.connection(a) if not draft else None,
        "tree-barrier": lambda: turns.trees(a) if not draft else None,
        "decisions": lambda: turns.turns(a) if not draft else None,
        "braking": lambda: braking.brake(a) if not draft else None,
        "handoff": lambda: follows.handoff(a) if not draft else None,
        "commands": lambda: commands.commands(a) if not draft else None,
        "cues": lambda: cues.commands(a) if not draft else None,
        "water": lambda: water.hydro(a) if not draft else None,
        "rig": lambda: onboard.live(a) if not draft else None,
        "witness": lambda: reprojection.witness(a) if not draft else None,
        "nouns": lambda: onboard.vocabulary(a) if not draft else None,
        "shore": lambda: onboard.shore(a) if not draft else None,
        "optical": lambda: onboard.perception(a) if not draft else None,
        "registered": lambda: closing.registered(a) if not draft else None,
        "ledger": lambda: closing.ledger(a) if not draft else None,
        "unseen": lambda: closing.unseen(a) if not draft else None,
        "matched": lambda: registration.geometry(a) if not draft else None,
        "governor": lambda: controls.governor(a) if not draft else None,
        "acquisition": lambda: controls.acquisition(a) if not draft else None,
        "survey-maps": lambda: survey_maps.chapter(a) if not draft else None,
        "sweeps": lambda: sweeps.mapping(a) if not draft else None,
        "districts": lambda: districts.districts(a) if not draft else None,
        "efficiency": lambda: efficiency.efficiency(a) if not draft else None,
        "transfer": lambda: evidence.transfer(a) if not draft else None,
        "search": lambda: a.links(
            (t("找红土网球场", "Find clay courts"), "case/zurich"),
            (t("找跑道体育场", "Find a stadium"), "case/stadium"),
            (t("没有找到", "Without a lock"), "case/negative"),
        ),
        "grounding": lambda: evidence.grounding(a),
        "vision": lambda: evidence.vision(a),
        "trials": lambda: panels.trials(a) if not draft else None,
        "outcomes": lambda: evidence.outcomes(a) if not draft else None,
        "deployment": lambda: evidence.deployment(a) if not draft else None,
        "recovery": lambda: evidence.recovery(a) if not draft else None,
        "stress": lambda: evidence.stress(a) if not draft else None,
        "limits": lambda: limits(a),
        "run": lambda: run(a),
        "license": lambda: license_note(a),
    }
    source = ROOT / "tools/article" / (a.lang + ".txt")
    blocks = source.read_text(encoding="utf8").strip().split("\n\n")
    for i, block in enumerate(blocks):
        if block.startswith("@"):
            a.block = block[1:]
            actions.pop(a.block)()
            a.block = None
        elif block.startswith("## "):
            a.h2(block[3:])
        elif block.startswith("### "):
            a.h3(block[4:])
        elif block.startswith("> "):
            a.p(block[2:], "note")
        else:
            a.p(block, "lede" if i == 0 else "")
    if actions or len(a.toc) != 7:
        raise ValueError(f"missing content in {a.lang} {list(actions)}")
    a.render(dest, docs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--draft",
        type=Path,
        help="preview the prose in a separate directory before new flight logs are available",
    )
    args = p.parse_args()
    if args.draft and args.draft.resolve() == ROOT:
        p.error("preview needs its own output directory")
    for zh in (True, False):
        build(args.draft or ROOT, zh, bool(args.draft))


if __name__ == "__main__":
    main()
