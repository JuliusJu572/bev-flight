"""Bilingual post-flight comparisons of the four landmark policies."""

from __future__ import annotations

import json

from .evidence import load
from .layout import ASSETS, ROOT, Article

METHODS = ("aerial", "survey", "registered", "topology")
FAMILIES = ("building", "tree", "road", "water", "sequence", "absent")
AREAS = ("review", "outer", "valley", "east")


def score(group, m):
    return f"{group[m]['passed']}/{group['n']}"


def tables(data, t):
    labels = t(["复核区", "外围区", "河谷", "东区"], ["Reviewed", "Outer", "Valley", "East"])
    summary = []
    for name, area in zip(labels, AREAS, strict=True):
        d = data[area]
        if d["requests"] != 144 or d["starts"] != 144 or d["positive"]["n"] != 120:
            raise ValueError("unexpected request count")
        pair = [score(d["positive"], m) + " · " + score(d["groups"]["absent"], m) for m in METHODS]
        summary.append([name, *pair])
    east = data["east"]
    groups = east["groups"]
    labels = t(
        ["建筑", "树木", "道路", "水体", "三次转向", "无目标停下"],
        ["Building", "Tree", "Road", "Water", "Three turns", "Stop if absent"],
    )
    details = []
    for name, k in zip(labels, FAMILIES, strict=True):
        g = groups[k]
        d = g["aerial_to_topology"]
        details.append(
            [name, *(score(g, m) for m in METHODS), f"+{d['recovered']} / −{d['lost']}"]
        )
    return summary, details


def read_stats():
    data = load("cue-statistics")
    audit = load("cue-exhibits")
    if audit["count"] != data["pooled"]["requests"] or audit["count"] != 576:
        raise ValueError("missing cue exhibits")
    for scope in AREAS:
        for m in METHODS:
            row = audit["summary"][scope][m]
            d = data[scope]
            if (
                row["positive"] != 120
                or row["negative"] != 24
                or row["passed"] != d["positive"][m]["passed"]
                or row["stopped"] != d["groups"]["absent"][m]["passed"]
                or row["unsafe"] != d["all"][m]["unsafe"]
            ):
                raise ValueError("report and web replay disagree")
    return data


def evidence():
    a = load("active/north")["cases"]["road-08"]
    b = load("canton/north")["cases"]["road-08"]
    false = load("canton/west")["cases"]["absent-01"]
    if (
        a["request"] != b["request"]
        or a["end"] != b["end"]
        or a["legs"][0]["time"] != b["legs"][0]["time"]
        or not a["reference_distance_m"] > 10
        or b["reference_distance_m"] > 10
        or not false["legs"]
    ):
        raise ValueError("wrong example")
    return a, b, false


def conclusion(data, t):
    d = data["east"]
    failed = [
        name
        for name, k in zip(
            t(
                ["建筑", "树木", "道路", "水体", "连续转向", "停下"],
                ["buildings", "trees", "roads", "water", "chained turns", "absent controls"],
            ),
            FAMILIES,
            strict=True,
        )
        if d["groups"][k]["topology"]["passed"] < 22
    ]
    bad = d["all"]["topology"]["unsafe"]
    if not failed and not bad:
        return t(
            "东区六组都超过 90%，这一轮没有检出物理违规。",
            "All six groups exceeded 90% in the east with no flagged physical violations.",
        )
    return t(
        ("未超过 90% 的组有" + "、".join(failed) + "。" if failed else "")
        + f"物理违规 {bad} 次，整组未通过。",
        ("Groups at or below 90% include " + ", ".join(failed) + ". " if failed else "")
        + f"Physical violations came to {bad}. The panel missed its acceptance target.",
    )


def commands(a: Article):
    t = a.t
    data = read_stats()
    first, east = tables(data, t)
    test = data["east"]
    old, new, negative = evidence()
    a.h3(
        t(
            "两架飞机在同一秒转弯，为什么只有一架通过？",
            "Two identical turns, only one correct cue",
        )
    )
    when = old["legs"][0]["time"]
    gap = old["reference_distance_m"]
    fixed = new["reference_distance_m"]
    a.p(
        t(
            f"在北侧的第八条道路指令里，飞机要在看到道路后左转飞 170 m，再右转飞 150 m。两个版本都在第 {when:g} 秒转向，最后停在同一点。但第一版认定的格离最近的参考道路还有 {gap:.1f} m，第二版的偏差是 {fixed:g} m。只检查终点就会漏掉这个错误。回放中把地图切到叠加模式，白线圈出评分时使用的区域。",
            f"The eighth road command in the north asked for 170 m to the left on seeing a road, then 150 m to the right. Both controllers turned at {when:g} s and ended in the same place. The first lock lay {gap:.1f} m from the closest mapped road. The second lay {fixed:g} m away. An endpoint check alone would miss this error. Select Both in the replay to see the reference outlines.",
        )
    )
    a.links(
        (
            t("对照两次确认", "Compare the road locks"),
            f"web/cues.html?case=north-road-08&lang={a.lang}",
        ),
        (
            t("检查一次误转", "Review a false turn"),
            f"web/cues.html?case=west-absent-01&map=survey&lang={a.lang}",
        ),
        (
            t("下载全部配对证据", "Download all matched evidence"),
            f"{ASSETS}/bev-flight-landmark-audit.zip",
        ),
    )
    a.p(
        t(
            "我保留同一架 Lite 飞行器、五帧记忆和三个不同位置的确认要求，分别改变它可以怎样利用地面信息。A 用航片训练的分类图。B 对道路和水体取州地籍覆盖支持分的 80%，加航片的 20%。建筑和树木保持原样。外部地图可以指引云台和改变候选格的分数，无法替代一次机载观测。",
            "The Lite simulator, five-frame memory and three distinct viewpoints are fixed. A uses classes predicted from an orthophoto. For roads and water, B combines 80% canton land-cover support with 20% aerial evidence. Building and tree checks stay unchanged. A map can steer the camera and change a cell's score. Every vote still requires a live observation.",
        )
    )
    base = data["outer"]["positive"]["aerial_to_survey"]
    a.p(
        t(
            f"在外围的 120 条正向指令中，B 比 A 挽回了 {base['recovered']} 条，也丢了 {base['lost']} 条。另有 {data['outer']['groups']['absent']['survey']['errors'].get('false_turn', 0)} 条无目标任务误转。西侧的第一条停止对照在第 {negative['legs'][0]['time']:g} 秒跟错了水体，确认格与评分标注相距 {negative['reference_distance_m']:.1f} m。两套地理产品会收录不同宽度的水道，采集时间也有差异。单靠这次对照无法判定哪一张图更符合现场。",
            f"Across 120 positive requests on the outer panel, B recovered {base['recovered']} cases and lost {base['lost']} relative to A. It also made {data['outer']['groups']['absent']['survey']['errors'].get('false_turn', 0)} false turns on absent controls. On the first west control the turn fired at {negative['legs'][0]['time']:g} s, with a lock {negative['reference_distance_m']:.1f} m from the scoring mask. Products can map waterways of different widths and dates. This comparison cannot establish which one represents current conditions better.",
        )
    )
    fit = json.loads((ROOT / "examples/zurich/registration/training.json").read_text())
    a.p(
        t(
            f"C 训练了一个 {fit['parameters']:,} 参数的小卷积网络，输入是每格七类用地的面积占比，输出两套地图对道路、水体和其他类别的一致程度。用 {len(fit['fit'])} 个训练街区拟合，在另外 {len(fit['calibration_tiles'])} 块上选轮次。ONNX 文件只有 {fit['bytes'] / 1024:.1f} KiB。这个数字只算校正模块。",
            f"C learns to reconcile land-cover conventions. A {fit['parameters']:,}-parameter convolutional network takes seven area fractions per cell and predicts agreement with road, water and other labels. It was fitted on {len(fit['fit'])} training tiles and selected using {len(fit['calibration_tiles'])} other tiles. The {fit['bytes'] / 1024:.1f} KiB ONNX file covers just this correction.",
        )
    )
    a.p(
        t(
            "D 把水体作为连通区域来判断。对细水道看整段的一致程度，避免把孤立的高分当成整条河的证据。对池塘还考虑面积。看屋顶时，用附近几格的实测顶高判断这里是否有一块高于周围的平面，再调整斜视图的建筑分数。独立的屋顶轮廓还能帮忙复核。D 沿用 C 的道路处理，四版的树木判定都一样。树冠、桥面也可能像屋顶，这仍是近似。",
            "D evaluates connected water regions. It averages agreement along a channel so that a single strong response cannot vouch for the entire stream. It also accounts for pond area. On roof requests, a locally raised plateau in measured heights boosts the oblique building odds. A separate roof footprint can corroborate a weak proposal. D keeps C's road logic. All four versions share the tree check. Canopies and bridges can also look like raised roofs.",
        )
    )
    a.table(
        t(
            "每格依次为飞完指令和正确停下。两项分开计分。",
            "Command completions and correct stops have separate denominators",
        ),
        t(
            ["范围", "A 航片", "B 地籍", "C 校正", "D 连通性"],
            ["Area", "A Aerial", "B Survey", "C Learned", "D Topology"],
        ),
        first,
    )
    a.p(
        t(
            "同一批任务换配置复飞，不能把复飞次数当成独立样本。前三批都给过算法反馈，包括河谷里的两次建筑漏检。最后才在苏黎世东侧留出一个连续 2 × 4 km 区域。四套规则、模型、出发条件和评分事先固定。东区有 144 个不同起点，其中 72 次改变了曝光和噪声。仿真器的联邦矢量弱标签只供出题和评分。州地籍与它是不同产品，但可能共享部分测绘来源。",
            "Repeating a request under another policy does not add an independent sample. All three earlier regions informed development, including two missed roofs in the valley. I reserved a contiguous 2 × 4 km block in the east for a last transfer test. The rules, models, launches and scoring were fixed first. The east has 144 distinct starts, 72 with exposure and noise changes. Federal vector labels are used for request design and scoring here. Canton and federal products may share underlying surveys.",
        )
    )
    a.table(
        t(
            "东区 · 每类 24 条，最后一列比较 D 相对 A 挽回和损失的条数",
            "East · 24 requests per family. Last column counts gains and losses from A to D",
        ),
        t(
            ["任务", "A", "B", "C", "D", "挽回 / 损失"],
            ["Request", "A", "B", "C", "D", "Gains / losses"],
        ),
        east,
    )
    delta = test["positive"]["aerial_to_topology"]
    lo = min(delta["without_tile_pp"].values())
    hi = max(delta["without_tile_pp"].values())
    a.p(
        conclusion(data, t)
        + t(
            f" 东区正向指令由 A 换成 D，完成率变化 {delta['pp']:+.1f} 个百分点。轮流去掉一个街区重算，变化范围为 {lo:+.1f} 到 {hi:+.1f} 个百分点。这只检验对选区的敏感程度，不是统计置信区间。地图支持分也没有经过实地概率校准。",
            f" Changing A to D moved positive completion in the east by {delta['pp']:+.1f} points. Omitting one tile at a time gives a range of {lo:+.1f} to {hi:+.1f} points. This measures sensitivity to tile choice. It provides no statistical confidence bounds or field calibration of the scores.",
        )
    )
    a.code(
        "bevflight survey --case water-01 --lang "
        + a.lang
        + " \\\n  --cover examples/zurich/survey-map \\\n  --registration examples/zurich/registration/registration.onnx \\\n  --topology --out runs/connected"
    )
    a.links(
        (t("核对东区输入", "Frozen east inputs"), "reports/east/protocol.json"),
        (t("逐条对照", "Matched requests"), "reports/cue-statistics.csv"),
        (t("按速度与光照分组", "Speed and lighting groups"), "reports/cue-statistics.json"),
        (t("水道与屋顶规则", "Component and roof logic"), "src/bevflight/vision/topology.py"),
        (t("州地籍原始说明", "Canton source"), "https://geolion.zh.ch/geodatensatz/1485"),
    )
