"""Matched noun substitution, scored against typed reference footprints."""

from __future__ import annotations

import hashlib
import math

from .evidence import load
from .layout import ASSETS, ROOT, Article


def results(t):
    index = load("hydro/exhibits")
    labels = t(
        [
            "忽略名词",
            "分类地籍",
            "相机微调",
            "连通形状",
            "附近地物",
            "三头择优",
            "新起点 · 附近地物",
            "新起点 · 三头择优",
        ],
        [
            "Ignore noun",
            "Typed map",
            "Fine-tuned camera",
            "Components",
            "Context",
            "Three heads",
            "New · Context",
            "New · Three heads",
        ],
    )
    rows = []
    count = 0
    for label, (key, expected) in zip(labels, index["results"].items(), strict=True):
        report = ROOT / f"reports/hydro/{key}.json"
        if hashlib.sha256(report.read_bytes()).hexdigest() != expected:
            raise ValueError(f"water report mismatch in {key}")
        summary = load("hydro/" + key)["summary"]
        groups = summary["by_scene"]
        s = summary["overall"]
        n = s["n"]
        if n != 72 or summary["safe"] != 2 * n or summary["contacts"]:
            raise ValueError("check frame count and physical outcomes")
        count += 2 * n
        rows.append(
            [
                label,
                s["asked"]["pass"],
                s["foil"]["pass"],
                *(groups[k]["both"] for k in ("river", "lake", "pool")),
                s["both"],
            ]
        )
    trials = load("hydro/new-ensemble")["pairs"]
    before = load("hydro/pairs")
    after = load("hydro/new-launches")
    gap = min(
        math.dist(r["asked"]["start"][:2], q["asked"]["start"][:2])
        for r in before.values()
        for q in after.values()
        if r["asked"]["tile"] == q["asked"]["tile"]
    )
    failures = load("hydro/gate-audit")["cases"]
    if count != index["flights"] or index["pairs"] != 144 or gap < 55 or len(failures) != 12:
        raise ValueError("water experiment size or separation changed")
    return rows, trials, gap, failures


def hydro(a: Article):
    t = a.t
    rows, trials, gap, failures = results(t)
    rec = load("hydro/original")["pooled"]
    v = rec["topology"]
    a.h3(t("“看见河流右转”，水池也算吗？", "Would a pool trigger a river turn?"))
    a.p(
        t(
            f"我把前面 96 条水体指令拆开复核，发现题目有歧义。提示词说的是河流，打分器却接受任意水体。D 版按旧口径完成 {v['broad']} 条。按河流轮廓重算，只有 {v['literal']} 条。按出题时主要可见水体归组，河流占 {rec['river_opportunity']} 条，其中 {v['opportunities_passed']} 条通过。旧成绩保留，但它不能证明飞机认得河。",
            f"Reviewing the 96 water requests exposed an ambiguity. The instruction said river, but the original scorer accepted any water. Policy D passed {v['broad']} with that rule and only {v['literal']} against river footprints. Grouped by the dominant water type at setup, {rec['river_opportunity']} launches offered a river and {v['opportunities_passed']} of these passed. I retain the original score as a broad-water result.",
        )
    )
    pair = trials["pool-04"]
    start = pair["asked"]["legs"][0]["time"]
    end = [pair[s]["metrics"]["time_s"] for s in ("asked", "foil")]
    a.p(
        t(
            f"试试把一句话里的“水池”换成“河流”。新起点第 4 个水池任务，飞行器需要看到水池后右转 130 m、左转 130 m、再右转 160 m。第 {start:g} 秒它确认目标，第 {end[0]:g} 秒结束。换词再飞，它到第 {end[1]:g} 秒搜完并停下。起点、初始朝向、噪声种子和距离都没变，两次飞行都没给目标坐标。这里的水池指测绘记录的池体，哪怕池子放干了，轮廓仍然在。",
            f"Change just one noun. Pool 04 at the new launch calls for right 130 m, left 130 m and right 160 m on seeing a pool. The aircraft confirms at {start:g} s and finishes after {end[0]:g} s. Ask for a river instead and it stops after searching for {end[1]:g} s. Both flights share a start, heading, noise seed and leg lengths. Neither has a destination coordinate. A mapped pool is a basin footprint. The imagery may show an empty basin.",
        )
    )
    a.links(
        (
            t("切换这两个词", "Switch nouns"),
            f"web/words.html?case=new-pool-04&method=ensemble&lang={a.lang}",
        ),
        (
            t("下载原始轨迹和双视图回放", "Download tracks and 3D replay"),
            f"{ASSETS}/bev-flight-water-words.zip",
        ),
        (t("核查旧评分", "Audit the earlier score"), "reports/hydro/original.csv"),
    )
    a.p(
        t(
            "每个起点飞两趟。一趟要求找到指定类别，在离对应测绘轮廓 10 m 内确认并飞完后续动作。另一趟要求寻找搜索区内没有的类别，必须停下且不执行转弯。两趟都通过才计一对。忽略名词的版本看似完成了 60 条正向指令，换词后却误转 67 次，没有一对通过。",
            "Each launch produces two flights. One must confirm within 10 m of the requested footprint and execute every leg. In the other the requested class is absent from the search area. The aircraft must stop without a commanded turn. Both flights must pass. Ignoring the noun passed 60 positive commands, yet triggered 67 false turns and scored zero pairs.",
        )
    )
    a.table(
        t(
            "前两列各 72 趟，河、湖、池各 24 对。共 1,152 趟模拟飞行，未检出接触。",
            "First two scores out of 72 flights each. Each type has 24 pairs. No contacts in 1,152 simulations.",
        ),
        t(
            ["条件", "执行", "停下", "河", "湖", "池", "成对 / 72"],
            ["Method", "Execute", "Stop", "River", "Lake", "Pool", "Pairs / 72"],
        ),
        rows,
    )
    a.p(
        t(
            "结构化解析得到名词和相对动作。州地籍提供水体类型的先验，航片和邻域形状补充可能遗漏的水池。云台朝候选格观察，5 秒内要从三个相隔的位置看到支持同一格的水体证据。最后一版只在找水池时比较三个图像头，选水体得分最高的一份。一个机位最多投一票。图像头检测的是水体，区分河、湖、池主要依靠地图。这种方法需要当地地图支持，无法据此声称能听懂任意指令。",
            "A structured parser supplies the noun and relative actions. A cantonal survey suggests the type and aerial patterns in the neighbourhood can propose unmapped basins. The camera must observe evidence of water in the same cell from three spaced poses within five seconds. For pools alone the last variant takes the strongest water response across three heads. Each pose still gives at most one vote. The image heads see broad water. Type recognition relies heavily on local maps, and arbitrary instructions are outside this test.",
        )
    )
    a.p(
        t(
            f"前六行复用首批起点做迭代。最后两行是预先定好的两种配置，换了 72 个起点。同一图块内，新旧起点最近相距 {gap:.1f} m。两批共享街区和部分地物，不能当成换城市后的表现。联邦轮廓用于出题和事后评分。州和联邦资料可能共用测绘来源。",
            f"The first six rows reuse the development launches. I fixed two policies before flying from 72 new starts, at least {gap:.1f} m from any original start in the same tile. The two panels share neighbourhoods and some objects. This tests changes of viewpoint within Zürich. Federal footprints are used for setup and scoring. Cantonal and federal data can share survey sources.",
        )
    )
    err = [trials[k]["asked"]["typed_gap_m"] for k in ("river-05", "lake-22")]
    common = [
        failures[f"new-ensemble/{k}/asked"]["three"] for k in ("lake-19", "pool-09", "pool-17")
    ]
    a.p(
        t(
            f"复飞的五处错误发生在转向决策之前。河流 05 和湖面 22 认错了位置，偏 {err[0]:.1f} m 和 {err[1]:.1f} m。湖面 19 有 {common[0]['in_frame']} 个附近格子被三次看到，但没有格子通过地图筛选。水池 09 和 17 各有 {common[1]['prior']}、{common[2]['prior']} 格通过地图筛选，却凑不齐三次图像支持。单独调整 A* 无法纠正这些错误。",
            f"All five misses in the new three-head panel were upstream of the turn. River 05 and Lake 22 locked {err[0]:.1f} and {err[1]:.1f} m from the requested type. Lake 19 had {common[0]['in_frame']} nearby cells in view at least three times, none surviving the map filter. Pool 09 and 17 retained {common[1]['prior']} and {common[2]['prior']} cells there, but none gained three image votes. Altering A* alone would leave these failures in place.",
        )
    )
    a.code(
        "bevflight water-pair --case pool-04 --method ensemble --lang "
        + a.lang
        + " \\\n  --evaluate reports/hydro/subtypes.npz --out runs/pool"
    )
    a.links(
        (
            t("查看湖面 22", "Inspect Lake 22"),
            f"web/words.html?case=new-lake-22&method=ensemble&lang={a.lang}",
        ),
        (t("逐步复核 12 次失误", "Trace all 12 misses"), "reports/hydro/gate-audit.json"),
        (t("冻结的复飞方案", "Repeat design"), "reports/hydro/basin-protocol.json"),
        (t("邻域和模型选择逻辑", "Neighbourhood and head selection"), "src/bevflight/basin.py"),
    )
