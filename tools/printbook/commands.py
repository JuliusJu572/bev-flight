"""Print the actual input photos and a measured relative-turn example."""

from __future__ import annotations

import json

from article.evidence import load
from article.layout import ROOT

from .layout import Book, cols, fig, h, metrics, note, p, read, source, table, uri


def projected(view):
    u, v = view["pixel"]
    pic = uri(ROOT / "docs" / view["asset"])
    art = f"""<svg width="100%" viewBox="0 0 512 336" xmlns="http://www.w3.org/2000/svg">
    <image href="{pic}" width="512" height="336"/>
    <g transform="translate({u},{v})">
    <path d="M0 -11 L11 0 L0 11 L-11 0 Z" stroke="#07292a" stroke-width="8" fill="none"/>
    <path d="M0 -11 L11 0 L0 11 L-11 0 Z" stroke="#ffce63" stroke-width="4" fill="none"/>
    <circle r="2.6" fill="white"/></g></svg>"""
    return fig(art, f"{view['time']:g} s   ·   {view['prob']:.1%}")


def instructions(b: Book):
    t = b.t
    script = (ROOT / "docs/district-data.js").read_text()
    items = json.loads(script.removeprefix("window.DISTRICTS=").strip().removesuffix(";"))["items"]
    case = "t-water-04"
    r = items[case]
    cue = r["cue"]
    x, y = cue["point"][:2]
    if len(r["proof"]) != 3 or cue["cue"] != "water" or len(r["legs"]) != 2 or not r["passed"]:
        raise ValueError("missing cue flight")
    stats = load("boxes")["overall"]
    before = load("commands/world-verified")["cases"]
    n = sum(v["followed"] and v["flight"]["safe"] for v in before.values())
    data = [
        [
            t("左转", "Left") if item["turn"] == "left" else t("右转", "Right"),
            f"{item['time']:g} s",
            f"{item['metres']:g} m",
            f"{item['along_m']:.1f} m",
            f"{item['error_deg']:.1f}°",
            f"{item['aligned_s']:.1f} s",
        ]
        for item in r["legs"]
    ]
    b.page(
        t("“看到河，再左转 160 米”", "“Turn left at the river”"),
        t("条件指令  /  先观测，再生成目标", "Conditional turns  /  A goal after detection"),
        t(
            "下一步还要右转 130 米。起飞时给定搜索方向、速度和范围。确认地标时的位置和来向决定第一段航线，飞完它才生成第二段。",
            "Fly left for 160 m, then right for 130 m. Pose at confirmation defines the first leg. The second goal is computed at the end of the first leg.",
        ),
        cols(*(projected(v) for v in r["proof"]), css="three"),
        p(
            t(
                f"菱形标出 5 m 格 ({x:g}, {y:g}) 的柱顶投影。三幅图下面是各次机载得分。第 3 次仍只有 {cue['observed']:.1%}。航拍 RGB 给这一格 {cue['chart']:.1%}，加上几何检查，融合后得到 {cue['score']:.1%}，第 {r['legs'][0]['time']:g} 秒触发。只看机载得分很难解释这次转向。",
                f"Diamonds project the top of cell ({x:g}, {y:g}) m into three views. The third onboard score is only {cue['observed']:.1%}. The aerial RGB prior gives {cue['chart']:.1%}. Geometry and fusion bring the score to {cue['score']:.1%} and trigger a turn at {r['legs'][0]['time']:g} s. Reading just the scores below the images would miss that dependence.",
            )
        ),
        table(
            t(
                f"扰动图像  ·  图块 {r['tile']}  ·  期望速度 {r['speed']:g} m/s，搜索限速 {r['scan_speed']:.2f} m/s",
                f"Perturbed RGB  ·  Tile {r['tile']}  ·  {r['speed']:g} m/s requested, search capped at {r['scan_speed']:.2f} m/s",
            ),
            t(
                ["转向", "开始", "要求", "沿轴位移", "方向误差", "对准时间"],
                ["Turn", "Start", "Request", "Along axis", "Error", "Aligned"],
            ),
            data,
        ),
        p(
            t(
                "转弯弧线只是偏好。允许在楼前绕开，要求沿轴位移达到指令的 80% 至 120%，方向误差不超过 20°，至少 1 秒在 2 m/s 以上沿目标方向飞行。航段短时先限速，避免刚开始转就飞过目标。",
                "Detours are allowed. Each leg requires 80–120% displacement, ≤20° direction error and one aligned second above 2 m/s. The speed cap limits overshoot.",
            )
        ),
        h(t("如果加入开放词汇检测框", "What a box can contribute")),
        p(
            t(
                f"另测 {stats['flights']} 条建筑、树木和连续转向指令。YOLO-World 读 RGB 和短语，候选柱顶反投到框内才有票。换成整图加四个重叠裁片、扩大投影扇区后，完成数从 {n} 升到 {stats['passed']}。框内 {stats['cells']:,} 格次有 {stats['share']:.1%} 与参考类别相符。最终触发格吻合 {stats['exact_trigger']} 个，反映了筛选的作用。",
                f"In {stats['flights']} separate building, tree and chained-turn requests, YOLO-World contributed votes for measured tops inside boxes. Adding four overlapping crops to the full image and widening the projection cone raised completions from {n} to {stats['passed']}. Just {stats['share']:.1%} of {stats['cells']:,} cell observations agreed with weak labels. Of the selected cells, {stats['exact_trigger']} agreed. This measures filtering, not detector accuracy.",
            )
        ),
        note(
            t("限定语法", "Language boundary"),
            t(
                "能解析一个视觉条件、一至四段相对转向和可选走廊。遇到否定句或不认识的条件会拒绝执行。搜索结束仍无确认就刹停。",
                "One cue, one to four relative turns and an optional corridor. Negation and unknown clauses are rejected. No confirmation within budget means a controlled stop.",
            ),
        ),
        read(
            (
                t("看这次转弯", "Watch the turn"),
                b.site("districts.html?trial=t-water-04&at=6&paused"),
            ),
            (t("核对检测框", "Inspect boxes"), b.site("landmarks.html")),
            (t("逐条计票", "Box scores"), source("reports/boxes.json")),
        ),
    )


def cue_map(exhibit, img, arm, label):
    """Local crop in metres, with the scoring layer and the actual landmark."""
    import base64
    import gzip

    import numpy as np

    grid = exhibit["grid"]
    w, s, _, _ = grid["bounds"]
    h, n = grid["height"], grid["width"]
    raw = gzip.decompress(base64.b64decode(grid["mask"]))
    mask = np.frombuffer(raw, np.uint8).reshape(-1, h, n)[0]
    paths = []
    for j, i in zip(*np.nonzero(mask), strict=True):
        x, y = w + i * 5, 1000 - s - (j + 1) * 5
        if 485 <= x < 885 and 430 <= y < 675:
            paths.append(f"M{x} {y}h5v5h-5Z")
    pane = exhibit["views"][arm]
    pin = pane["pin"]
    x, y = (pin["point"][0], 1000 - pin["point"][1])
    trace = " ".join(f"{p[1] / 10},{1000 - p[2] / 10}" for p in pane["track"] if p[0] <= 50)
    colour = "#67efc0" if pin["check_m"] <= 10 else "#ffcc62"
    art = f"""<svg width="100%" viewBox="490 432 390 240" xmlns="http://www.w3.org/2000/svg">
    <image href="{img}" width="1000" height="1000"/>
    <rect x="485" y="430" width="410" height="248" fill="#0b283c" opacity=".33"/>
    <path d="{"".join(paths)}" fill="#b1eaff" opacity=".65"/>
    <polyline points="{trace}" stroke="#142439" stroke-width="8" fill="none"/>
    <polyline points="{trace}" stroke="white" stroke-width="4" fill="none"/>
    <g transform="translate({x},{y})">
      <circle r="11" fill="none" stroke="#071b27" stroke-width="7"/>
      <circle r="11" fill="none" stroke="{colour}" stroke-width="4"/>
      <circle r="2.5" fill="{colour}"/>
    </g>
    <rect x="500" y="632" width="77" height="31" rx="5" fill="#0b2531" opacity=".9"/>
    <path d="M512 651v5h50v-5" stroke="white" stroke-width="2" fill="none"/>
    <text x="537" y="647" font-size="13" fill="white" text-anchor="middle">50 m</text>
    </svg>"""
    return fig(art, label)


def cues(b: Book):
    from article.cues import evidence

    t = b.t
    before, after, bad = evidence()
    case = "north-road-08"
    src = ROOT / "docs/cues" / (case + ".js")
    exhibit = json.loads(src.read_text().split(",", 1)[1].strip()[:-2])
    img = uri(ROOT / "docs/atlas" / before["request"]["tile"] / "ortho.avif")
    examples = [
        before,
        after,
        load("registered/north")["cases"]["road-08"],
        load("topology/north")["cases"]["road-08"],
    ]
    tags = t(
        ["A 航片", "B 地籍", "C 学习校正", "D 连通性"],
        ["A Aerial", "B Survey", "C Learned", "D Topology"],
    )
    body = []
    for model, record in zip(tags, examples, strict=True):
        first = record["legs"][0]
        vote = first["landmark"]
        x, y = vote["point"][:2]
        body.append(
            [
                model,
                f"{x:g}, {y:g}",
                f"{vote['observed']:.1%}",
                f"{vote['chart']:.1%}",
                f"{vote['score']:.1%}",
                f"{record['reference_distance_m']:.1f} m",
            ]
        )
    time = before["legs"][0]["time"]
    if time != 5 or any(row["legs"][0]["time"] != time for row in examples):
        raise ValueError("review first trigger")
    b.page(
        t("转对了弯，认错了路", "Right turn, wrong landmark"),
        t("条件指令  /  第 8 条北区道路任务", "Conditional turns  /  Northern road 08"),
        t(
            "任务是看到道路后左转 170 m，再右转 150 m。四个版本都在第 5 秒转向。A 和 B 甚至停在同一个点。它们确认的是同一条路吗？",
            "Turn left for 170 m on seeing a road, then right for 150 m. All four controllers turned at 5 s. A and B even stopped at the same point. Did they see the same road?",
        ),
        cols(
            cue_map(
                exhibit,
                img,
                0,
                t("A  ·  金圈偏离最近道路 52.6 m", "A  ·  Gold ring lies 52.6 m from a road"),
            ),
            cue_map(exhibit, img, 1, t("B  ·  绿圈落在道路上", "B  ·  Green ring lies on a road")),
        ),
        p(
            t(
                "白线是转向前的轨迹。浅蓝格子是评分用的参考道路，飞行时不可读。候选格距最近参考格的距离须在 10 m 以内。两次机载分数几乎相同，外部支持改变了确认位置。",
                "White shows motion before the turn. Pale blue marks reference roads, used only for scoring. A lock must be within 10 m of a reference cell. Onboard scores were nearly equal. External evidence moved the lock.",
            )
        ),
        table(
            t(
                "每次确认的候选点和分数  ·  街区 2682-1251",
                "Candidate cells and scores  ·  2682-1251",
            ),
            t(
                ["来源", "格心坐标 m", "机载", "地图", "综合", "偏差"],
                ["Method", "Cell centre, m", "Onboard", "Map", "Final", "Error"],
            ),
            body,
            css="dense",
        ),
        p(
            t(
                "A 使用航片预测。B 对道路和水体混合州地籍覆盖与航片，权重为 80% 和 20%。C 用卷积网络学习两套地图的类别差异。D 沿用 C 的道路处理，另加水系连通和屋顶高度检查。这一条只有 B 正确。",
                "A uses aerial predictions. B combines 80% canton cover with 20% aerial support for roads and water. C learns the difference in map conventions. D keeps C’s road logic and checks water connectivity and roof height. Only B passed this request.",
            )
        ),
        note(
            t("地图也会引入误转", "A map can also cause an early turn"),
            t(
                f"西区无目标对照 west-absent-01 中，B 在第 {bad['legs'][0]['time']:g} 秒确认了水体。参考范围内没有合格目标。仅统计正向成功会错过这类错误。",
                f"In west-absent-01, B locked onto water after {bad['legs'][0]['time']:g} seconds. No qualifying target lay in the reference region. Positive completions alone would miss this error.",
            ),
        ),
        read(
            (t("逐帧对照", "Compare locks"), b.site("cues.html?case=north-road-08")),
            (
                t("重看误转", "Inspect false turn"),
                b.site("cues.html?case=west-absent-01&map=survey"),
            ),
            (t("参考格复核", "Reference check"), source("tools/build_cues.py")),
        ),
        css="tight",
    )


def geography(b: Book):
    from article.cues import conclusion, read_stats, tables

    t = b.t
    data = read_stats()
    first, final = tables(data, t)
    test = data["east"]
    diff = test["positive"]["aerial_to_topology"]
    changes = list(diff["without_tile_pp"].values())
    group = test["groups"]
    passed = test["positive"]["topology"]["passed"]
    no = group["absent"]["topology"]["passed"]
    b.page(
        t("把同一套规则带到城东", "A test in eastern Zürich"),
        t("跨区验证  /  地标指令", "Geographic transfer  /  Landmark commands"),
        t(
            "前三批任务用于发现问题和调整方法。最后留出城东连续 2 × 4 km 区域，锁定四版规则和 144 个不同的起点。每版都在其中 72 次改变曝光并加噪声。",
            "Three regions informed development. I then froze four policies and 144 distinct starts in a new 2 × 4 km block to the east. Half the flights per policy use exposure changes and noise.",
        ),
        metrics(
            (f"{passed}/120", t("东区 D 完成指令", "East D completions")),
            (f"{no}/24", t("东区 D 正确停下", "Correct stops")),
            (str(test["all"]["topology"]["contacts"]), t("东区 D 碰撞", "East D contacts")),
        ),
        table(
            t(
                "各区  ·  完成正向指令数和正确停下次数分开列出",
                "By region  ·  Positive completions and correct stops shown separately",
            ),
            t(
                ["测试区", "A 航片", "B 地籍", "C 校正", "D 连通性"],
                ["Area", "A Aerial", "B Survey", "C Learned", "D Topology"],
            ),
            first,
            css="dense",
        ),
        table(
            t(
                "东区  ·  每组 24 条。末列为从 A 到 D 挽回和新增的失败",
                "East  ·  24 per group. Last column shows recoveries and losses from A to D",
            ),
            t(
                ["任务", "A", "B", "C", "D", "挽回 / 损失"],
                ["Family", "A", "B", "C", "D", "Gains / losses"],
            ),
            final,
            css="dense",
        ),
        p(
            conclusion(data, t)
            + t(
                f" D 相对 A 的正向完成率相差 {diff['pp']:+.1f} 个百分点。逐一剔除一块街区后，差值为 {min(changes):+.1f} 到 {max(changes):+.1f} 个百分点。这里检查对选区的敏感性。",
                f" D minus A was {diff['pp']:+.1f} points on positive commands. Omitting one tile at a time gives {min(changes):+.1f} to {max(changes):+.1f} points. This measures sensitivity to area selection.",
            )
        ),
        note(
            t("如何解读样本数", "What is one sample?"),
            t(
                "576 条指令共复飞 2,304 次。同一指令的四次飞行配对比较。州地籍覆盖与评分图是不同产品，可能共享测绘来源。地图支持分未经实地校准。",
                "Each of 576 requests was flown four times for paired comparisons. Canton land cover and the scoring map may share surveys. Support scores lack field calibration.",
            ),
        ),
        read(
            (t("测试前锁定的协议", "Frozen protocol"), source("reports/east/protocol.json")),
            (t("全部记录", "All pairs"), source("reports/cue-statistics.csv")),
            (t("逐帧复核", "Replay"), b.site("cues.html?case=east1-water-01")),
        ),
        css="tight",
    )


def hydro(b: Book):
    from article.water import results

    t = b.t
    rows, trials, gap, fails = results(t)
    case = trials["pool-04"]
    tile = case["asked"]["request"]["tile"]
    src = (ROOT / "docs/words" / (tile + ".js")).read_text()
    data = json.loads(src.split("=", 1)[1].strip().removesuffix(";"))
    demo = data["cases"]["new-pool-04"]["flights"]["ensemble"]
    pics = []
    for v, m in zip(demo["asked"]["proof"], case["asked"]["confirmation"], strict=True):
        if abs(m["prob"] - v["p"]) > 1e-6 or m["time"] != v["t"]:
            raise ValueError("wrong confirmation photograph")
        x, y = v["xy"]
        art = f"""<svg viewBox="0 0 512 336"><image href="{data["images"][v["id"]]}" width="512" height="336"/>
        <g transform="translate({x},{y})" fill="none">
        <circle stroke="#063432" stroke-width="8" r="14"/>
        <circle stroke="#ffcc5b" stroke-width="4" r="14"/><circle fill="white" r="3"/></g></svg>"""
        pics.append(
            fig(art, f"{v['t']:g} s · " + t("水体得分 ", "Water score ") + f"{v['p']:.1%}")
        )
    ref = load("hydro/original")["pooled"]["topology"]
    b.page(
        t("找水池时转弯，找河流时停下", "Would a pool trigger a river turn?"),
        t("指令对照  /  只换一个名词", "Paired instructions  /  One noun changes"),
        t(
            f"前 96 条水体指令里，D 版按“任意水体”通过 {ref['broad']} 条，按“河流”复核只有 {ref['literal']} 条。为了把差别测清，我给同一个起点配了两条指令，动作和噪声种子完全相同。",
            f"Policy D passed {ref['broad']} of 96 requests for any water and {ref['literal']} when graded literally for a river. I paired two commands at each start, keeping every leg and noise seed fixed.",
        ),
        cols(*pics, css="three"),
        p(
            t(
                f"水池 04。三幅图标出同一格。飞机第 5 秒确认，右、左、右转各飞 130、130、160 m，{demo['asked']['end']:g} 秒完成。换成河流后，{demo['foil']['end']:g} 秒停止搜索。测绘标的是池体，无法确认有无积水。",
                f"Pool 04. Three views of one cell. At 5 s the aircraft commits to right 130 m, left 130 m and right 160 m. It finishes at {demo['asked']['end']:g} s. Asked for a river, it stops after {demo['foil']['end']:g} s. A mapped basin can be dry.",
            )
        ),
        table(
            t(
                "执行和停下各 72 趟。每类 24 对，必须两趟都通过。",
                "Execute and stop each cover 72 flights. Both must pass in each of 24 pairs per type.",
            ),
            t(
                ["条件", "执行", "停下", "河", "湖", "池", "成对 / 72"],
                ["Method", "Execute", "Stop", "River", "Lake", "Pool", "Pairs / 72"],
            ),
            rows,
            css="dense",
            focus=7,
        ),
        p(
            t(
                f"前六行共用起点做迭代。后两行先固定配置再换 72 个起点，距同图块旧起点至少 {gap:.1f} m。两批共享街区和部分地物。1,152 趟均无接触。相机只识别水体，地籍和航片帮助分型。找池子时三个图像头取最高水体分，同一机位只投一票。",
                f"Rows 1–6 reuse starts during development. The last two policies were frozen before 72 new starts at least {gap:.1f} m from prior starts in each tile. Objects and areas overlap. No contacts in 1,152 flights. Maps suggest type. Cameras confirm water. For pools the strongest of three heads gets one vote per pose.",
            )
        ),
        note(
            t("五次失败发生在哪一步？", "Where did the five failures occur?"),
            t(
                "新起点三头版的五次失败都在确认环节。两次认错了位置，一次被地图筛掉，另两次相机证据不足。飞完全部转弯也可能在一开始就找错了目标。",
                "On the new starts the three-head policy made two wrong locks, one map rejection and two misses with insufficient camera votes. A completed sequence can still begin with a wrong lock.",
            ),
        ),
        read(
            (t("切换名词", "Switch nouns"), b.site("words.html?case=new-pool-04")),
            (t("逐次错误诊断", "Misses"), source("reports/hydro/gate-audit.json")),
            (t("评分规则", "Scoring"), source("src/bevflight/water_cli.py")),
        ),
    )
