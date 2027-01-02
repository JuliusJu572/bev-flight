"""Bilingual account of the actual cue evidence and bounded instruction tasks."""

from __future__ import annotations

import json
from html import escape

from .evidence import load
from .layout import ROOT, Article


def ratio(r):
    return f"{r['passed']}/{r['total']}"


def confirmation(a: Article, key):
    script = (ROOT / "docs/district-data.js").read_text(encoding="utf8")
    payload = json.loads(script.removeprefix("window.DISTRICTS=").strip().removesuffix(";"))
    row = payload["items"][key]
    cue = row["cue"]
    if not cue or len(row.get("proof", ())) != 3:
        raise ValueError(f"missing three-view evidence for {key}")
    t = a.t
    figures = []
    for view in row["proof"]:
        asset = view["asset"]
        if not (ROOT / "docs" / asset).is_file():
            raise ValueError("missing cue frame")
        stamp = f"{view['time']:g} s"
        alt = t("机载斜视图", "Oblique camera")
        url = f"districts.html?trial={key}&amp;at={view['time']}&amp;paused&amp;lang={a.lang}"
        figures.append(
            f'<a href="{url}"><img loading="lazy" alt="{alt} · {stamp}" src="{asset}"><b>{stamp}</b></a>'
        )
    px, py = cue["point"][:2]
    cap = t(
        f"点任意一帧检查投影。三次确认都落在街区 {row['tile']} 的同一格，格心为 ({px:g}, {py:g}) m。",
        f"Select a view to check the projection. All three confirm the cell at ({px:g}, {py:g}) m in tile {row['tile']}.",
    )
    a.html.append(
        '<figure class="cue-sequence"><div>'
        + "".join(figures)
        + "</div><figcaption>"
        + escape(cap)
        + " · ©swisstopo</figcaption></figure>"
    )
    a.md.extend(
        [
            " ".join(f"![{view['time']:g} s](docs/{view['asset']})" for view in row["proof"]),
            cap + " · ©swisstopo",
        ]
    )
    return row


def commands(a: Article):
    t = a.t
    a.h3(t("看到楼再右转，右转以后再左转", "Turn right at the building, then left"))
    a.p(
        t(
            "“看到建筑后右转飞行 140 米，再左转 120 米。”读完这句话，我还画不出终点。右转要相对哪一个方向？从哪里开始算 140 米？我让飞机在确认地标的那一刻记下当前位置和来向，用它们建立局部坐标系。第二段也等第一段结束后再生成。",
            "“When you see a building, turn right and fly 140 m, then turn left and fly 120 m.” Where does the first 140 m begin? Which heading defines right? I save the pose and incoming direction when a landmark is confirmed. Those give the first turn its local frame. The second leg is constructed only when the first one ends.",
        )
    )
    a.p(
        t(
            "输入里有搜索方向、起始状态、速度档位和最远搜索距离。指令里允许一个视觉条件、一到四段相对转向，以及可选的道路或河道偏好。没找到就停下。解析器遇到否定句或未识别的条件会拒绝执行。这个小接口能覆盖一部分结构化语言任务，尚未学习任意指代、推理或开放式对话。",
            "Each flight has a starting state, a scan direction, a speed setting and a search budget. The parser handles one visual condition, one to four relative turns and an optional road or river preference. It rejects negation and unsupported clauses. The aircraft stops if the scan runs out. This bounded grammar covers a useful slice of aerial tasks. Arbitrary references, reasoning and dialogue remain open problems.",
        )
    )
    a.p(
        t(
            "我把转向后的期望方向写成一道有限的圆弧代价。弧线穿过楼时，A* 仍能选别的路。高速搜索还要提前给转弯留距离。以 20 m/s 到达一个要求 90° 转向的地标，可能在机头转完前就飞过短航段。于是先按第一段长度和制动能力限制搜索速度，确认后再放开速度上限。",
            "A finite cost encourages a tangent arc into the new heading. A* can route around a building that cuts across it. At 20 m/s the aircraft can overshoot a short leg before completing a 90° turn. I therefore cap the acquisition speed using the first leg length and braking dynamics. The requested setting becomes available again after confirmation.",
        )
    )
    a.h3(t("把一只检测框变成一次可核对的转向", "From a rectangle to a verifiable decision"))
    b = load("boxes")["overall"]
    before = load("commands/world-verified")["cases"]
    after = load("commands/world-tiles")["cases"]
    if not (
        len(before) == len(after) == 24
        and set(before) == set(after)
        and all(before[k]["request"] == after[k]["request"] for k in before)
    ):
        raise ValueError("unmatched box trials")
    n = sum(r["followed"] and r["flight"]["safe"] for r in before.values())
    a.p(
        t(
            "我还接了一个可选的 YOLO-World 检测器。它只接收 RGB 和类别短语。把有测距证据的柱顶投回相机，检查像素是否落在框里。覆盖大半画面的框折价，同一位置的重叠框只取最强的一次。同一格要在 5 秒内经三个位置确认，相邻有效位置至少相隔 3 m。要求检测框的测试还必须有一次框投影落在同一格。",
            "The optional YOLO-World process receives RGB and class phrases. I project measured column tops into the camera and test which pixels fall inside each rectangle. Broad boxes carry less weight and overlapping detections contribute at most their strongest score. One cell needs three qualifying positions within five seconds, at least 3 m apart between votes. The box-required runs also demand at least one matching projection for that cell.",
        )
    )
    a.p(
        t(
            f"同样的 24 条建筑、树木和连续转向指令，原先完成 {n} 条。改用全画幅和四个重叠裁片，并扩大投影扇区后，完成 {b['passed']} 条。两项改动一起测试，不能把差值全归给裁片。{b['frames']} 帧里有 {b['admitted']} 帧满足位移要求。检测器额外计算，主评测没有使用它。",
            f"Across 24 building, tree and chained-turn requests, {n} passed with the original detector setup and {b['passed']} with a full image, four overlapping crops and a wider projection cone. Both changes were introduced together. Of {b['frames']} images, {b['admitted']} met the spacing rule. The detector adds computation and is optional in this study. The main benchmark runs without it.",
        )
    )
    a.p(
        t(
            f"逐帧把投影权重达到 0.015 的格子摊开看，{b['cells']:,} 个格次里只有 {b['same_class']:,} 个弱标签与指令一致（{b['share']:.1%}）。最终触发格有 {b['exact_trigger']}/{b['flights']} 个吻合。这个数字衡量筛选后的地标位置，不能当成检测器的精度。拍到一栋楼时，同一个框里常常还包括了路、树和邻楼。",
            f"Across views, {b['same_class']:,} of {b['cells']:,} cell observations with box weight ≥0.015 matched the requested weak label ({b['share']:.1%}). The selected trigger cell matched in {b['exact_trigger']}/{b['flights']} flights. This measures the result of filtering, not detector precision. A box around a building can include pavement, trees and neighbouring roofs.",
        )
    )
    a.links(
        (
            t("看检测框、投影与计票", "Explore boxes and votes"),
            f"web/landmarks.html?lang={a.lang}",
        ),
        (t("逐趟核对表", "Box audit"), "reports/boxes.json"),
        (t("检测器原方案", "Original detector setup"), "reports/commands/world-verified.json"),
    )
    survey(a)


def survey(a: Article):
    t = a.t
    names = [
        ("lite-valley", t("开发 · 机载", "Development · onboard")),
        ("transfer-onboard", t("换区 · 机载首次", "Transfer · first onboard run")),
        ("view", t("开发 · 辅助", "Development · assisted")),
        ("transfer-view", t("换区 · 辅助", "Transfer · assisted")),
        ("field-survey", t("新街区 · 首次", "New tiles · first attempt")),
    ]
    records = {name: load("commands/" + name) for name, _ in names}
    for i, j in [("lite-valley", "view"), ("transfer-onboard", "transfer-view")]:
        first, second = records[i]["cases"], records[j]["cases"]
        if set(first) != set(second) or any(
            first[k]["request"] != second[k]["request"] for k in first
        ):
            raise ValueError("unmatched command requests")
    groups = ["building", "tree", "road", "water", "sequence", "absent"]
    a.h3(t("桥下的水，能靠地图猜出来吗？", "Can a map see through a bridge?"))
    a.p(
        t(
            "在第一批 15 个街区调好机载规则后，我换了 8 个街区再飞。三次道路、一次水体和一次本该停下的搜索没有通过。水体那次，正前方有桥。如果指定的证据必须来自机载画面，再好的俯视图也不能替我证明飞机看见了水。",
            "I tuned the onboard rules on 15 tiles, then switched to eight others. The first attempt missed three road tasks, one water task and one stop control. A bridge stood in the camera's way in the water case. Even a good overhead image cannot establish that a live camera saw water.",
        )
    )
    a.p(
        t(
            "我从另一张航拍 RGB 图预先估计每格的水体和道路概率。它能提示斜视相机往哪转。这个相机只能在左右各 90° 内移动，每秒至多转 35°。候选格必须有当前观测、落在相机内、通过机载概率门槛，再与航拍预测和邻域一起评分。",
            "A separate aerial RGB image gives a prior for water and roads in each cell. That prior can aim an oblique camera. The simulated pan range is ±90° at up to 35°/s. A candidate needs a current observation, coverage in the inspection view and enough onboard evidence. The rank then combines that evidence with the overhead prediction and its neighbourhood.",
        )
    )
    row = confirmation(a, "t-water-04")
    c = row["cue"]
    when = row["legs"][0]["time"]
    a.p(
        t(
            f"这次在第 {when:g} 秒确认。触发时，原机载 BEV 给这一格的水体概率只有 {c['base']:.1%}，加上斜视图后为 {c['observed']:.1%}，外部 RGB 先验为 {c['chart']:.1%}。最终评分 {c['score']:.3f}。得到这个结果依赖一份预计算先验。若地物已变化，过时的先验也可能带偏搜索。",
            f"The trigger fired at {when:g} s. Onboard BEV assigned {c['base']:.1%} probability to water there. The oblique observation brought it to {c['observed']:.1%}. The aerial prior was {c['chart']:.1%} and the combined score was {c['score']:.3f}. This run depends on a precomputed map. A stale prior can also misdirect the search.",
        )
    )
    missed = load("commands/survey")["cases"]["road-07"]
    a.p(
        t(
            f"第一次加上转动相机，开发组里一次道路指令在离参考道路 {missed['reference_distance_m']:.1f} m 的地方误触发。我把主动确认时的航拍概率下限从 0.22 提到 0.40，水体和道路共用这一规则。调过参数的两组用来解释机制，另选 8 个街区检查冻结后的首次表现。",
            f"In the first panning trial a road command fired {missed['reference_distance_m']:.1f} m from the reference road. I raised the minimum overhead support for active confirmation from 0.22 to 0.40 for both road and water. Those two groups helped develop the policy. A further eight tiles test its first frozen run.",
        )
    )
    data = []
    for name, label in names:
        s = records[name]["summary"]
        if s["unique_starts"] != 48 or s["unique_final_positions"] != 48:
            raise ValueError("duplicate start or end in command panel")
        data.append([label, ratio(s), *[ratio(s["groups"][g]) for g in groups], len(s["unsafe"])])
    a.table(
        t(
            "每组 40 条正例和 8 条应停指令，正例与对照分开计算",
            "40 positive requests and 8 stop controls per panel, counted separately",
        ),
        t(
            ["条件", "正例", "建筑", "树木", "道路", "水体", "连续转向", "应停", "安全检查失败"],
            [
                "Condition",
                "Positive",
                "Building",
                "Tree",
                "Road",
                "Water",
                "Chain",
                "Stop",
                "Safety failures",
            ],
        ),
        data,
    )
    a.p(
        t(
            "每组内都核对起点和实际终点的唯一性。地标到参考类别的距离要在 10 m 以内。每段沿指令方向的位移要求达到指定长度的 80%–120%，方向误差不超过 20°，并且至少 1 秒的水平速度超过 2 m/s 且方向符合指令。负例要用完搜索预算、没有触发、最终速度不高于 0.65 m/s。每类只有 8 次，错一次就是 87.5%。",
            "Each panel has unique starts and observed endpoints. The landmark must lie within 10 m of its reference class. Each leg needs 80–120% of the specified along-axis distance, displacement error within 20°, and at least one second above 2 m/s with velocity aligned to within 20°. A control must exhaust the search with no trigger and finish at or below 0.65 m/s. With eight runs per family, one miss means 87.5%.",
        )
    )
    a.links(
        (
            t("逐帧看侧向确认", "Check the side view"),
            f"web/districts.html?trial=t-water-04&at={when:g}&lang={a.lang}",
        ),
        (t("复查误触发", "Inspect the early false trigger"), "reports/commands/survey.json"),
        (t("冻结后的首轮记录", "First frozen run"), "reports/commands/field-survey.json"),
        (t("任务定义", "Requests"), "reports/commands-field.json"),
    )

    corroboration(a, groups)


def corroboration(a, groups):
    t = a.t
    first = load("commands/field-survey")
    revised = load("active/field")
    for key, original in first["cases"].items():
        if original["request"] != revised["cases"][key]["request"]:
            raise ValueError("different field request")
    if {k for group in first["summary"]["groups"].values() for k in group["failed"]} != {
        "building-06",
        "road-07",
    }:
        raise ValueError("unexpected first errors")
    road = first["cases"]["road-07"]
    again = revised["cases"]["road-07"]
    roof = revised["cases"]["building-06"]
    cue = roof["legs"][0]["landmark"]
    a.h3(t("一回没看见，一回认得太早", "One missed roof and one premature turn"))
    a.p(
        t(
            f"换到八个没参与调参的街区，首轮完成 {ratio(first['summary'])} 条正例，另有 8 次正确停止。这个总数掩盖了两项不达标。建筑和道路各错一次，各自只有 7/8。下面保留这两次失败，连同修改后的重飞记录。",
            f"The first locked test in eight additional tiles completed {ratio(first['summary'])} positive tasks and stopped correctly eight times. Two families missed the target. One failed roof and one failed road left each at 7/8. The original flights and subsequent reruns are both available.",
        )
    )
    a.p(
        t(
            f"先看找楼。第一架次搜索到尽头也没凑够三次有效确认。原来的候选区只延伸到相机前方 110 m。我为所有建筑类触发增加了一条最远 175 m 的确认规则。测距、当前视场、相邻格支持和航拍概率要同时满足，并且在三个不同位置确认同一格。第 {roof['legs'][0]['time']:g} 秒，机载 BEV 给那格建筑的概率只有 {cue['base']:.1%}，加入斜视证据是 {cue['observed']:.1%}，航拍先验是 {cue['chart']:.1%}。飞机随后完成两次转向。",
            f"The roof search ran out of distance before three confirmations. The original candidate region ended 110 m ahead of the camera. I added a second rule for all building cues, reaching 175 m. It needs current range, camera coverage, local support, an aerial prior and three distinct views of the same cell. At {roof['legs'][0]['time']:g} s the base BEV estimated a {cue['base']:.1%} building probability there. Oblique inspection brought it to {cue['observed']:.1%}. The aerial prior was {cue['chart']:.1%}. The aircraft completed both turns.",
        )
    )
    a.p(
        t(
            f"另一次恰恰相反。相机在一片小路交织的区域过早认出了道路。飞机在第 {road['legs'][0]['time']:g} 秒转向，两段位移都合格，但触发点离参考道路 {road['reference_distance_m']:.1f} m。所有道路指令的主动确认门槛从 0.40 提到 0.65 后，同一句指令在第 {again['legs'][0]['time']:g} 秒才触发，偏差 {again['reference_distance_m']:.1f} m。把 48 条全部重飞，得到 {ratio(revised['summary'])} 条正例和 {ratio(revised['summary']['groups']['absent'])} 次正确停止。这批画面已经影响过规则，只能检验修复有没有生效。",
            f"The road case failed in the opposite direction. Amid small paths the aircraft turned at {road['legs'][0]['time']:g} s, then flew two valid legs. The triggering cell lay {road['reference_distance_m']:.1f} m from the mapped road. Raising the aerial confirmation threshold from 0.40 to 0.65 across road requests delayed this trigger to {again['legs'][0]['time']:g} s and reduced the reference error to {again['reference_distance_m']:.1f} m. Rerunning all 48 yielded {ratio(revised['summary'])} positives and {ratio(revised['summary']['groups']['absent'])} correct stops. These images influenced the policy, so the second run measures the fix on known cases.",
        )
    )
    a.links(
        (
            t("对照两次道路触发", "Compare the two road triggers"),
            f"web/changes.html?case=junction&lang={a.lang}",
        ),
        (
            t("逐帧核对屋顶", "Check the roof evidence"),
            f"web/changes.html?case=roof&lang={a.lang}",
        ),
        (t("重飞记录", "Rerun log"), "reports/active/field.json"),
    )
    a.h3(t("规则锁定以后，再去另一片城区", "A separate district test after fixing the policy"))
    feedback = load("active/feedback")
    outer = load("active/outer")
    lock = load("outer-lock")
    if (
        lock["per_family"] != 24
        or len(lock["tiles"]) != 8
        or any(outer["groups"][k]["total"] != 24 for k in groups)
    ):
        raise ValueError("incomplete outer protocol")
    a.p(
        t(
            "我又选了八个未用于训练或调参的街区。先固定模型、规则和输入清单，再执行三批起点不同的任务。每批都会用到这八块地图。每个任务族共有 24 次，至少通过 22 次才超过 90%。遇到碰撞、越界、禁飞区违规或运动约束违规，整轮不能通过。不同任务共用街区，不能把它们当成来自 144 座独立城市。",
            "I selected eight more tiles outside training and tuning. I fixed the model, policy and input lists before flying three batches with different starts. Each batch uses all eight tiles. Each family needs at least 22 of 24 to exceed 90%. A collision, boundary breach, zone violation or motion-limit violation fails the round. Several flights share each tile, so transfer to other cities remains untested.",
        )
    )
    table = []
    for title, r in [
        (t("已检查过的 3 批", "Three previously inspected panels"), feedback),
        (t("新区域的 3 批", "Three outer batches"), outer),
    ]:
        table.append(
            [title, ratio(r), *[ratio(r["groups"][k]) for k in groups], str(len(r["unsafe"]))]
        )
    a.table(
        t(
            "同一套确认规则，正例与应停例分别计数",
            "One policy, with separate counts for positive and stop requests",
        ),
        t(
            ["数据", "正例", "建筑", "树木", "道路", "水体", "连续转向", "应停", "安全检查失败"],
            [
                "Data",
                "Positive",
                "Building",
                "Tree",
                "Road",
                "Water",
                "Chain",
                "Stop",
                "Safety failures",
            ],
        ),
        table,
    )
    failures = [x for v in outer["groups"].values() for x in v["failed"]]
    a.p(
        t(
            f"三批新任务共 {outer['unique_starts']} 个不同起点，实际结束位置按 0.1 m 取整后有 {outer['unique_final_positions']} 个。"
            + (
                "本轮各类都通过，安全检查全部合格。"
                if outer["accepted"]
                else "本轮未达到全部验收条件。"
            )
            + ("未完成的任务包括 " + "、".join(failures) + "。" if failures else ""),
            f"The outer runs have {outer['unique_starts']} distinct starts and {outer['unique_final_positions']} distinct observed endpoints rounded to 0.1 m. "
            + (
                "All families and physical checks passed."
                if outer["accepted"]
                else "The round missed at least one acceptance criterion."
            )
            + (" Failed cases include " + ", ".join(failures) + "." if failures else ""),
        )
    )
    a.code(
        "bevflight survey --list --lang "
        + a.lang
        + "\nbevflight survey --case building-01 --lang "
        + a.lang
        + " --out runs/turn\nbevflight survey --case absent-01 --expect-absent --out runs/no-match"
    )
    a.links(
        (t("核对预先锁定的输入", "Check the frozen inputs"), "reports/outer-lock.json"),
        (t("新区域汇总", "Outer summary"), "reports/active/outer.json"),
        (t("所有复测结果", "All policy logs"), "reports/active/feedback.json"),
        (t("可直接运行的 20 条样例", "20 local examples"), "examples/zurich/survey.json"),
    )
