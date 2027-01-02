"""Connect paired camera ablations and complete geographic task ledgers."""

from __future__ import annotations

from .evidence import load
from .layout import Article


def registered(a: Article):
    t = a.t
    a.h3(
        t(
            "前视里的岸线，能不能留到下一帧下视？",
            "Can a bank seen ahead survive the move under the aircraft?",
        )
    )
    meta = load("paired/registration/observations")
    rows = []
    for name, title in (
        ("geometry", t("基础分支", "Base")),
        ("current", t("再加当前语义", "Add current semantics")),
        ("temporal", t("再加五帧语义", "Add five semantic frames")),
    ):
        d = load("paired/registration/" + name)
        model, q = d["model"], d["quality"]
        if model["mode"] != name or model["epochs"] != 9 or model["params"] != 351582:
            raise ValueError("unexpected readout")
        rows.append(
            [
                title,
                f"{q['all']['main']['miou']:.2%}",
                f"{q['perturbed']['main']['miou']:.2%}",
                f"{q['frames'][-1]['main']['miou']:.2%}",
                f"{q['all']['types']:.2%}",
            ]
        )
    a.p(
        t(
            f"每秒在机头前方和机腹下方各拍一张。先用标定和位姿把语义概率投进同一个 5 m 格，再按可见性和置信度积累。格子有记忆，飞机转弯时像素位置可以变。这里固定已有的五帧几何和基础感知，只改变额外的图像语义分支。{meta['pairs']:,} 对曝光分布在 {len(meta['train'])} 个训练地块和 {len(meta['development'])} 个开发地块。每组从相同初始条件训练九轮，用开发集选轮次。",
            f"A forward and a downward exposure arrive every second. Calibration and pose project semantic probabilities into a common 5 m cell. Visibility and confidence control accumulation as the pixel moves across views. All rows retain five-frame geometry and base perception. Only the extra optical branch changes. The {meta['pairs']:,} exposure pairs span {len(meta['train'])} training tiles and {len(meta['development'])} development tiles. Each run starts from the same initialization and trains for nine epochs with development selection.",
        )
    )
    a.table(
        t(
            "开发集上的六类 BEV mIoU，末列要求水体细类也正确",
            "Development BEV mIoU on six classes. The final column also requires the correct water subtype.",
        ),
        t(
            ["额外语义", "全部", "有扰动", "第 5 帧", "三种水体"],
            ["Optical evidence", "All", "Perturbed", "Frame 5", "Water types"],
        ),
        rows,
    )
    e = model["export"]
    if q["all"]["typed"]["iou"][5] or any(e["changed"]):
        raise ValueError("subtype or export changed")
    a.p(
        t(
            f"新增五帧读出头有 {model['params']:,} 个参数，导出的 ONNX 为 {e['bytes'] / 2**20:.2f} MiB，另需相机网络与基础感知。导出前后核对 {e['cells']:,} 个可见格，两路分类结果均一致。增加历史的收益有限，池类的端到端 IoU 仍为零。开发集的池类样本高度集中在同一处设施，公开标签也可能包含工业池。反复拍一座池子很难教会模型认出另一种池子。",
            f"The five-frame readout alone has {model['params']:,} parameters and occupies {e['bytes'] / 2**20:.2f} MiB in ONNX. It still needs the camera network and base perception. Both classification outputs matched before and after export across {e['cells']:,} visible cells. History helped a little. End-to-end pool IoU remained zero. Most pool labels in development came from one facility and can include industrial basins. Repeated views of one facility teach little about the next one.",
        )
    )
    a.p(
        t(
            "树冠盖住河岸时，识别与避障要回答两个问题。实验性的水面定位器按 20 m 方块，在同一连通区内寻找近五帧的稳定高度。两台相机各有 12 × 12 个稀疏测距点，至少两个时刻、三个点落在 0.96 m 高差内才参与拟合。用另一条可见像素射线估计水面位置，同时保留树冠的占用高度。这个可选实验没有计入后面的固定任务成绩。",
            "A canopy over water poses two questions. An experimental localizer estimates water levels in 20 m blocks within a connected region over the last five frames. Each camera has a 12 × 12 sparse range grid. A fit needs three samples from at least two times within a 0.96 m height span. Another visible pixel locates the surface while the collision map retains the crown. The optional experiment is separate from the fixed task results below.",
        )
    )
    a.links(
        (t("三组读出头", "Three readouts"), "reports/paired/registration/temporal.json"),
        (t("概率融合", "Posterior fusion"), "src/bevflight/vision/semantic_bank.py"),
        (t("分层定位", "Level fitting"), "src/bevflight/vision/water_level.py"),
        (t("复现指引", "Reproduction"), "EXPERIMENTS.md"),
    )


def ledger_rows(t):
    old, new = (load("missions/" + k)["stages"] for k in ("review", "transfer"))
    data = [
        (t("复测区 · 最终", "Review · final"), old["arrival"]),
        (t("新区 · 局部", "New · local"), new["reference"]),
        (t("新区 · 巡测", "New · survey"), new["survey"]),
    ]
    rows = []
    for name, release in data:
        r = release["outcomes"]["all"]
        m = r["motion"]
        rows.append(
            [
                name,
                r["requests"],
                r["launched"],
                r["reached"],
                r["passed"],
                r["combined"],
                f"{m['replans_km']:.2f}",
            ]
        )
    return rows, new["survey"]["outcomes"]


def ledger(a: Article):
    t = a.t
    a.h3(t("换到城市另一侧，仍然能完成吗？", "Does the policy travel across town?"))
    rows, outcomes = ledger_rows(t)
    v = outcomes["all"]
    m = v["motion"]
    groups = [x for k, x in outcomes.items() if k.startswith("family/")]
    if len(groups) != 15 or any(r["requests"] != 24 for r in groups):
        raise ValueError("unbalanced route panel")
    a.p(
        t(
            "我把用来调整控制器的 288 条航线单列。另在西、南和东南三块共 24 km² 的新区域，先固定任务再运行。15 类任务各有 24 条，包括穿门、低飞、跨越高差、沿路、沿河和禁区组合。同一条任务分别用局部观测、巡测辅助飞两次。后者能读到此前自动巡测的高程，沿路和沿河还可使用结合公开地类得到的预测走廊。两者途中都要用机载观测复核。",
            "I kept the 288 routes used during controller development separate. In three new blocks to the west, south and southeast totalling 24 km², I fixed 24 requests in each of 15 families. These include gates, low passes, changes in elevation, road and river corridors and exclusions. Each request ran with local sensing and again with a previous autonomous survey. The latter supplied heights and, for corridors, probabilities informed by public land cover. Both policies checked observations in flight.",
        )
    )
    a.table(
        t(
            "每次起飞都能从记录中复查。改线密度只统计安全到达的飞行。",
            "Each launch has a trace. Replans per kilometre use safe arrivals only.",
        ),
        t(
            ["策略", "请求", "起飞", "到达", "任务达标", "加连续复核", "改线/km"],
            ["Policy", "Asked", "Flew", "Arrived", "Mission", "+ path audit", "Replans/km"],
        ),
        rows,
    )
    a.p(
        t(
            f"预检拒飞也算未完成。到达只说明满足了抵达和飞行约束，沿河等任务还要满足走廊条件。最后用连续轨迹复核，边界存疑也不计入通过。新区巡测组通过 {v['combined']}/{v['requests']}（{v['combined'] / v['requests']:.1%}），{sum(r['above_target'] for r in groups)} 类达到原先每类至少 22 条且无安全违规的目标。该组记录了 {len(v['unsafe'])} 次安全违规。安全到达里程 {m['km']:.1f} km，实际改线 {m['replans']} 次。每秒复核传感器和前方风险，不代表每秒都要换线。",
            f"Preflight declines count as misses. Arrival requires reaching the goal under flight constraints. The mission score adds requirements such as corridor coverage. The continuous path audit also excludes uncertain boundary cases. Survey passed {v['combined']}/{v['requests']} ({v['combined'] / v['requests']:.1%}) in the new area. {sum(r['above_target'] for r in groups)} families met the original target of 22 or more passes and zero safety violations. This arm recorded {len(v['unsafe'])} safety violations. Safe arrivals covered {m['km']:.1f} km with {m['replans']} route changes. Checking observations and risk every second need not change the route.",
        )
    )
    change = load("missions/transfer")["effects"]["reference--survey"]["all"]
    before, after = change["before"], change["after"]
    coverage = load("transfer24/routes/survey")["cases"]["road-18"]["within_20m_road"]
    if change["loss"] != ["low_gate-06"] or v["counts"] != {
        "pass": 354,
        "declined": 2,
        "timeout": 3,
        "corridor": 1,
    }:
        raise ValueError("check the missed requests")
    a.p(
        t(
            f"加入巡测后有 {len(change['gain'])} 条新通过，也失去一条。low_gate-06 在局部版能通过，巡测版超时。其余两条超时的是 low-16 和 low_gate-03。roofs-09 和 roofs-20 根据初始状态拒绝起飞。road-18 到了终点，沿路比例却只有 {coverage:.2%}，低于 80%。这六条都可以在记录中按编号查到。",
            f"Survey support recovered {len(change['gain'])} requests and lost one. The local policy passed low_gate-06 while the survey version timed out. The other timeouts were low-16 and low_gate-03. Initial conditions ruled out launches on roofs-09 and roofs-20. The aircraft reached road-18 but covered only {coverage:.2%} of its route near a road, below 80%. All six can be inspected by ID.",
        )
    )
    a.p(
        t(
            f"两种方案共同到达的 {after['n']} 条航线中，每公里改线从 {before['replans_km']:.2f} 次降到 {after['replans_km']:.2f} 次。变化更大的是来回转向。按 10° 统计的偏航反转从每公里 {before['yaw_reversals_km']:.2f} 次降到 {after['yaw_reversals_km']:.2f} 次，速度反复变化从 {before['speed_reversals_km']:.2f} 次降到 {after['speed_reversals_km']:.2f} 次。参考曲线在换线时接住位置、速度和加速度，后续动作仍会变化。复测区的长航段策略能进一步减少换线，这项结果还不能外推到新区。",
            f"Over the {after['n']} shared safe arrivals, route changes per kilometre fell from {before['replans_km']:.2f} to {after['replans_km']:.2f}. Back-and-forth motion changed more. Yaw reversals at the 10° threshold fell from {before['yaw_reversals_km']:.2f} to {after['yaw_reversals_km']:.2f} per kilometre. Speed reversals fell from {before['speed_reversals_km']:.2f} to {after['speed_reversals_km']:.2f}. The reference preserves position, velocity and acceleration at the seam. Motion can still change afterwards. The longer courses studied in the review area have yet to be evaluated on the full transfer set.",
        )
    )
    a.links(
        (
            t("逐趟对照 648 条任务", "Inspect all 648 requests"),
            f"web/missions/?panel=transfer&case=low_gate-03&lang={a.lang}",
        ),
        (t("复测区十版", "Review, ten policies"), "reports/missions/review.json"),
        (t("新区两版", "New area, two policies"), "reports/missions/transfer.json"),
        (t("冻结的实验设计", "Recorded design"), "reports/transfer24/protocol.json"),
    )


def switches(t):
    panels = load("transfer24/onboard/columns/comparison")["panels"]
    water = load("transfer24/water/transfer-temporal")["summary"]
    rows = []
    for label, k in (
        (t("单帧读出 · 混合", "One · hybrid"), "one-hybrid"),
        (t("五帧读出 · 混合", "Five · hybrid"), "five-hybrid"),
        (t("自适应 · 要求框", "Adaptive · box"), "adaptive-pair"),
        (t("自适应 · 稠密", "Adaptive · dense"), "adaptive-dense"),
        (t("自适应 · 混合", "Adaptive · hybrid"), "adaptive-hybrid"),
    ):
        r = panels[k]["all"]
        if r["n"] != 168 or r["positive_precise"] != r["box_confirmed_pass"] + r["fallback_pass"]:
            raise ValueError("unexpected box counts")
        rows.append(
            [
                label,
                r["nominal"],
                r["strict"],
                r["box_confirmed_pass"],
                r["fallback_pass"],
                r["false_turns"],
            ]
        )
    return rows, r, water


def unseen(a: Article):
    t = a.t
    rows, r, w = switches(t)
    n = w["overall"]
    a.h3(
        t(
            "只给一句指令，检测框帮了多少忙？",
            "With no destination coordinates, how much did boxes help?",
        )
    )
    a.p(
        t(
            f"新区的第二组有 {r['n']} 条指令，每类 24 条。固定机载前视和下视，不提供巡测图。先看动作、停车和地标附近 10 m 的判据，再检查被选中的像素。至少三个不同机位，且占全部投票机位的三分之二以上，需要有类别正确、首个交点距融合位置不超过 5 m 的证据。同一时刻前视和下视都命中只算一个机位。目标缺席时，正确停车也计入总分。",
            f"The second panel has {r['n']} commands, 24 per family. The fixed forward and downward cameras receive no survey prior. The mission score covers motion, stopping and a 10 m landmark check. The strict audit also requires a correct first-hit class within 5 m of the fused 3D location for at least three poses and at least two thirds of the voting poses. Simultaneous views count once. Correct stops when a cue is absent also contribute to the total.",
        )
    )
    a.table(
        t(
            "同一批指令。两列框支持只统计严格通过的正例。",
            "Matched requests. Box columns count strict positive successes only.",
        ),
        t(
            ["识别", "任务", "严格", "有框", "无框", "误转"],
            ["Reader", "Mission", "Strict", "With box", "No box", "False turns"],
        ),
        rows,
    )
    a.p(
        t(
            f"预先选定的自适应混合方案在 {r['positive']} 条目标存在的指令中严格通过 {r['positive_precise']} 条，其中 {r['box_confirmed_pass']} 条至少一条射线有检测框支持。其余靠稠密感知。另有 {r['negative']} 条目标缺席，误转 {r['false_turns']} 次。这一组有 {r['contacts']} 次接触、{r['incursions']} 次触及禁区。框与像素共同参与，不能把所有成功都归给 YOLO。单帧和五帧只切换局部读出，控制器保留相同的历史。",
            f"The preselected adaptive hybrid passed the strict audit for {r['positive_precise']} of {r['positive']} positive requests. At least one ray had box support in {r['box_confirmed_pass']} of those passes. The others used dense evidence. The {r['negative']} absence controls had {r['false_turns']} false turns. This arm recorded {r['contacts']} contacts and {r['incursions']} fence incursions. A contributing box alone cannot establish that YOLO caused the success. One and five refer to the local readout. The controller retains the same history.",
        )
    )
    comparison = load("transfer24/onboard/columns/comparison")
    effect = comparison["changes"]["adaptive-dense vs adaptive-hybrid"]["strict"]
    count = comparison["panels"]["adaptive-dense"]["all"]["strict"]
    if count != r["strict"] or len(effect["lost"]) != 2 or len(effect["recovered"]) != 2:
        raise ValueError("revisit box decisions")
    a.p(
        t(
            f"把框关掉后严格总数同为 {count}。开框救回了 new_tree-17 和 new_road-18，又丢掉了 new_road-20 和 new_road-22。仅靠总数看不出这种交换。图像语义、三维一致性和正确停车各有作用。单独把局部读出从一帧换成五帧，在这组指令上也没有带来严格总数的增长。",
            f"Disabling boxes gave the same strict total of {count}. Enabling them recovered new_tree-17 and new_road-18 but lost new_road-20 and new_road-22. The aggregate hides that trade. Pixel semantics, 3D consistency and correct stopping all contribute. Switching only the local readout from one to five frames also left the strict total unchanged.",
        )
    )
    extra = []
    for key in ("patrol", "context"):
        scores = load("transfer24/reobserve/transfer-" + key)["counts"]
        extra.append([sum(s[k] for s in scores.values()) for k in ("passed", "strict", "n")])
    a.p(
        t(
            f"另做了一组辅助定位实验。带上之前自动飞行生成的图，动作与严格定位分别通过 {extra[0][0]} 条和 {extra[0][1]} 条。加上州地类后分别是 {extra[1][0]} 条和 {extra[1][1]} 条。两次都用相同的 168 条指令，先验只能在已有相机证据上调整权重。这是看过早期失败后做的探索。离开有先验的地区，应参考上表的机载结果。",
            f"An exploratory localization variant used a previous autonomous survey to reweight current evidence. It passed {extra[0][0]} missions and {extra[0][1]} strict audits. Adding cantonal cover gave {extra[1][0]} and {extra[1][1]}. Both repeated the same 168 requests. This study followed earlier failure analysis. For a place without a prior map, use the onboard results above.",
        )
    )
    a.links(
        (
            t("辅助定位 · 只用巡测", "Survey only"),
            "reports/transfer24/reobserve/transfer-patrol.json",
        ),
        (
            t("辅助定位 · 加州地类", "Survey and cantonal cover"),
            "reports/transfer24/reobserve/transfer-context.json",
        ),
    )
    a.p(
        t(
            f"第三组把同一场景飞两次，只换河流、湖泊或池子这个名词。看到指定水体要执行动作，换成不在场的词要克制住。五帧版本有 {n['both']}/{n['n']} 对两次任务都正确，其中 {w['strict_pairs']} 对通过更严的定位检查。这是辨别名词的能力边界。沿一条已知河道飞得好，仍然可能把别的水面当作目标。",
            f"The third panel repeats a scene with only the requested water noun changed. The aircraft must respond to a present river, lake or pool and withhold action for an absent alternative. The five-frame version passed both requests in {n['both']}/{n['n']} pairs. {w['strict_pairs']} pairs also passed the stricter localization check. Following a known corridor can work well even when recognition confuses two kinds of water.",
        )
    )
    a.p(
        t(
            "三组任务分别报告。设计文件在本地记录，未经外部时间戳认证。三个预选主方案均保留完整分母。长航段、其他巡测引导、转动相机和部分水体识别变体只完成了探索，未用部分结果推算全组通过率。相邻街区共享环境，任务数量也不等于独立城市的数量。",
            "The three panels keep separate denominators. The design was recorded locally without an external timestamp. All three primary arms include every request. Exploratory alternatives for longer courses, survey guidance, steerable cameras and water recognition were incomplete. Their partial runs supply no full-panel rates. Nearby districts share scenery, so these missions do not represent independent cities.",
        ),
        "note",
    )
    a.links(
        (
            t("逐次判定 CSV", "Per-command CSV"),
            "reports/transfer24/onboard/columns/comparison.csv",
        ),
        (t("前视和下视消融", "View ablations"), "reports/transfer24/onboard/comparison.json"),
        (t("光学模型对照", "Optical models"), "reports/transfer24/onboard/optics/comparison.json"),
        (t("水体成对结果", "Water pairs"), "reports/transfer24/water/transfer-temporal.json"),
    )
