"""Present route-level outcomes, with and without an aerial prior."""

from __future__ import annotations

from statistics import mean

from .evidence import load
from .layout import Article

TITLES = {
    "low": ("定高穿行", "Fixed altitude"),
    "canopy": ("树冠间穿行", "Canopy"),
    "double": ("两处禁飞区", "Two closures"),
    "roofs": ("屋顶禁飞", "Restricted roofs"),
    "relief": ("起伏地形", "Relief"),
    "checkpoints": ("按序巡检", "Ordered sites"),
    "road": ("沿路", "Road"),
    "river": ("沿河", "River"),
    "across": ("跨街区", "Cross-district"),
    "across_blocked": ("跨区绕禁飞区", "Cross-district with fences"),
}


def ratio(d):
    return f"{d['passed']}/{d['total']}"


def districts(a: Article):
    t = a.t
    manifest = load("district-tasks")
    tasks = manifest["tasks"]
    local = load("districts/view-onboard")
    aided = load("districts/view")
    groups = aided["summary"]["groups"]
    if (
        set(groups) != TITLES.keys()
        or set(tasks) != set(local["cases"])
        or set(tasks) != set(aided["cases"])
    ):
        raise ValueError("route inventory")
    for k in tasks:
        x, y = local["cases"][k], aided["cases"][k]
        if x["task_sha"] != y["task_sha"]:
            raise ValueError("unmatched district flights")
        if tasks[k]["group"] not in ("road", "river"):
            for col in ("distance_m", "time_s", "status", "end", "replans"):
                if x[col] != y[col]:
                    raise ValueError("the prior changed an unrelated mission")
    s = aided["summary"]
    stats = []
    for key, title in TITLES.items():
        flights = [aided["cases"][k] for k, v in tasks.items() if v["group"] == key]
        distance = sum(r["distance_m"] for r in flights)
        stats.append(
            [
                t(*title),
                ratio(local["summary"]["groups"][key]),
                ratio(groups[key]),
                f"{distance / 1000:.2f}",
                f"{mean(r['replans'] for r in flights):.1f}",
                f"{mean(r['observations'] for r in flights):.1f}",
            ]
        )
    a.h3(t("飞到终点，算完成了吗？", "A finish line and a route constraint"))
    a.p(
        t(
            f"我把苏黎世切成 1 km 见方的图块，在其中 {len(manifest['tiles'])} 块上预先选了 120 条任务。{manifest['endpoint_count']} 个起终点在城市坐标系里互不重复，任意两点至少相距 {manifest['min_spacing_m']:g} m。跨区任务拼接四个邻接图块，先把高度换到同一基准。出题时会看地形和标注，避免出现空的禁飞区或毫无障碍的测试。飞行时不能查询答案。",
            f"I selected 120 missions covering {len(manifest['tiles'])} one-kilometre squares of Zürich before flying them. All {manifest['endpoint_count']} endpoints are distinct in city coordinates and at least {manifest['min_spacing_m']:g} m apart. Cross-district routes join four adjacent tiles on a common height datum. Terrain and reference labels help construct meaningful challenges such as fences that actually block the direct line. The pilot cannot query those answers.",
        )
    )
    a.p(
        t(
            "两组用同一台 Lite 模型、同一起飞状态、同一随机种子和同一套运动约束。只有沿路与沿河任务读取可选的航拍先验。它是从 RGB 离线预测的类别概率图。引导线沿高概率的相邻格延伸，偏离时逐渐加价。桥下看不见水，代价线还能越过缺口。至于前方能不能飞，仍要看本机测到的高度和禁飞规则。",
            "Both runs use Lite with identical launches, noise seeds and dynamics. Only road and river tasks consult the optional aerial prior. This offline RGB prediction connects probable neighbouring cells and increases the cost of moving away from that chain. It can bridge a break in the river near an overpass. Onboard height measurements and airspace rules still determine which edges are admissible.",
        )
    )
    a.table(
        t(
            "每类 12 条，末三列取有先验配置",
            "12 per family. The final three columns describe the assisted configuration",
        ),
        t(
            ["任务", "只看机载", "可用航拍先验", "合计 km", "平均重规划次数", "平均观测次数"],
            ["Family", "Onboard", "Prior available", "Total km", "Mean replans", "Mean scans"],
        ),
        stats,
    )
    clean, loss = (s["weather"][k] for k in ("clean", "perturbed"))
    a.p(
        t(
            f"有先验时共完成 {ratio(s)}，里程 {s['flown_km']:.2f} km。原图 {ratio(clean)}，曝光和噪声扰动 {ratio(loss)}。8、12、20 m/s 三档分别为 {'、'.join(ratio(s['speeds'][k]) for k in ('8', '12', '20'))}。这组包含调试过的区域，不能估算陌生城市的成功率。三个速度档是任务分组，同一路线换速度的对照另见三档试飞。",
            f"With the prior available, {ratio(s)} passed over {s['flown_km']:.2f} km. Clean runs scored {ratio(clean)} and perturbed runs scored {ratio(loss)}. The 8, 12 and 20 m/s groups scored {', '.join(ratio(s['speeds'][k]) for k in ('8', '12', '20'))}, respectively. These include development areas and cannot estimate performance in another city. The speed groups contain different routes. The separate speed experiment repeats each route at three settings.",
        )
    )
    optics(a, local, aided)
    view_and_memory(a)
    a.h3(t("用同样的视野，替换一次语义", "Changing only what a visible cell is called"))
    a.p(
        t(
            "沿河或沿路必须到达终点，且至少 80% 的实际航程落在相应参考地物周围 20 m 内。这里的 20 m 是事后评分范围。A* 里用的是 10 m 软偏好带，水面概率越高，通行代价越低。两者都不改变碰撞检查。",
            "A corridor flight must arrive and spend at least 80% of its travelled distance within 20 m of the requested reference feature. That 20 m is the scoring radius. The planner uses a soft 10 m preference with a gradual discount for evidence such as water probability. Neither changes collision checks.",
        )
    )
    table = []
    for path, label in [
        ("districts/carry-onboard", ("机载观测", "Onboard")),
        ("ablations/corridor/visible-labels", ("可见格换参考类别¹", "Visible reference classes¹")),
        (
            "ablations/corridor/visible-topology",
            ("可见参考类别和局部连线¹", "Visible references and local links¹"),
        ),
        ("districts/flight", ("机载观测和航拍概率图", "Onboard plus RGB prior")),
    ]:
        study = load(path)
        rows = {k: r for k, r in study["cases"].items() if tasks[k]["group"] in ("road", "river")}
        if len(rows) != 24 or any(
            r["task_sha"] != aided["cases"][k]["task_sha"] for k, r in rows.items()
        ):
            raise ValueError("unpaired corridor experiment")
        by = study["summary"]["groups"]
        table.append(
            [
                t(*label),
                sum(r["status"] == "arrived" for r in rows.values()),
                ratio(by["road"]),
                ratio(by["river"]),
                f"{sum(r['distance_m'] for r in rows.values()) / 1000:.2f}",
            ]
        )
    a.table(
        t(
            "同一批 24 条走廊任务，使用上一版终点处理",
            "Same 24 corridors with the preceding terminal policy",
        ),
        t(
            ["输入", "到达", "沿路合格", "沿河合格", "合计 km"],
            ["Evidence", "Arrivals", "Road passed", "River passed", "Total km"],
        ),
        table,
    )
    a.p(
        t(
            "¹ 中间两行是定位原因的实验。只把当时可见的格子换成弱监督参考类别，保持遮挡、测距噪声和飞行约束。即使给了这部分答案，仍会错过岔路。看清身下是哪一条路，不能告诉飞机两个街区外哪条支路还通着。预先知道连通性的好处伴随代价，绕行更长、需要事先处理航片，而且道路改建后旧图可能误导。每种方案都重新闭环飞行，后续看到的画面会随选路而变化。",
            "¹ The middle rows are diagnostic interventions. They supply weak reference categories only at currently visible cells, preserving occlusion, range noise and flight constraints. Even then the pilot can choose the wrong fork. Seeing the street below does not reveal which branch continues two blocks away. A prior can lead to longer detours, takes preprocessing and may become stale after roadworks. Each intervention runs a fresh closed loop, so later views depend on the chosen path.",
        ),
        "footnote",
    )
    a.links(
        (t("看沿路第七条", "Inspect road 7"), f"web/districts.html?trial=d-road-07&lang={a.lang}"),
        (
            t("跨区绕飞", "Cross-district detour"),
            f"web/districts.html?trial=d-across_blocked-10&lang={a.lang}",
        ),
        (t("查看 120 条结果", "All 120 results"), "reports/districts/view.json"),
        (t("无先验对照", "Onboard control"), "reports/districts/view-onboard.json"),
        (t("可见格诊断", "Visible-cell intervention"), "tools/corridor_diagnostic.py"),
    )

    from .follows import corridor

    corridor(a)
    from .expansion import describe

    describe(a)


def optical_costs():
    base = load("districts/view-onboard")
    keys = [k for k in base["cases"] if k.split("-")[0] in ("road", "river")]
    for path in ("view-onboard", "context", "context-steady", "view", "steady"):
        d = load("districts/" + path)
        samples = [d["cases"][name] for name in keys]
        if len(samples) != 24 or any(
            r["task_sha"] != base["cases"][r["case"]]["task_sha"] for r in samples
        ):
            raise ValueError("unpaired optical test")
        s = d["summary"]
        yield [
            sum(r["status"] == "arrived" for r in samples),
            ratio(s["groups"]["road"]),
            ratio(s["groups"]["river"]),
            sum(r["pass_mission"] for r in samples),
            sum(r["replans"] for r in samples),
            f"{mean(r['yaw_travel_deg'] for r in samples):.1f}°",
            len(set(s["unsafe"]) & set(keys)),
        ]


def optics(a, local, aided):
    t = a.t
    labels = [
        t("机载双视角", "Two onboard views"),
        t("加斜视相机与局部引导", "Oblique + local guide"),
        t("斜视与较软的转向引导", "Oblique + soft turning guide"),
        t("航片引导", "Aerial guide"),
        t("较软的航片转向引导", "Soft aerial turning guide"),
    ]
    counts = list(optical_costs())
    x, y, z = counts[:3]
    s = local["summary"]
    a.h3(t("去掉航片，能靠多看一眼补回来吗？", "How far can an extra onboard view take us?"))
    a.p(
        t(
            f"原始双视角让 {s['arrivals']} 架次到达，只有 {ratio(s)} 做完任务。其余 {s['total'] - s['passed']} 条都在沿河或沿路时走了近路。我给机载模型再加一个 512 × 336 的斜视图，用它修正已看见的格子，再在局部概率图上找连通的引导线。它不读取航片。24 条中合格数从 {x[3]} 增加到 {y[3]}，离有先验的 {counts[3][3]} 条还有差距。",
            f"The twin views brought {s['arrivals']} flights to the goal, but only {ratio(s)} met the task. The {s['total'] - s['passed']} misses were road or river shortcuts. A 512 × 336 oblique image revises visible cells, then a local guide connects likely neighbours. Without aerial input this took corridor passes from {x[3]} to {y[3]} of 24, compared with {counts[3][3]} with the prior.",
        )
    )
    a.table(
        t(
            "终点处理相同，航向累计变化取每趟均值",
            "Same terminal logic. Mean total heading change per flight",
        ),
        t(
            ["输入与策略", "到达", "沿路", "沿河", "通过", "重规划数", "航向变化", "违规"],
            [
                "Input and policy",
                "Arrived",
                "Road",
                "River",
                "Passed",
                "Replans",
                "Yaw travel",
                "Violations",
            ],
        ),
        [[label, *r] for label, r in zip(labels, counts, strict=True)],
    )
    a.p(
        t(
            f"引导线上的缺口罚价从 19 改为 5，再加转向代价，航片组减少了 {counts[3][4] - counts[4][4]} 次重规划。把同样的改动搬到局部引导上，合格数反而退到 {z[3]}。局部视野里常有大片未知区，桥和岔路以外的信息必须打折看待。这组同时改变了相机和引导规则，无法单独估计相机的贡献。",
            f"Reducing the gap surcharge from 19 to 5 and adding a turn cost saved {counts[3][4] - counts[4][4]} replans with the aerial prior. Applying that same change to local guidance reduced passes to {z[3]}. The local view leaves large gaps beyond bridges and forks. The camera and guidance changed together, so these results cannot isolate the camera's contribution.",
        )
    )
    if not (aided["summary"]["total"] == s["total"] and counts[3][6] == 0):
        raise ValueError("inspect optical safety")
    a.links(
        (t("斜视试飞", "Oblique runs"), "reports/districts/context.json"),
        (t("较软的局部引导", "Soft local guide"), "reports/districts/context-steady.json"),
    )


def opening_rows(t):
    lines = []
    labels = {
        "context": t("单斜视", "Oblique"),
        "wide": t("三路广角", "Three wide views"),
        "context-steer": t("调转向代价", "Turn cost"),
        "context-lines": t("加短距离连线", "Short extensions"),
        "context-carry": t("再记住分支", "Branch memory"),
    }
    for scope, place in (
        ("district", t("街区", "District")),
        ("expansion", t("扩展", "Extension")),
    ):
        baseline = load("wide/" + scope + "-context")["cases"]
        for mode in labels if scope == "district" else ("context", "wide"):
            d = load("wide/" + scope + "-" + mode)
            cases = d["cases"]
            s = d["summary"]
            if (
                len(cases) != 24
                or s["unsafe"]
                or d["settings"]["prior"] is not None
                or any(
                    row["task_sha"] != cases[k]["task_sha"]
                    or row["opening"]["input_sha"] != cases[k]["opening"]["input_sha"]
                    for k, row in baseline.items()
                )
            ):
                raise ValueError("unpaired opening records")
            lines.append(
                [
                    place,
                    labels[mode],
                    f"{s['vision']['all']['miou']:.2%}",
                    ratio(s["groups"]["road"]),
                    ratio(s["groups"]["river"]),
                    ratio(s),
                    s["replans"],
                ]
            )
    return lines


def view_and_memory(a):
    t = a.t
    rows = opening_rows(t)
    a.h3(
        t(
            "第一帧看得更清楚，为什么会飞错？",
            "A better opening view can still lead to a wrong turn",
        )
    )
    a.p(
        t(
            "我把一台斜视核对相机换成三台广角相机，每台水平视场 128°，俯视 40°，配一版重新训练的核对模型。两组都保留原有前视、下视和测距。飞起来以后，航线一分开，输入也就不同了。所以我只在起飞的同一时刻，检查同一批可见格的六类语义。起点、机载原图、可见格编号和高度记录都通过了配对检查。",
            "I replaced the oblique verifier with three wide cameras, each with a 128° horizontal field and 40° downward tilt, and trained its verifier. Both systems kept the forward, downward and range inputs. Once their flights diverge the observations differ. I therefore measured six-class recognition on the same visible cells at launch, checking the starting position, primary image, cell IDs and height estimates for each pair.",
        )
    )
    a.table(
        t(
            "只用机载输入 · 头一帧比识别，整趟比完成率 · 重规划为 24 趟合计",
            "Onboard only. First-frame recognition, full-flight results and total replans for each 24.",
        ),
        t(
            ["区域", "设置", "首帧 mIoU", "沿路", "沿河", "通过", "重规划"],
            ["Area", "Variant", "First mIoU", "Road", "River", "Passed", "Replans"],
        ),
        rows,
    )
    original, wide = (load("wide/district-" + k)["cases"]["river-06"] for k in ("context", "wide"))
    a.p(
        t(
            f"街区组的 river-06，两次都到了终点。换用广角后，沿河贴合率从 {original['within_20m_water']:.1%} 降至 {wide['within_20m_water']:.1%}，重规划从 {original['replans']} 次增加到 {wide['replans']} 次。六类平均分同时统计屋顶、树木和空地。它没有检查水面在下一个街口是否连得上。两组一起改变了相机和核对模型，还不能把变化归给某一个部件。",
            f"Both flights reached the goal on district river-06. With the wide setup, water adherence fell from {original['within_20m_water']:.1%} to {wide['within_20m_water']:.1%} and replans rose from {original['replans']} to {wide['replans']}. A six-class average also rewards recognition of roofs, trees and open ground. It does not test whether a ribbon of water connects through the next crossing. The camera and the verifier changed together, so this cannot isolate either cause.",
        )
    )
    a.p(
        t(
            "我还在单斜视组改变了转向和缺口代价，再逐步加入两条规则。第一条把连续四处观测沿同一方向向前外推，最多 60 m，越远越不可信。第二条在最初 75 m 内给上一条仍有支持的分支一点偏好。它们只改变软代价，不能更新占用或把未见处变成已见。加连线比单调转向代价多通过两趟，仍未超过原模型。遇到支路时，保留错误的方向也会有代价。",
            "Starting with revised turning and gap costs on the oblique setup, I added two rules in sequence. Four aligned observations support a fading extrapolation of up to 60 m. A second rule favours a still-supported previous branch over the first 75 m. They can only influence costs, never occupancy or visibility. Extrapolation recovered two passes over the revised turn costs but fell short of the original. Commitment also has a cost at a fork.",
        )
    )
    revisit = load("districts/revisit")["summary"]
    a.p(
        t(
            f"还有一组允许先飞过同一条航线。我只保留首趟观测的类别概率与计数，丢掉高度、飞行轨迹和参考标注。第二次从同一点起飞，通过数由 {revisit['first']['passed']} 变为 {revisit['second']['passed']}。补回 {len(revisit['gained'])} 条，同时丢掉 {len(revisit['lost'])} 条，只有 {revisit['strict_pair']} 条两次都通过。两次合计飞行 {revisit['total_km']:.1f} km，不能把第二次的成绩记成首次探索。",
            f"I also tried flying each route twice. Only the first pass’s observed class scores and counts survived. No height, path or reference labels were retained. Passes rose from {revisit['first']['passed']} to {revisit['second']['passed']}, with {len(revisit['gained'])} recoveries and {len(revisit['lost'])} losses. Only {revisit['strict_pair']} passed twice. Together the two rounds took {revisit['total_km']:.1f} km. The repeat is not a first visit.",
        ),
        "note",
    )
    a.links(
        (t("广角核对", "Wide verification"), "reports/wide/district-wide.json"),
        (t("外推与记忆", "Extrapolation and memory"), "src/bevflight/vision/continuation.py"),
        (t("重新飞一遍", "Second visits"), "reports/districts/revisit.json"),
        (t("扩展组结果", "Extension cases"), "reports/wide/expansion-wide.json"),
    )
