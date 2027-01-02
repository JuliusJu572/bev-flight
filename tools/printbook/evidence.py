"""Tables rebuilt directly from the released scorecards."""

from __future__ import annotations

from article.evidence import load, rows

from .layout import Book, cols, h, metrics, note, p, read, source, table


def missions(b: Book):
    t = b.t
    d = load("urban-results")["governed"]
    if not d["accepted"] or d["unsafe"] or d["contacts"]:
        raise ValueError("review safety flags")
    family = {
        "fixed": t("定高穿行", "Fixed altitude"),
        "corridor": t("沿河走廊", "River corridor"),
        "bend": t("弯曲支流", "River bends"),
        "roofs": t("楼顶禁飞", "Roof bans"),
        "closures": t("多重禁区", "Multiple fences"),
        "relief": t("大落差", "Altitude change"),
        "patrol": t("多点巡检", "Patrol"),
        "search": t("视觉搜索", "Visual search"),
    }
    all_rows = [r for r in rows("governor/large/urban-flights") if r["group"] in family]
    all_rows.extend(
        dict(r, group="bend")
        for r in rows("governor/large/urban-curves")
        if r["variant"] == "rules"
    )
    body = []
    for group, name in family.items():
        subset = [r for r in all_rows if r["group"] == group]
        scores = []
        for suffix in ("level", "rest", "glare", ""):
            launches = [r for r in subset if r["case"].endswith(suffix)]
            scores.append(f"{sum(r['case'] not in d['failed'] for r in launches)}/{len(launches)}")
        body.append([name, *scores, str(sum(float(r["time_in_band_s"]) > 0 for r in subset))])
    early = d["original_including_disconnected"]
    band = d["soft_band"]
    n, m = d["successes"], d["missions"]
    controls = d["controls"]
    b.page(
        t("完成一趟任务，要过哪些关", "What counts as completion?"),
        t(
            "主评测  /  五块开发地图  /  Large · 上限 9 m/s",
            "Five development tiles  /  Large · 9 m/s cap",
        ),
        t(
            "每类四条线路或搜索航段，分别平飞起步、静止偏航起步和带图像扰动的偏航起步。目标是总体和每一类的完成率都超过 90%。",
            "Each family has four routes or search patterns. Each launches level, at rest with a yaw change, and with perturbed images and heading. The target was above 90% overall and in every family.",
        ),
        metrics(
            (f"{n}/{m}", t("正向任务完成", "Missions completed")),
            (f"{controls['passed']}/{controls['total']}", t("负例符合预期", "Correct controls")),
            (str(len(d["contacts"])), t("仿真检出碰撞", "Simulated contacts")),
        ),
        table(
            t(
                "同一路线三次起飞  ·  末列是至少进入一次 5 m 风险带的任务数",
                "Three launches per route  ·  Last column counts flights entering the 5 m band",
            ),
            t(
                ["类型", "平飞", "静止", "扰动", "合计", "进入风险带"],
                ["Family", "Level", "Rest", "Noisy", "Total", "Entered band"],
            ),
            body,
            css="dense",
        ),
        p(
            t(
                f"共 {band['entries']} 次进入风险带，其中 {band['completed_inside']} 次完成。带内里程占全程 {band['fraction_of_distance']:.1%}。上述仿真按段检查机体与柱体接触、越界、禁区和动力学限制，未检出违规。相同路线重复起飞，这些样本并不独立。",
                f"Of {band['entries']} missions that entered the band, {band['completed_inside']} finished. The band accounted for {band['fraction_of_distance']:.1%} of distance. Segment checks found no contact, boundary, exclusion or dynamics violation. Repeated launches on one route are correlated.",
            )
        ),
        h(t("到达坐标只是第一步", "Arrival is only the first test")),
        p(
            t(
                "进入目标 1.75 m 内，以不超过 0.65 m/s 的速度保持 1 秒。一般限时 210 秒，第 4 条搜索航线预设 260 秒。定高偏差不超过 0.1 m，大落差至少 50 m。沿河要求至少 80% 里程在水体 20 m 内。巡检点按序访问，搜索要锁定并停在参考目标水平 10 m 内。",
                "Hold within 1.75 m at no more than 0.65 m/s for one second. Flights have 210 s, except the fourth survey with a preset 260 s. Fixed height allows 0.1 m variation. Relief routes change height by at least 50 m. River flights need 80% of distance within 20 m of water. Patrols visit stops in order. Searches require a lock and stop within 10 horizontal metres of the reference target.",
            )
        ),
        note(
            t("分母如何确定", "Accounting for the blocked route"),
            t(
                f"原七类中有一条路线被楼顶禁区完全封闭。三次起飞保留为无路测试，正向组补一条连通路线。沿用最早名单，把三次无路计作未到达，结果为 {early['arrivals']}/{early['total']}。另有 12 次目标缺席和 12 次关闭沿河偏好的对照，均未算作正向任务。",
                f"Roof bans disconnected one original route. Its three launches became no-path controls. A connected route filled the positive group. Counting the disconnected launches as misses in the original seven families gives {early['arrivals']}/{early['total']}. Twelve absent-target runs and twelve river-off comparisons stay outside the positive count.",
            ),
        ),
        read(
            (t("逐次查阅任务", "Inspect each flight"), b.web + "#results"),
            (t("原始任务清单", "Task list"), source("reports/urban-tasks-initial.json")),
            (t("验收代码", "Scoring code"), source("tools/city_scores.py")),
        ),
        css="tight",
    )


def search(b: Book):
    t = b.t
    data = load("grounding-check")
    yes = [r for r in data["checks"] if r["present"]]
    no = [r for r in data["checks"] if not r["present"]]
    if (
        len(yes) != 2
        or not all(r["locked"] and r["pass_mission"] for r in yes)
        or not all(r["status"] == "search_exhausted" and not r["locked"] for r in no)
    ):
        raise ValueError("review text search claims")
    probe = load("probe-summary")
    frames = sum(r["frames"] for r in probe.values())
    hits = sum(r["court_track_boxes"] for r in probe.values())
    front = []
    for k, label in [
        ("zurich", t("红土网球场", "Clay courts")),
        ("stadium", t("椭圆跑道体育场", "Running-track stadium")),
    ]:
        stamp = b.data(k + "-data")["firstLock"]
        front.append(
            b.photo(
                k + "-target.png",
                label + t(f"  ·  第 {stamp:g} 秒确认", f"  ·  Lock at {stamp:g} s"),
            )
        )
    b.page(
        t("只说地点，没有终点坐标", "A place name without a pin"),
        t("目标搜索  /  下视相机与文本", "Search  /  Nadir vision and text"),
        t(
            "一大片绿地容易和足球场混淆。我改选成排红土球场和椭圆跑道。给飞机一段搜索航线和目标类别，把最终中心坐标留给它自己估计。",
            "A lawn can look like a football pitch. I chose rows of clay courts and an oval track, giving the aircraft a survey leg and a target class while leaving the centre unknown.",
        ),
        cols(*front),
        p(
            t(
                "上图来自 Large 主回放。下视检测器在 384 × 256 的画面中寻找几何轮廓，用相机姿态和模拟深度反投影，来自不同机位的三次定位一致才确认。搜完整段仍未确认就报告未找到。",
                "The Large replays above use geometric detection. A 384 × 256 nadir image supplies a candidate outline. Pose and simulated depth project it onto the map. Three consistent locations from different poses establish a lock. An exhausted survey can return no target.",
            )
        ),
        h(t("给同一张图换一个描述", "Changing the requested place")),
        p(
            t(
                f"在五段航线的 {frames} 个固定机位上，YOLO-World M v2 使用 12 个提示词、阈值 0.02，输出 {hits} 个相关框。CLIP 比较 11 个描述，球场航段有 {probe['zurich']['clay_top']}/20 张把红土球场排第一，跑道航段有 {probe['stadium']['stadium_top']}/20 张把跑道体育场排第一。图像没有逐帧框标注，这些是输出次数。",
                f"Across {frames} fixed poses on five survey legs, YOLO-World M v2 gave {hits} relevant boxes with 12 prompts at a 0.02 threshold. CLIP ranked 11 captions. Courts came first in {probe['zurich']['clay_top']}/20 court views and the stadium in {probe['stadium']['stadium_top']}/20 track views. These count outputs. There are no hand-labelled boxes for scoring detection.",
            )
        ),
        table(
            t(
                "另测 Portable + CLIP  ·  两次有目标的飞行",
                "Separate Portable + CLIP check  ·  The two positive searches",
            ),
            t(
                ["请求", "通过筛选", "确认时刻", "结束水平误差"],
                ["Request", "Accepted frames", "Lock", "Final XY error"],
            ),
            [
                [
                    t(r["request"], ["Clay courts", "Track stadium"][r["requested_key"]]),
                    f"{r['accepted']}/{r['frames']}",
                    f"{r['lock_s']:g} s",
                    f"{r['target_error_m']:.2f} m",
                ]
                for r in yes
            ],
        ),
        p(
            t(
                f"目标词需排第一，且相对分数至少为 {data['threshold']:.2f}，再由几何检测定位。五个负例都没有误锁，其中两次只换目标词。这七趟使用开发航线，不加入正式任务，也不足以估算开放词汇搜索成功率。",
                f"The prompt must rank first with a relative score of at least {data['threshold']:.2f}. Geometry then supplies the position. Five negative checks had no false locks, including two prompt swaps. These seven development trials are outside the benchmark and too few for an open-vocabulary success rate.",
            )
        ),
        note(
            t("语言层的边界", "Language support"),
            t(
                "当时没有实现语言层。这次接受两类目标的中英文短语。沿河、楼顶禁飞与高度带仍用结构化规则。未来的视觉语言模型可以提出任务，规则和坐标仍要单独检查。",
                "The historical language layer remained a proposal. The optional filter accepts phrases in Chinese and English for two targets. Corridors, exclusions and altitude limits remain structured inputs. Future language models could propose tasks for a separate rule and coordinate check.",
            ),
        ),
        read(
            (t("查看 100 张图", "Inspect 100 views"), b.site("targets.html")),
            (t("七趟搜索记录", "Seven search logs"), source("reports/grounding-check.json")),
        ),
        css="tight",
    )


def limits(b: Book):
    t = b.t
    reg = load("regression")
    probes = reg["probe_counts"]
    cases = load("failures")
    if not reg["passed"] or len(cases) != reg["recovered"] or sum(probes.values()) != len(cases):
        raise ValueError("inconsistent failure audit")
    d = load("map-stress")
    data = d["conditions"]
    titles = {
        "intact": t("原始观测", "Intact"),
        "ambiguous_obstacles": t("楼和树平分概率", "Equal tree and roof mass"),
        "no_classes": t("全改为其他类", "All labelled other"),
        "low_mean": t("仅均值 −2 m", "Mean only −2 m"),
        "low_envelope": t("整套高度 −2 m", "All heights −2 m"),
        "high_envelope": t("整套高度 +2 m", "All heights +2 m"),
        "no_proximity": t("去掉距离项", "No distance term"),
        "low_without_proximity": t("整套 −2 m，去掉距离项", "All −2 m, no distance term"),
    }
    if set(titles) != set(data) or any(v["missions"] != 8 for v in data.values()):
        raise ValueError("incomplete stress test")
    rows = [
        [
            label,
            f"{d['passed']}/{d['missions']}",
            ", ".join(d["contacts"]) or "—",
            f"{d['mean_water_share']:.1%}",
            f"{d['fraction_in_band']:.1%}",
        ]
        for k, label in titles.items()
        for d in [data[k]]
    ]
    if data["low_envelope"]["contacts"] != ["crossing"] or data["low_without_proximity"][
        "contacts"
    ] != ["skyline"]:
        raise ValueError("refresh contact analysis")
    b.page(
        t("把树当成楼，或把楼看低了", "A wrong class or a low roof?"),
        t("失效分析  /  64 次闭环干预", "Failures  /  64 closed-loop interventions"),
        t(
            "固定 8 条苏黎世航线、起飞状态和随机种子。每种条件都从头飞，改动五帧融合后的预测或规划代价。判碰仍然用原始柱体和实际飞过的航段。",
            "Fly eight Zürich routes from the same launches and seeds. Change one map condition or cost after five-frame fusion. Contact tests still use the original solids and actual traversed segments.",
        ),
        table(
            t(
                "Large  ·  近水列为两条沿河任务的里程占比均值  ·  末列为 5 m 风险带内里程占比",
                "Large  ·  Near water averages two river flights  ·  Band measures distance inside 5 m",
            ),
            t(
                ["改动", "完成", "发生碰撞的航线", "近水", "带内"],
                ["Intervention", "Passed", "Contact on", "Near water", "In band"],
            ),
            rows,
            css="dense",
        ),
        p(
            t(
                "不确定一格是楼还是树，依然有机会绕开。只压低高度均值，独立测距区间还能纠偏。把所有类别都抹掉，弯河任务到了终点却偏离河道。几何证据可以帮助避障，沿河仍需要语义。",
                "A tree mistaken for a building still has a measured surface. A biased mean can be corrected within an intact range interval. With semantics erased, the bend flight reaches its goal but misses the river. Geometry alone cannot express “follow water”.",
            )
        ),
        note(
            t("代价不能保证安全", "A cost cannot guarantee safety"),
            t(
                "地面、均值和测距上下界同时低估 2 m 时，保留距离项在 crossing 碰撞，去掉它在 skyline 碰撞，各一次。两次都保留不确定性项。这里没有证据说明距离项能减少这类碰撞。系统性偏差需要额外的标定与故障检测。",
                "Shift ground, mean and both bounds down by 2 m. There is a collision on crossing with the distance term and on skyline without it. Both retain uncertainty costs. One contact in each condition gives no evidence of a reduction. A shared bias calls for independent calibration checks.",
            ),
            True,
        ),
        h(t("回到最早的 21 个失败", "Revisiting the first 21 misses")),
        p(
            t(
                f"另一个历史回归集用旧版程序化场景固定权重做诊断。复现最后一次规划请求后，{probes['height']} 次只换可见格高度就能解除当时的阻塞，{probes['semantic']} 次只换类别即可，{probes['alarm']} 次两者都换仍被前视警报拦住。分别修正近处复测、粗格占用记录和刹停复看。",
                f"A separate legacy suite keeps the original procedural scenes and weights. At the last planning request, correcting visible heights unblocked {probes['height']} cases and classes alone unblocked {probes['semantic']}. In {probes['alarm']}, the front alarm persisted even after both changes. I revised nearby rechecks, coarse occupancy and stop-and-look behaviour.",
            )
        ),
        p(
            t(
                f"一次决策恢复不保证全程成功。我又逐条从头飞，CPU 和 MPS 分别完成 {reg['cpu_arrivals']}/{reg['reachable']} 和 {reg['mps_arrivals']}/{reg['reachable']}，原先 {reg['retained']} 条成功全保留。这个回归集没有并入苏黎世成绩。",
                f"One recovered decision cannot prove arrival. Full reruns gave {reg['cpu_arrivals']}/{reg['reachable']} on CPU and {reg['mps_arrivals']}/{reg['reachable']} on MPS, retaining all {reg['retained']} previous successes. None enter the Zürich score.",
            )
        ),
        read(
            (t("逐次干预", "Interventions"), source("reports/map-stress.csv")),
            (t("21 条诊断记录", "All 21 failures"), source(t("FAILURES.zh-CN.md", "FAILURES.md"))),
            (t("回归检查", "Regression"), source("reports/regression.json")),
        ),
    )
