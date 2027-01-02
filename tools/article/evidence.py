"""Summaries are computed from the measured reports for this publication."""

from __future__ import annotations

import csv
import json
from statistics import mean

from .layout import ASSETS, ROOT, Article


def load(name):
    return json.loads((ROOT / "reports" / f"{name}.json").read_text(encoding="utf8"))


def rows(name):
    with (ROOT / "reports" / f"{name}.csv").open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def vision(a: Article):
    t = a.t
    names = ["compact", "small", "base", "large"]
    final = [load(f"urban-city-{s}") for s in names]
    dev = final[-1]
    reserve = load("urban-reserve")
    prior = load("urban-blind-large")
    train = json.loads((ROOT / "examples/zurich/mesh/training.json").read_text())
    count = train["pairs"]
    a.p(
        t(
            f"带真实建筑几何的测距融合头这一轮用了 19 块训练地图、608 条短片、{count:,} 个时刻，五个方向共 {count * 5:,} 张图。每段 3 至 7 帧，名义起始离地高度覆盖 16 至 165 m，水平速度在 2 至 7.5 m/s 之间。对运动场、道路和水体做定向抽样。开发集按各条件中较低的五帧 BEV mIoU 选模型。",
            f"The mesh training pass for the range heads used 19 training tiles, 608 clips and {count:,} timestamps, or {count * 5:,} views across five cameras. Clips have 3 to 7 frames, nominal starting heights between 16 and 165 m above terrain and horizontal speeds of 2 to 7.5 m/s. Sampling favours sports areas, roads and water. Selection uses the lower of the two development five-frame BEV scores.",
        )
    )
    a.p(
        t(
            "训练时，若屋顶三角形穿过方格，就用整个三角形的顶点估计高度上界。后续我发现这会高估斜屋顶边缘。正式评测先把三角形裁到格内再算高度，训练输入的原始版本也单独保留。选型表里的四版模型都在修正后的几何上测试。",
            "For training I used the highest vertex of each triangle touching a cell. That can overstate height near a sloping roof edge. I later clipped triangles to cell boundaries before evaluating all four models. The original training inputs remain available separately.",
        ),
        "footnote",
    )
    a.table(
        t(
            "开发集 · 五块街区，按混淆矩阵合并",
            "Development · five tiles, pooled confusion matrices",
        ),
        t(
            ["主干", "图像¹", "AbsRel", "单帧 BEV", "五帧 BEV", "扰动五帧"],
            ["Backbone", "Image¹", "AbsRel", "1-frame BEV", "5-frame BEV", "5-frame noisy"],
        ),
        [
            (
                s.title(),
                f"{d['clean']['image_miou_excl_sky']:.2%}",
                f"{d['clean']['image_absrel']:.4f}",
                f"{d['clean']['one']['miou']:.2%}",
                f"{d['clean']['five']['miou']:.2%}",
                f"{d['perturbed']['five']['miou']:.2%}",
            )
            for s, d in zip(names, final, strict=True)
        ],
    )
    a.p(
        t(
            "¹ 图像为回投后前视和下视的六类 mIoU，忽略天空。BEV 为相同可见格上的六类 mIoU。AbsRel 是深度绝对相对误差，越低越好。四版共享测距融合头，训练史不同，表格比较实际可用配置，不能把差异全部归因于主干大小。",
            "¹ Image scores are six-class mIoU after feedback on front and nadir views, excluding sky. BEV uses six classes over matched visible cells. Lower absolute relative depth error (AbsRel) is better. The four profiles share range heads and have different training histories. This compares usable configurations, so the differences cannot be attributed solely to backbone size.",
        ),
        "footnote",
    )
    a.p(
        t(
            "选型前规定两种图像条件都要达到图像 mIoU 50%、BEV mIoU 55%、AbsRel 不超过 0.05、顶高平均绝对误差不超过 0.22 m，观测上界不能低于参考表面。四版都过线。Large 在较差图像条件下的 BEV 分数最高，作为主评测版。Compact 保留为不下载外部编码器的便携版。",
            "The selection gate required at least 50% image mIoU and 55% BEV mIoU, at most 0.05 AbsRel and 0.22 m mean absolute top error, and no reference surface above its bound in either condition. All four passed. Large had the strongest worst-condition BEV score. Compact powers the portable profile without an external encoder.",
        )
    )
    a.table(
        t("Large · 选型后另测八个街区", "Large · eight more tiles after selection"),
        t(
            ["分区", "回投前", "回投后", "单帧 BEV", "五帧 BEV", "顶高 MAE", "AbsRel"],
            ["Split", "Raw image", "Feedback", "1 frame", "5 frames", "Top MAE", "AbsRel"],
        ),
        [
            (
                name,
                f"{d['before_feedback_miou_excl_sky']:.2%}",
                f"{d['image_miou_excl_sky']:.2%}",
                f"{d['one']['miou']:.2%}",
                f"{d['five']['miou']:.2%}",
                f"{d['five']['mae_m']:.3f} m",
                f"{d['image_absrel']:.4f}",
            )
            for name, d in [
                (t("开发", "Dev"), dev["clean"]),
                (t("开发扰动", "Dev noisy"), dev["perturbed"]),
                (t("留出", "Holdout"), reserve["clean"]),
                (t("留出扰动", "Holdout noisy"), reserve["perturbed"]),
            ]
        ],
    )
    r = reserve["clean"]
    z = r["five"]
    h1, h5 = r["one"]["mae_m"], z["mae_m"]
    by_tile = [v["clean"] for v in reserve["by_tile"].values()]
    local = mean(u["five"]["miou"] for u in by_tile)
    improved = sum(u["five"]["miou"] > u["one"]["miou"] for u in by_tile)
    old = prior["clean"]["five"]["miou"]
    a.p(
        t(
            f"最明显的变化在顶高。八个留出街区中，干净图像的单帧顶高 MAE 为 {h1:.3f} m，五帧降到 {h5:.3f} m，下降 {1 - h5 / h1:.1%}。BEV 语义只提高 {(z['miou'] - r['one']['miou']) * 100:.2f} 个百分点，{improved} 个街区改善。把所有格子合并后是 {z['miou']:.2%}，先算各街区再平均只有 {local:.2%}。水体 IoU 为 {z['iou']['WATER']:.1%}，运动场只有 {z['iou']['FIELD']:.1%}。红土球场搜索靠的是独立检测器。",
            f"The clearest gain is in height. On the eight clean holdout tiles, top MAE drops from {h1:.3f} m to {h5:.3f} m, a reduction of {1 - h5 / h1:.1%}. Semantic BEV gains only {(z['miou'] - r['one']['miou']) * 100:.2f} percentage points, with improvements on {improved} tiles. Pooling cells gives {z['miou']:.2%}. Averaging per-tile scores gives just {local:.2%}. Water IoU reaches {z['iou']['WATER']:.1%}, while sports areas reach only {z['iou']['FIELD']:.1%}. Clay-court search uses the separate detector.",
        )
    )
    a.p(
        t(
            f"更早的一轮在另外五块留出地图上只有 {old:.2%} 的五帧 BEV mIoU。那一轮使用较早的几何和模型，结果促成了后续扩充。两次留出互不合并。第二次每块 16 段、每段 5 帧。相邻帧和同城街区有相关性，这些分数不能外推到其他城市。",
            f"An earlier configuration on five different held-out tiles achieved {old:.2%} five-frame BEV mIoU. That evaluation motivated the expansion and used older geometry and models. I keep the two tests separate. The second uses 16 clips of five timestamps per tile. Correlation across frames and neighbourhoods limits inference about other cities.",
        ),
        "note",
    )
    a.links(
        (t("选型协议", "Selection protocol"), "reports/mesh-protocol.json"),
        (t("第一次留出", "First geographic check"), "reports/urban-blind-large.json"),
        (t("第二次逐区结果", "Second check by tile"), "reports/urban-reserve.json"),
        (t("训练记录", "Training log"), "examples/zurich/mesh/training.json"),
        (t("训练时的高度处理", "Training surfaces"), "examples/training-upper/README.md"),
    )


def comfort(a: Article, gallery):
    t = a.t
    if gallery:
        combined = []
        for name in ("comfort", "pace", "cruise"):
            data = gallery[name]["variants"]
            for title, tag in [(t("巡航", "Cruise"), "steady"), (t("快速", "Fast"), "fast")]:
                d = data[tag]["metrics"]
                combined.append(
                    (
                        name + " · " + title,
                        f"{d['time_s']:.1f}",
                        f"{d['cruise_std_mps']:.2f}",
                        str(d["speed_reversals"]),
                        f"{d['comfort_rms']:.3f}",
                    )
                )
        a.table(
            t("三组相同起点和任务的巡航对照", "Cruise comparisons on three matched routes"),
            t(
                ["航线与策略", "用时 s", "速度标准差 m/s", "加减速反转", "平顺性 RMS"],
                ["Route & policy", "Time (s)", "Speed SD (m/s)", "Reversals", "Comfort RMS"],
            ),
            combined,
        )
        a.p(
            t(
                "快速组同时关闭平顺性代价和匀速整形，保留动力学上限。标准差去掉两端各 4 秒，反转计数用 0.6 m/s 的变化门槛。平顺性 RMS 越低越好。任务耗时、停下复看和拐弯频率都会影响这些数值。",
                "Fast turns off both the comfort cost and steady speed shaping while retaining dynamic limits. Speed SD excludes the first and last four seconds. Reversals require a speed excursion of 0.6 m/s. Lower comfort RMS is better. Duration, stops and the number of turns all affect these figures.",
            ),
            "footnote",
        )
    a.links(
        (t("看换线瞬间", "Inspect a join"), "case/crossing"),
        (t("看巡航对照", "Compare cruise modes"), "case/comfort"),
        (t("查看三轴计算", "Motion score"), "src/bevflight/comfort.py"),
    )


def outcomes(a: Article):
    t = a.t
    study = load("urban-results")
    f = study["governed"]
    demos = load("demo-catalog")
    family = {
        "fixed": t("固定高度", "Fixed height"),
        "corridor": t("沿河走廊", "River"),
        "bend": t("弯曲支流", "Bends"),
        "roofs": t("楼顶禁飞", "Roof bans"),
        "closures": t("多重禁区", "Multiple fences"),
        "relief": t("大落差", "Climb or descend"),
        "patrol": t("多点巡检", "Patrol"),
        "search": t("视觉搜索", "Visual search"),
    }
    failed = f["failed"]
    n, m = f["successes"], f["missions"]
    free = len(f["contacts"])
    ng = f["controls"]
    labels = [
        (f"{n}/{m}", t("完成正向任务", "Missions completed")),
        (f"{ng['passed']}/{ng['total']}", t("负例符合预期", "Correct controls")),
        (str(free), t("碰撞", "Contacts")),
    ]
    a.html.append(
        '<div class="metrics">'
        + "".join(f"<div><b>{v}</b><span>{k}</span></div>" for v, k in labels)
        + "</div>"
    )
    band = f["soft_band"]
    entered, done = band["entries"], band["completed_inside"]
    a.p(
        t(
            f"巡航目标 8 m/s、任务限速 9 m/s 时，Large 版在苏黎世任务上完成 {n}/{m}，完成率 {n / m:.1%}。负例符合预期 {ng['passed']}/{ng['total']}。合计检出 {free} 次碰撞。正向任务中 {entered} 次进入 5 m 风险带，其中 {done} 次完成。带内里程占总里程 {band['fraction_of_distance']:.1%}。带内时间按 10 Hz 的参考表面采样计算，判碰另外逐段检查。",
            f"With an 8 m/s target and a 9 m/s mission cap, Large completed {n}/{m} Zürich missions ({n / m:.1%}). Negative controls matched expectation in {ng['passed']}/{ng['total']} runs. There were {free} contacts across both sets. Of {entered} missions that entered the 5 m band, {done} completed. The band accounted for {band['fraction_of_distance']:.1%} of all distance. Exposure uses 10 Hz samples of the reference surface. Collision tests cover each swept segment.",
        )
    )
    candidates = [r for r in rows("governor/large/urban-flights") if r["group"] in family]
    candidates += [
        dict(r, group="bend")
        for r in rows("governor/large/urban-curves")
        if r["variant"] == "rules"
    ]
    example = next(r for r in candidates if r["case"] == "fixed-1-level")
    distance = float(example["distance_m"])
    exposed = float(example["distance_in_band_m"])
    if example["collision_free"] == "1" and example["pass_mission"] == "1" and exposed:
        a.p(
            t(
                f"可以看第一条定高路线 fixed-1-level。飞机一直保持街区坐标系中的 25 m 高度，飞了 {distance:.1f} m。其中 {exposed:.1f} m 在风险带内，占 {exposed / distance:.1%}。只有平面绕行可选时，允许通过这部分空间很重要。这次仿真没有发生接触。",
                f"On fixed-1-level the aircraft held 25 m in the local height frame and flew {distance:.1f} m. It spent {exposed:.1f} m ({exposed / distance:.1%}) inside the band, without contact in the simulation. When altitude is fixed, access to this part of a passage matters.",
            )
        )
        a.links((t("打开这条定高路线", "Inspect this fixed-height route"), "case/grove"))
    numbers = []
    for group, label in family.items():
        tests = [r for r in candidates if r["group"] == group]

        def count(suffix, tests=tests):
            g = [r for r in tests if r["case"].endswith(suffix)]
            return f"{sum(r['case'] not in failed for r in g)}/{len(g)}"

        numbers.append(
            [
                label,
                count("level"),
                count("rest"),
                count("glare"),
                count(""),
                str(sum(float(r["time_in_band_s"]) > 0 for r in tests)),
            ]
        )
    a.table(
        t("正向任务 · 32 条路线，各重复三次", "Missions · 32 routes with three launches each"),
        t(
            ["类型", "平飞", "静止", "扰动", "合计", "进入风险带"],
            ["Family", "Level", "Rest", "Noisy", "Total", "Entered band"],
        ),
        numbers,
    )
    if failed:
        a.p(
            t("未完成的任务为 ", "Missed missions include ") + ", ".join(failed) + t("。", "."),
            "note",
        )
    a.p(
        t(
            "基本判据为距目标 1.75 m 以内、速度不超过 0.65 m/s 并保持 1 秒。一般限时 210 秒，事先列出的第 4 条搜索航线限时 260 秒。定高偏差不超过 0.1 m，大落差起终点至少相差 50 m。沿河任务至少 80% 的里程要在水体 20 m 范围内。搜索需要确认并停在离参考目标水平 10 m 内。显式禁区、越界、碰撞和动力学上限单列核验。",
            "The aircraft must stay within 1.75 m of its goal at no more than 0.65 m/s for one second. The limit is 210 s except for the fourth survey, declared at 260 s. Level flights allow 0.1 m variation. Relief routes change altitude by at least 50 m. River tasks require 80% of distance within 20 m of water. Searches require a lock and a stop within 10 horizontal metres of the reference target. Exclusions, bounds, contacts and dynamics are checked separately.",
        ),
        "footnote",
    )
    b = f["paired_corridor"]
    on, off = b["rules"], b["plain"]
    a.p(
        t(
            f"弯河是特意挑的难题。四条直线平均只有 {on['mean_chord']:.1%} 的长度靠近水体。关闭沿河项后仿真飞行平均为 {off['mean_share']:.1%}，通过 {off['passed']}/12。打开后为 {on['mean_share']:.1%}，通过 {on['passed']}/12。这 12 次关闭偏好的对照没有加入总成绩。",
            f"The four straight chords across the bends average only {on['mean_chord']:.1%} near water. Flown routes without the river term average {off['mean_share']:.1%} with {off['passed']}/12 passes. Enabling it gives {on['mean_share']:.1%} and {on['passed']}/12. The twelve additional runs with the preference disabled are excluded from the mission total.",
        )
    )
    comparison = {
        r["variant"]: r for r in rows("governor/large/urban-curves") if r["case"] == "bend-2-level"
    }
    fav, direct = comparison["rules"], comparison["plain"]
    a.p(
        t(
            f"以弯河第二条平飞起步为例。关掉沿河偏好，{float(direct['time_s']):.1f} 秒就到，但只有 {float(direct['within_20m_water']):.1%} 的里程靠近河。开启后用了 {float(fav['time_s']):.1f} 秒，近水比例为 {float(fav['within_20m_water']):.1%}。其余路线即便去掉这一项也大多靠水，河面本身开阔，建筑避让代价依然存在。这组实验支持路径偏好可以调节，不能把全部近水里程都归因于这一项。",
            f"Take bend-2-level. Without the term the aircraft arrived after {float(direct['time_s']):.1f} s but covered only {float(direct['within_20m_water']):.1%} near water. With it, the flight took {float(fav['time_s']):.1f} s and covered {float(fav['within_20m_water']):.1%} near water. Many other paths stayed near the river either way. Open water already offers space and building costs still apply. This comparison shows that the preference can change a path. It cannot explain all travel near water.",
        )
    )
    old = f["original_including_disconnected"]
    a.p(
        t(
            f"最初七类任务中有一条楼顶禁飞路线被完全封闭。三次起飞全部保留作无路可达测试，正向组另补一条。沿用原始七类名单、把封闭情形仍按未到达计，是 {old['arrivals']}/{old['total']}。此外还有 12 次目标缺席测试。",
            f"One roof-ban route in the original seven families was fully disconnected. All three launches remain as no-path controls. A replacement route fills the positive group. Keeping the original seven-family list and counting disconnection as a miss gives {old['arrivals']}/{old['total']}. The other 12 controls have no target.",
        ),
        "note",
    )
    measured = f["measured"]
    sd = measured["cruise_std_mps"]["median"]
    rev = measured["speed_reversals"]["median"]
    rms = measured["comfort_rms"]["median"]
    a.p(
        t(
            f"96 次任务的巡航速度标准差中位数为 {sd:.2f} m/s，速度反转次数中位数为 {rev:g}，平顺性 RMS 中位数为 {rms:.3f}。遮挡密集时，规划器仍会在视野边界反复制动。统一巡航目标能削掉一部分速度尖峰，尚未消除走走停停。",
            f"Across the 96 missions, median cruise speed SD was {sd:.2f} m/s, the median number of speed reversals was {rev:g} and median comfort RMS was {rms:.3f}. Occlusion can still cause repeated braking near the visibility frontier. The cruise target removes some peaks but stop-and-go motion remains.",
        )
    )
    positive, ctrl = demos["completed"], demos["controls"]
    a.p(
        t(
            f"另有 {demos['routes']} 条交互回放，按 {len(demos['families'])} 类展示。起点和请求终点合计 {demos['unique_requested_xy']} 个不同平面坐标，搜索任务记录最后一个搜索点。所有到达回放的起点和实际停止点，两两相隔至少 {demos['closest_flown']['distance_m']:g} m。演示统一留 300 秒展示长绕行，{positive['passed']}/{positive['total']} 完成，其中 {positive['by_210_s']} 次在 210 秒内完成。负例通过 {ctrl['passed']}/{ctrl['total']}。回放与对照均不重复加入正式任务成绩。",
            f"The separate gallery shows {demos['routes']} routes across {len(demos['families'])} families with {demos['unique_requested_xy']} distinct horizontal start and requested end positions. For search this means the last survey fix. Starts and actual stops across all arrivals are at least {demos['closest_flown']['distance_m']:g} m apart. Gallery flights have 300 s to show long detours. {positive['passed']}/{positive['total']} completed, including {positive['by_210_s']} within 210 s. Controls passed in {ctrl['passed']}/{ctrl['total']} cases. The gallery and its comparisons add no trials to the challenge score.",
        )
    )
    if demos["failed"]:
        a.p(
            t("演示中未达到任务标准的有 ", "Gallery misses include ")
            + ", ".join(demos["failed"])
            + t("。", ".")
        )
    a.links(
        (
            t("下载 1080p 闭环飞行短片", "Download flights · 1080p"),
            f"{ASSETS}/Zurich-3D-1080p.mp4",
        ),
        (t("逐次记录", "Flight records"), "reports/governor/large/urban-flights.csv"),
        (t("弯河对照", "River pairs"), "reports/governor/large/urban-curves.csv"),
        (t("复核汇总", "Audit"), "reports/urban-results.json"),
        (t("回放坐标核对", "Gallery audit"), "reports/demo-catalog.json"),
    )
    a.movie(
        "flight",
        "poster.jpg",
        t(
            "苏黎世闭环飞行短片。沿时间轴截取实际仿真记录，镜头之间有剪辑和加速。",
            "Recorded Zürich simulations, edited with cuts and time compression.",
        ),
    )


def stress(a: Article):
    t = a.t
    data = load("map-stress")["conditions"]
    labels = {
        "intact": t("原始观测", "Intact"),
        "ambiguous_obstacles": t("楼与树等概率", "Equal roof/tree mass"),
        "no_classes": t("全部标成其他", "All other"),
        "low_mean": t("仅均值 −2 m", "Mean −2 m"),
        "low_envelope": t("整体 −2 m", "All heights −2 m"),
        "high_envelope": t("整体 +2 m", "All heights +2 m"),
        "no_proximity": t("移除距离项", "No distance term"),
        "low_without_proximity": t("整体 −2 m 且移除距离项", "−2 m, no distance term"),
    }
    a.p(
        t(
            "我固定八条路线的起点、初始状态、模型与随机种子，每次只在五帧融合后改动返回的观测或代价项，然后重新闭环飞行。仿真器的判碰地图、显式禁区和传感器可见性规则保持不变。轨迹改变后，后续看到的画面也会跟着变化。",
            "I fixed the eight routes, launch states, model and random seeds. I intervened on the returned five-frame map or a cost term and reran the closed loop. Reference solids, explicit exclusions and visibility rules stayed fixed. The images naturally diverge after the paths diverge.",
        )
    )
    a.table(
        t("64 次专门的干扰试验，单列统计", "64 separate intervention runs"),
        t(
            ["处理", "完成", "碰撞", "近水里程¹", "带内里程"],
            ["Intervention", "Passed", "Contacts", "Near water¹", "In band"],
        ),
        [
            (
                name,
                f"{r['passed']}/{r['missions']}",
                len(r["contacts"]),
                f"{r['mean_water_share']:.1%}",
                f"{r['fraction_in_band']:.1%}",
            )
            for key, name in labels.items()
            for r in [data[key]]
        ],
    )
    a.p(
        t(
            "¹ 近水里程取两条沿河任务的平均占比。楼与树等概率只重新分配这两类的总概率。均值偏低时仍有独立测高区间。整体偏移会一起改变地面、均值和测高边界，故意破坏测高假设。移除距离项只把 0.85 设为零，仍保留不确定性项。",
            "¹ Near-water share averages the two river tasks. The ambiguous case splits the combined mass equally between trees and buildings. Mean-only bias leaves the range interval intact. A common bias shifts the ground, mean and bounds together, deliberately breaking the sensor assumption. Removing the distance term sets 0.85 to zero and retains the uncertainty term.",
        ),
        "footnote",
    )
    plain = data["intact"]
    hazy = data["ambiguous_obstacles"]
    low = data["low_envelope"]
    raw = data["low_without_proximity"]
    a.p(
        t(
            f"原始观测完成 {plain['passed']}/8，楼与树混淆后完成 {hazy['passed']}/8。整套高度低估 2 m 时，保留距离项的碰撞次数为 {len(low['contacts'])}，移除后为 {len(raw['contacts'])}。八条路线只能演示机制。更大的误差、完全漏掉的障碍、错误定位和失效的传感器都可能绕过这层保护。",
            f"The intact condition completed {plain['passed']}/8 and equalising tree and building evidence gave {hazy['passed']}/8. A shared 2 m underestimate led to {len(low['contacts'])} contacts with the distance term and {len(raw['contacts'])} without it. These eight routes illustrate a mechanism. Larger errors, missing obstacles, poor localisation and failed sensors can defeat it.",
        )
    )
    a.links(
        (t("逐条干扰记录", "Intervention records"), "reports/map-stress.csv"),
        (t("修改观测的代码", "Intervention code"), "tools/stress_map.py"),
    )


def recovery(a: Article):
    t = a.t
    old = load("ablations/risk-band/large-loop")
    new = load("ablations/risk-band/large-recovery")
    changes = [
        float(r["t"])
        for r in rows("ablations/risk-band/large-recovery")
        if int(float(r["recovery"]))
    ]
    if not changes or new["status"] != "arrived" or old["status"] != "timeout":
        raise ValueError("review the recovery analysis before publishing")
    a.h3(t("一次沿河飞行，为什么越飞越远？", "How did a river flight get stuck?"))
    a.p(
        t(
            f"有一次从静止起步，明明有 {old['within_20m_water']:.1%} 的里程沿着水走，飞了 {old['distance_m']:.0f} m 却仍距终点 {old['goal_error_m']:.0f} m。河道分叉了。每次重规划看起来都选到一条便宜的临水路径，连起来却在错误的支流上来回走。仅仅奖励走得远，会把沿河折返也当成值得选的路线。",
            f"On one launch from rest, {old['within_20m_water']:.1%} of the distance was near water. After {old['distance_m']:.0f} m the aircraft was still {old['goal_error_m']:.0f} m from its goal. The river had forked. A succession of inexpensive waterfront plans kept sending the aircraft back along the wrong branch. Rewarding a long visible prefix could even favour a retreat.",
        )
    )
    a.p(
        t(
            f"我给走廊任务加了一段位置记忆。如果最近约 80 m 的实际水平航程里，到终点的水平距离缩短不到航程的 20%，就临时提高没有足够进展的边界点代价。比例回到 45% 才退出，减少反复切换。仍允许暂时远离终点绕障。下图中第一次启用这项修正是在第 {changes[0]:g} 秒。",
            f"I added a position history for corridor tasks. If the last roughly 80 m of horizontal travel reduce the remaining distance by less than 20% of the distance flown, I temporarily raise the price of frontiers that make too little progress. Recovery ends at 45% to avoid rapid toggling. A retreat around an obstacle remains possible. The first affected plan below occurs at {changes[0]:g} s.",
        )
    )
    moment = min(208, round(changes[0] + 40))
    a.html.append(f"""
<div class="lab" id="bendPair" role="group" aria-label="{t("重规划前后对照", "Two planning policies")}">
<div class="pairStats"><span>{t("原策略 · 余距", "Original · left")} <b id="beforeLeft"></b></span><span>{t("修正后 · 余距", "Revised · left")} <b id="afterLeft"></b></span></div>
<canvas id="bendTrack" role="img" aria-label="{t("同一苏黎世河道上，两次飞行的水平航迹", "Two horizontal tracks on the same Zürich river")}"></canvas>
<label for="bendTime">{t("仿真时刻", "Clock")}<input type="range" id="bendTime" min="0" step="0.1" max="210" value="{moment}"><output id="bendSeconds" for="bendTime"></output></label>
<div class="preset"><button id="bendPlay">{t("播放", "Play")}</button><button data-jump="first">{t("第一次修正", "First change")}</button><button data-jump="end">{t("看结尾", "Finish")}</button></div>
<small>{t("虚线与实线来自相同起点、传感器、随机种子和 210 秒时限，每秒记录一个实际位置。", "Dashed and solid traces share the same launch, sensors, seed and 210 s budget. Positions sampled once per second.")}</small></div>""")
    a.table(
        t("同一任务 · bend-2-rest", "Same mission · bend-2-rest"),
        t(
            ["配置", "结果", "时刻", "里程", "近水里程", "碰撞"],
            ["Policy", "Outcome", "Time", "Distance", "Near water", "Contacts"],
        ),
        [
            (
                label,
                status,
                f"{row['time_s']:.1f} s",
                f"{row['distance_m']:.0f} m",
                f"{row['within_20m_water']:.1%}",
                int(not row["collision_free"]),
            )
            for label, status, row in (
                (t("原策略", "Original"), t("超时", "Timeout"), old),
                (t("修正后", "Revised"), t("到达", "Arrived"), new),
            )
        ],
    )
    a.links(
        (t("超时轨迹", "Timeout trace"), "reports/ablations/risk-band/large-loop.csv"),
        (t("恢复轨迹", "Recovery trace"), "reports/ablations/risk-band/large-recovery.csv"),
        (t("单独复跑", "Trace one flight"), "tools/trace_route.py"),
    )


def collection(a: Article):
    t = a.t
    r = load("collection")
    n = r["saved_frames"]
    if (
        r["profile"] != "portable"
        or r["fingerprint_matches"] != n
        or r["windows"] != [3, 5, 7]
        or n != 15 * len(r["tiles"])
        or r["camera_images"] != 5 * n
    ):
        raise ValueError("wrong collection run")
    a.p(
        t(
            f"为了让读者自己验证这件事，我选定模型后，让便携版在 {len(r['tiles'])} 块训练地图上各自飞了一趟。每次从起步、中段转向和末段截取 3、5、7 帧，合计 {n} 个时刻、{5 * n:,} 张相机图。导出时逐帧核对前视、下视和模拟测高。{r['outcomes'].get('arrived', 0)} 趟到达，{r['outcomes'].get('timeout', 0)} 趟超时。没有到达也有可用的深度和语义标签。这批数据单独提供下载，没用来训练下文的模型，也不计入任务成绩。",
            f"After selecting the model, I let Portable fly once on each of {len(r['tiles'])} training tiles. Saving 3 frames at launch, 5 around a turn and 7 near the end produced {n} timestamps and {5 * n:,} images. I checked both the forward and downward images and the simulated ranges against the live inputs. There were {r['outcomes'].get('arrived', 0)} arrivals and {r['outcomes'].get('timeout', 0)} timeouts. A timeout can still yield useful labels. This separate download was excluded from model fitting and mission scores.",
        )
    )
    a.links(
        (
            t("点一个像素，看它落在哪一格", "Project a pixel onto the map"),
            "web/collect.html?lang=" + a.lang,
        ),
        (t("19 趟采集记录", "19 collection flights"), "reports/collection.json"),
        (t("自动采集代码", "Collection code"), "tools/collect_zurich.py"),
    )


def grounding(a: Article):
    t = a.t
    probe = load("probe-summary")
    flights = load("grounding-check")
    matched = [r for r in flights["checks"] if r["present"]]
    absent = [r for r in flights["checks"] if not r["present"]]
    count = sum(r["frames"] for r in probe.values())
    boxes = sum(r["court_track_boxes"] for r in probe.values())
    a.p(
        t(
            f"我先在五段航线上各取 20 个等距机位。给 YOLO-World M v2 输入 12 个提示词，把框阈值降到 0.02，在 {count} 张图里一共得到 {boxes} 个球场或跑道框。换成 CLIP ViT-B/32，把同一张图的中心裁剪和 11 个描述比较。网球场航段有 {probe['zurich']['clay_top']}/20 张把红土网球场排在第一，体育场航段有 {probe['stadium']['stadium_top']}/20 张把跑道体育场排在第一。这些是模型输出计数。很多机位看不到完整目标，也没有逐帧框标注，无法据此算检测准确率。",
            f"I sampled 20 equally spaced poses on each of five survey legs. With 12 prompts and a box score threshold of 0.02, YOLO-World M v2 returned {boxes} court or track boxes in {count} views. CLIP ViT-B/32 compared a centre crop of each image with 11 descriptions. Clay courts ranked first in {probe['zurich']['clay_top']}/20 views on the tennis survey, and a running-track stadium in {probe['stadium']['stadium_top']}/20 on the other positive leg. These are counts of outputs. Many poses miss part of a venue, and the views have no hand-labelled boxes to measure detection accuracy.",
        )
    )
    a.links(
        (t("逐帧查看 100 张下视图", "Inspect the 100 views"), "web/targets.html?lang=" + a.lang),
        ("YOLO-World", "reports/probe-world.json"),
        ("CLIP", "reports/probe-clip.json"),
    )
    a.p(
        t(
            f"给便携版接上可选的文本筛选器，只接受两类目标的中英文短语。目标词排第一且相对分数至少为 {flights['threshold']:.2f}，才去找几何轮廓。这个分数受备选词影响，不能当成目标存在的概率。定位要靠相机几何、稀疏深度和来自不同位置的三次确认。下表只列带目标的两趟。",
            f"An optional text filter for Portable accepts short Chinese or English requests for these two target types. It invokes the shape detector only if the requested description ranks first with a relative score of at least {flights['threshold']:.2f}. The score depends on competing prompts and is uncalibrated. Camera geometry, sparse depth and three sightings from distinct poses supply the location. The table shows the two flights where the requested target was present.",
        )
    )
    a.table(
        t(
            "附加试验 · 文本筛选和几何定位",
            "Additional trials · text filtering and shape localisation",
        ),
        t(
            ["搜索对象", "通过筛选的帧", "确认时刻", "结束时水平误差"],
            ["Requested place", "Frames accepted", "Lock time", "Final horizontal error"],
        ),
        [
            (
                t(row["request"], ["Clay courts", "Track stadium"][row["requested_key"]]),
                f"{row['accepted']}/{row['frames']}",
                f"{row['lock_s']:.0f} s",
                f"{row['target_error_m']:.2f} m",
            )
            for row in matched
        ],
    )
    misses = sum(r["status"] == "search_exhausted" and not r["locked"] for r in absent)
    a.p(
        t(
            f"另有 {len(absent)} 次目标缺席测试，其中两次只换了目标词。{misses} 次搜完整段后结束，没有误锁。这里反复使用开发航段选提示词、试阈值。样本很少，不能推断开放词汇搜索的成功率。这七次均不计入正式任务。",
            f"Of {len(absent)} absent-target checks, two swapped only the requested place. In {misses} runs the survey finished without a false lock. I reused development surveys to try prompts and thresholds. This small check cannot establish an open-vocabulary success rate. All seven runs are separate from the primary missions.",
        ),
        "footnote",
    )
    a.links(
        (t("七次搜索记录", "Seven search logs"), "reports/grounding-check.json"),
        (t("文本搜索入口", "Text-search script"), "tools/ground_search.py"),
    )


def deployment(a: Article):
    t = a.t
    data = load("profile-comparison")
    versions = {k: load(f"governor/{k}/summary")["report"]["governed"] for k in data["flights"]}
    timing = data["timing"]
    a.h3(t("换成小模型，飞机还能飞到吗", "How far can the small models go?"))
    a.p(
        t(
            "如果只看画得准不准，很难知道要不要在设备上放一个大编码器。我让 Lite、Portable 和 Large 分别飞同一批任务。Lite 只看前视和下视，使用小型图像头和柱预测头。Portable 复用 Lite 的图像头，增加三路相机、测距融合头和四个方向的旋转平均。Large 再换成接有预训练编码器的图像头。它们各自独立更新地图，第一步之后看见的画面就可能不同。",
            "To decide whether to carry a large encoder I flew the same routes with three configurations. Lite uses two views with a compact image head and a column head. Portable shares the image head, adds three cameras, applies range fusion and averages four grid rotations. Large replaces the image stack with an adapted pretrained encoder. Each aircraft updates its own map, so their observations may diverge after the first decision.",
        )
    )
    flight_rows = []
    for k in ("lite", "portable", "large"):
        d = versions[k]
        group = d["controls"]
        least = min(x["passed"] for x in d["groups"].values())
        flight_rows.append(
            (
                k.title(),
                f"{d['successes']}/{d['missions']}",
                f"{least}/12",
                f"{group['passed']}/{group['total']}",
                str(len(d["contacts"])),
                f"{d['measured']['cruise_std_mps']['median']:.2f}",
                f"{d['measured']['replans']['median']:g}",
            )
        )
    a.table(
        t(
            "相同任务、9 m/s 限速 · 巡航速度标准差和重规划次数取中位数",
            "Same tasks at a 9 m/s cap · median speed SD and replans",
        ),
        t(
            ["配置", "完成", "最弱一类", "负例", "碰撞", "速度 σ (m/s)", "重规划"],
            [
                "Profile",
                "Missions",
                "Weakest family",
                "Controls",
                "Contacts",
                "Speed SD (m/s)",
                "Replans",
            ],
        ),
        flight_rows,
    )
    for k in ("lite", "portable"):
        d = versions[k]
        if d["failed"] or d["unsafe"] or d["controls"]["passed"] < 15:
            a.p(
                k.title()
                + t(" 未通过的任务或约束检查包括 ", " missed missions or checks include ")
                + ", ".join(sorted(set(d["failed"] + d["unsafe"])))
                + t("。", "."),
                "note",
            )
    timing_rows = []
    for tag, row in timing.items():
        key, runtime = tag.split("-")
        timing_rows.append(
            (
                key.title() + " · " + runtime.upper(),
                f"{row['model_files_bytes'] / 2**20:,.2f}",
                f"{row['median_inference_ms']:.1f}",
                f"{row['median_ms']:.1f}",
                f"{row['p95_ms']:.1f}",
                f"{row['process_peak_rss_kib'] / 1024:,.0f}"
                if row["process_peak_rss_kib"]
                else "—",
            )
        )
    a.table(
        t(
            "Apple M4 · 模型文件和进程驻留峰值用 MiB，时间用 ms",
            "Apple M4 · files and process peak RSS in MiB, times in ms",
        ),
        t(
            ["配置", "文件", "推理中位", "整次中位", "整次 P95", "峰值 RSS"],
            ["Profile", "Files", "Infer p50", "Update p50", "Update p95", "Peak RSS"],
        ),
        timing_rows,
    )
    p, g = timing["portable-onnx"], timing["large-mps"]
    a.p(
        t(
            f"把相机固定到相同的 75 个姿态后再计时。整次更新从渲染到五帧融合，推理一列只计模型调用和投影。两者都不含 A*、控制、首次加载和每块地图的预热。Portable 在 ONNX 运行时用到 {p['trainable']:,} 个可训练参数。Large 需要额外的冻结编码器，MPS 驱动分配量采样最高为 {g['sampled_driver_mib']:,} MiB。这个值与进程常驻内存有重叠，不能直接相加。",
            f"Each timing run uses the same 75 camera poses. A complete update spans rendering through five-frame fusion. Inference covers the model call and projection. Both exclude A*, control, model loading and per-tile warm-up. Portable on ONNX uses {p['trainable']:,} active trainable parameters. Large also loads a frozen encoder. Its highest sampled MPS driver allocation was {g['sampled_driver_mib']:,} MiB. This overlaps resident memory and the two figures should not be added.",
        ),
        "footnote",
    )
    a.p(
        t(
            "便携版在推理时不需要大模型。共享的测距融合头在训练时用过 Large 特征，所以从头训练与部署的成本不同。任务在开发地图上反复调过，类别也有限。根据这张表选择跑演示的配置比较合适，不能据此断言在新城市可以省掉哪些传感器。",
            "Portable runs without a large encoder. Its shared range heads were trained with Large features, so rebuilding them costs more than deploying them. Repeated trials use development maps and a limited vocabulary. The table helps select a demo configuration. It cannot establish which sensors can be removed in a new city.",
        )
    )
    a.links(
        (t("逐对比较与测时", "Paired results and timing"), "reports/profile-comparison.json"),
        (t("便携版飞行记录", "Portable flights"), "reports/portable/urban-flights.csv"),
        (t("双视角记录", "Lite flights"), "reports/lite/urban-flights.csv"),
        (t("测时脚本", "Measurement script"), "tools/profile_sensor.py"),
    )


def transfer(a: Article):
    t = a.t
    a.h3(t("换一块没调过路线的街区", "Flying in eight more neighbourhoods"))
    doc = load("transfer-tasks")
    d = load("transfer-flights")
    records = rows("transfer-flights")
    if (
        len(records) != d["total"]
        or d["total"] != 24
        or doc["tiles"] != load("mesh-protocol")["second_holdout"]
    ):
        raise ValueError("wrong geographic check")
    n = d["total"]
    a.p(
        t(
            "开发地图飞得很熟，移到别的街区还行吗？第二次感知检查后，我固定 Large 和规划参数，在那八块留出地图上增加了一组闭环检查。每块各飞三次，定高、升降 55 m 和双禁区各一次。航线及种子在开飞前固定。生成器用地图检查端点和连通性，飞机没有拿到参考路线。",
            "Could a planner tuned on familiar routes cope elsewhere? After the second perception check I froze Large and the planning settings for a new test on the same eight held-out tiles. Each got a fixed altitude, a 55 m climb or descent and a double exclusion. The task and seed list preceded these flights. Reference geometry checked endpoint feasibility and connectivity. The aircraft received no reference path.",
        )
    )
    labels = {
        "fixed": t("定高", "Fixed"),
        "relief": t("落差", "Height change"),
        "closures": t("双禁区", "Two fences"),
    }
    results = []
    for tile in doc["tiles"]:
        group = {r["group"]: r for r in records if r["tile"] == tile}
        results.append(
            [
                tile,
                *[
                    t("完成", "Pass")
                    if group[k]["case"] not in d["failed"]
                    else group[k]["status"]
                    for k in labels
                ],
                str(sum(float(u["time_in_band_s"]) > 0 for u in group.values())),
            ]
        )
    a.table(
        t(
            "补充检查 · 每格只跑一次，限时 210 秒",
            "Supplement · one flight per entry, 210 seconds each",
        ),
        [t("街区", "Tile"), *labels.values(), t("进入风险带", "Entered band")],
        results,
    )
    a.p(
        t(
            f"首次运行完成 {d['passed']}/{n}，检出碰撞 {len(d['contacts'])} 次。{d['entered_band']} 次进入 5 m 风险带。七条定高直线原本会撞上障碍，第八条位于开阔湖面。这里没有沿河或目标搜索，三类任务不能和前面八类合算一次成功率。测试仍在苏黎世，不能说明异地迁移效果。",
            f"First attempts completed {d['passed']}/{n}, with {len(d['contacts'])} contacts. {d['entered_band']} flights entered the 5 m band. Seven straight chords at fixed altitude cross occupied cells. The eighth lies over open water. These three families exclude river and search tasks. They stay outside the primary score and still only test one city.",
        )
    )
    if d["failed"]:
        a.p(
            t("保留的未完成记录为 ", "Misses retained in the log include ")
            + ", ".join(d["failed"])
            + t("。", "."),
            "note",
        )
    audit = load("surface-audit")
    if (
        len(audit["flagged"]) != 2
        or sum(r["measurement_hits"] for r in audit["flagged"])
        or any(r["tile"] != "2683-1244" for r in audit["flagged"])
    ):
        raise ValueError("check extreme cell evidence")
    a.p(
        t(
            f"核查 42 块地图的 168 万个格子，我在湖区 2683-1244 的西侧边缘发现两个异常高的格子。尖峰已存在于原始表面栅格，处理包原样保留。该街区的 80 个感知机位都未直接测到它们。三次补充飞行对两格合计观测了 {d['spike_observations']} 格次。",
            f"An audit of 1.68 million cells across 42 tiles found two unusually tall columns on the west edge of lake tile 2683-1244. The source surface raster contains those peaks. I preserved them. Neither column appeared in the range samples from the 80 perception poses on this tile. The three extra flights recorded {d['spike_observations']} direct range samples of the two columns.",
        ),
        "footnote",
    )
    a.links(
        (t("固定任务清单", "Frozen tasks"), "reports/transfer-tasks.json"),
        (t("补充飞行记录", "Additional flights"), "reports/transfer-flights.csv"),
        (t("异常高程核对", "Surface audit"), "reports/surface-audit.json"),
    )


def pace(a: Article):
    t = a.t
    study = load("speed-study")
    pair = load("ablations/event-policy/updates")
    a.h3(
        t(
            "地图每秒都更新，航线需要每秒都换吗？",
            "A new map every second. How often should the route change?",
        )
    )
    a.p(
        t(
            "我用 Lite 飞了 32 对任务。两组都检查障碍、偏航、制动距离和目标变化。对照组在局部路径尚未接到终点时，允许每隔至少 4 秒因看到新格子或变化的格子而重新搜索。实验组去掉这一项。下表把发起一次搜索和最终采纳新路线分开统计。",
            "I flew 32 matched pairs with Lite. Both policies check for obstacles, tracking errors, stopping distance and changing goals. While following a partial plan, the control can also refresh after at least four seconds if cells appear or change. I removed this extra trigger in the second run. A proposal and an adopted route are separate events.",
        )
    )
    a.table(
        t("同一传感器、同一起点，逐趟取平均", "Same sensors and starts, means per flight"),
        t(
            ["触发规则", "任务", "观测", "提案", "换线", "速度反复", "累计转向", "用时"],
            [
                "Trigger",
                "Passed",
                "Maps",
                "Proposals",
                "Replans",
                "Speed reversals",
                "Yaw",
                "Time",
            ],
        ),
        [
            [
                label,
                f"{q['passed']}/{q['total']}",
                f"{v['observations']:.2f}",
                f"{v['proposals']:.2f}",
                f"{v['replans']:.2f}",
                f"{v['speed_reversals']:.2f}",
                f"{v['yaw_travel_deg']:.1f}°",
                f"{v['time_s']:.2f} s",
            ]
            for key, label in (
                ("extra", t("额外按新格更新", "Also refresh on new cells")),
                ("events", t("事件触发", "Events only")),
            )
            for q in [pair[key]]
            for v in [q["mean"]]
        ],
    )
    before = pair["extra"]["mean"]
    now = pair["events"]["mean"]
    decrease = 1.0 - now["replans"] / before["replans"]
    a.p(
        t(
            f"少换了 {decrease:.1%} 的路线。两个平均用时只差 {abs(now['time_s'] - before['time_s']):.2f} 秒。代价在于，前方偶尔会有一条新出现的更短路线，旧路线只要仍安全，就可能继续沿用。",
            f"The aircraft adopted {decrease:.1%} fewer revisions. Mean times differed by {abs(now['time_s'] - before['time_s']):.2f} seconds. Occasionally a shorter route appears while a still-valid reference stays in force.",
        )
    )
    a.h3(t("为什么 20 m/s 进不了每一个弯", "Why some turns rule out 20 m/s"))
    a.p(
        t(
            "我把 DJI Air 3 公开规格作为参考，选了 8 m/s（28.8 km/h）、12 m/s、20 m/s 三档目标。仿真里把合加速度限制在 2.5 m/s²，加加速度限制在 3.5 m/s³，机头偏航速率限制在 18°/s，偏航角加速度限制在 24°/s²。这四个数是我的设计选择。等速平飞时，转弯半径至少为速度平方除以横向加速度上限。20 m/s 需要 160 m，而 8 m/s 只需 25.6 m。",
            "I used the published DJI Air 3 specifications as a reference and chose targets of 8 m/s (28.8 km/h), 12 m/s and 20 m/s. My simulator limits total acceleration to 2.5 m/s², jerk to 3.5 m/s³, yaw rate to 18°/s and yaw acceleration to 24°/s². I chose those four limits. In a constant-speed level turn, radius must be at least speed squared divided by the lateral acceleration limit. At 20 m/s the lower bound is 160 m. At 8 m/s it is 25.6 m.",
        )
    )
    a.p(
        t(
            "官方的 200 m 前视探测范围不能保证这个距离上的精确测距。Air 3 运动挡会关闭视觉避障。这里的高速档使用独立的仿真感知系统，结果仅适用于这套模拟条件。",
            "The published 200 m forward detection range does not imply precise ranging that far away. The Air 3 disables visual avoidance in Sport mode. These high-speed tests assume a separate simulated sensor.",
        ),
        "note",
    )
    a.links(
        (t("官方规格", "DJI specifications"), "https://www.dji.com/air-3/specs"),
        (
            t("中文手册第 44 页", "Flight modes, Chinese manual p. 44"),
            "https://dl.djicdn.com/downloads/DJI_Air_3/UM/20240627/DJI_Air_3_User_Manual_v1.6_zh-cn.pdf#page=44",
        ),
        (t("仿真约束与公式", "Simulator limits"), "AIRFRAME.md"),
    )
    a.table(
        t(
            "12 条航线各飞三档，沿河、沿路与定高绕障各四条",
            "Four river, four road and four altitude-locked routes at each target",
        ),
        t(
            ["目标", "达标", "水平均速", "用时", "巡航占比", "换线", "舒适度代价"],
            ["Target", "Passed", "Mean speed", "Time", "Near target", "Replans", "Comfort cost"],
        ),
        [
            [
                speed + " m/s",
                f"{trial['passed']}/{trial['total']}",
                f"{v['avg_horizontal_mps']:.2f} m/s",
                f"{v['time_s']:.1f} s",
                f"{v['cruise_share']:.1%}",
                f"{v['replans']:.2f}",
                f"{v['comfort_rms']:.3f}",
            ]
            for speed, trial in study["by_speed"].items()
            for v in [trial["means"]]
        ],
    )
    a.p(
        t(
            "巡航占比按每趟飞行去掉首尾各 4 秒，计算水平速度在目标上下 0.75 m/s 范围内的时间比例。这里的用时包含加减速和终点稳定。高目标并不保证早到。带着几乎相同的速度换线，比在窄巷里冲到峰值更重要。",
            "Time near target counts horizontal speed within ±0.75 m/s after trimming four seconds from each end. Total time includes acceleration, braking and settling at the goal. A higher target may even delay arrival on a tight route.",
        )
    )
    a.links(
        (
            t("三档速度同步回放", "Play all three speeds"),
            "web/speeds.html?case=bend&lang=" + a.lang,
        ),
        (t("逐趟遥测摘要", "Speed trials"), "reports/speed-study.csv"),
        (
            t("32 对重规划对照", "32 update-policy pairs"),
            "reports/ablations/event-policy/updates.csv",
        ),
    )
