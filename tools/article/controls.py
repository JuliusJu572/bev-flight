"""Paired motion-budget and data-acquisition studies shared by web and print."""

from __future__ import annotations

import json

from .evidence import load
from .layout import ASSETS, ROOT

PROFILES = ("lite", "portable", "large")
SAMPLES = ("lite", "original", "augmented", "random", "targeted")


def speed_scores():
    out = {}
    signature = set()
    for key in PROFILES:
        row = load(f"governor/{key}/summary")
        signature.add(row["design"]["task_sha256"])
        logs = row["report"]
        release = logs["governed"]
        if (
            row["design"]["profile"] != key
            or logs["paired"] != 96
            or logs["cap_mps"] != 9.0
            or logs["exceeded_airframe"]
            or len(row["probes"]) != 4
            or len(logs["delta_cases"]) != 96
            or not release["accepted"]
            or release["unsafe"]
            or release["contacts"]
        ):
            raise ValueError("review speed-cap results " + key)
        out[key] = logs
    data = load("urban-results")
    if (
        len(signature) != 1
        or data["governed"] != out["large"]["governed"]
        or data["flights"]["accepted"]
        or sorted(out["large"]["standard_flagged"]) != data["flights"]["unsafe"]
    ):
        raise ValueError("review original launch list and extra speed budget")
    return out


def speed_table(rows):
    body = []
    for key, item in rows.items():
        log = item["stats"]
        peak = log["horizontal_peak_mps"]
        d = item["governed"]
        body.append(
            [
                key.title(),
                f"{peak['before_max']:.2f} → {peak['after_max']:.2f}",
                str(len(item["standard_flagged"])) + " → " + str(len(item["governed_flagged"])),
                f"{d['successes']}/{d['missions']}",
                f"{d['controls']['passed']}/{d['controls']['total']}",
                f"{log['time_s']['after_mean'] - log['time_s']['before_mean']:+.2f}",
            ]
        )
    return body


def governor(a):
    t = a.t
    results = speed_scores()
    raw = load("urban-results")["flights"]
    d = results["large"]
    count = len(d["standard_flagged"])
    a.h3(t("8 m/s 的巡航指令，为何还能超过 9 m/s？", "How can an 8 m/s target exceed 9 m/s?"))
    a.p(
        t(
            f"标准模式允许飞机在转弯、追赶参考点和修正偏差时用到 12 m/s。最初 Large 尽管完成 {raw['successes']}/{raw['missions']}，其中有 {count} 次超过这组任务额外要求的 9 m/s，因此原始批次没有通过整体验收。三种模型都保留这批轨迹和标记。",
            f"The standard envelope allows up to 12 m/s as the tracker handles turns and position errors. Large finished {raw['successes']}/{raw['missions']} missions, yet {count} exceeded the additional 9 m/s budget in this study. The original batch failed that gate. The logs for all three models retain these flags.",
        ),
        "note",
    )
    a.p(
        t(
            "我把任务限速前移到起飞之前，保留 8 m/s 目标，规划和跟踪都按 9 m/s 上限预留制动空间。每个模型先用原上限复飞四次核对装配，再原样重飞 96 次正向任务、15 次负例和 12 次关闭偏好的对照。记分器继续检查原始逐段记录。高速任务有独立的机体上限。",
            "I set the mission cap before launch. The planner and tracker keep the 8 m/s target and budget braking room under a 9 m/s ceiling. Four runs per profile first check parity at the original limit. Each profile then repeats 96 missions, 15 negative controls and 12 runs with the river term off. Scoring still uses the integrated motion. High-speed missions have a separate envelope.",
        )
    )
    a.table(
        t(
            "同一批起飞 · 前后峰值和超限次数 · Δt 是平均任务时长之差",
            "Same launches · before and after · Δt is the change in mean flight time",
        ),
        t(
            ["配置", "峰值 m/s", "超过 9", "限速后完成", "负例", "Δt 秒"],
            ["Profile", "Peak m/s", "Over 9", "Capped", "Controls", "Δt s"],
        ),
        speed_table(results),
    )
    stats = d["stats"]
    c, r = (stats[k] for k in ("comfort_rms", "replans"))
    a.p(
        t(
            f"限速会改变后续的观测。Large 有 {len(d['changed_distances'])} 条正向记录的里程发生变化。平均重规划从 {r['before_mean']:.2f} 次变成 {r['after_mean']:.2f} 次，平顺性 RMS 的均值从 {c['before_mean']:.3f} 变成 {c['after_mean']:.3f}，其中 {c['increased']} 趟反而变差。限速解决的是超限问题，单靠它不能保证每一趟都更平顺。",
            f"Limiting speed can change later observations. Distance changed on {len(d['changed_distances'])} Large flights. Mean replans went from {r['before_mean']:.2f} to {r['after_mean']:.2f}. Mean comfort RMS went from {c['before_mean']:.3f} to {c['after_mean']:.3f} and worsened on {c['increased']} flights. A lower ceiling can address overspeed without smoothing every flight.",
        )
    )
    a.code(
        "bevflight zurich --scene bend --speed-cap 9 --compare speed-cap --lang "
        + a.lang
        + " --out runs/pace"
    )
    a.links(
        (t("原始飞行与标记", "Original logs and flags"), "reports/urban-results.json"),
        (t("逐趟变化", "Paired differences"), "reports/governor/large/summary.json"),
        (t("限速实现", "Governor"), "src/bevflight/governor.py"),
        (t("复核脚本", "Audit"), "tools/governor_study.py"),
    )


def sorties():
    data = load("sorties/recovery")
    training = json.loads((ROOT / "examples/zurich/fusion-sorties/training.json").read_text())
    result = load("sorties/transfer")
    if (
        training["counts"] != data["initial"]
        or training["supplement"]["sha256"] != data["sha256"]
        or list(result["summary"]["scores"]) != list(SAMPLES)
        or result["calls"] != 2688
    ):
        raise ValueError("review automatic acquisition experiment")
    return data, training, result["summary"]


def sample_table(t, summary):
    names = t(
        ["Lite 冻结参考", "原航线", "原航线 + 光照增强", "增强 + 随机补飞", "增强 + 定向补飞"],
        ["Lite frozen", "Base routes", "Base + lighting", "Aug. + random", "Aug. + targeted"],
    )
    data = []
    for k, name in zip(SAMPLES, names, strict=True):
        scores = summary["scores"][k]
        clean, noise = (scores[j] for j in ("clean", "perturbed"))
        data.append(
            [
                name,
                f"{clean['miou']:.2%}",
                f"{noise['miou']:.2%}",
                f"{noise['iou'][5]:.2%}",
                f"{noise['iou'][4]:.2%}",
                f"{noise['iou'][3]:.2%}",
            ]
        )
    return data


def acquisition(a):
    t = a.t
    d, training, summary = sorties()
    zero = d["initial"][-1]
    rand, focus = (d["additional"][k] for k in ("random", "targeted"))
    a.h3(t("自动采集也会漏掉一整个类别", "When automatic collection misses an entire class"))
    a.p(
        t(
            f"我从首批 19 趟自动飞行中保留 3 个街区做校准。剩下 16 趟共有 {sum(d['initial']):,} 次可见格观测，其中运动场只有 {zero} 次。再随机飞 6 趟，增加 {sum(rand):,} 次观测，仍然只有 {rand[-1]} 次运动场。给损失函数加再大的权重，也不能凭空造出正例。",
            f"I reserved three of the first 19 autonomously flown tiles for calibration. The other 16 produced {sum(d['initial']):,} visible cell updates, including {zero} sports-field observations. Six additional random routes contributed {sum(rand):,} updates and {rand[-1]} sports-field examples. No loss weight can create a missing positive.",
        )
    )
    a.p(
        t(
            f"我用已有训练地图的弱标签统计每个 105 m 方窗中的运动场密度，离线选择另一组航线的中点。两组在同六个街区配对，方向、航程、目标离地高、速度、噪声种子和保存的 90 个姿态数相同。起飞时只给端点和飞行条件。定向组采到 {sum(focus):,} 次可见格更新，其中 {focus[-1]:,} 次标为运动场。重复看见的格子会重复计数。这样可以把一次系统性漏采变成可复查的数据问题。",
            f"On training maps only, I ranked 105 m squares by field density and used these weak labels to choose midpoints offline. Matching pairs on the same six tiles share heading, range, nominal height, speed, noise seed and budget of 90 saved poses per arm. Flights receive only endpoints and flight settings. Targeting yielded {sum(focus):,} visible updates, including {focus[-1]:,} field labels. Cells count again when revisited.",
        )
    )
    target = training["arms"]["targeted"]
    a.p(
        t(
            f"我冻结 Lite 的两个感知阶段，在五帧融合后加一个 {target['parameters']:,} 参数的语义修正头。每版训练 {target['epochs']} 轮。随机和定向两组各用 {target['poses']} 个姿态、{target['updates']} 次梯度更新，初值、损失权重和采样次序相同。只用保留的三个街区挑选轮次。最后把完全相同的 1,344 个机位交给五种配置，检查另外 16 块地图上的识别。",
            f"I froze both Lite stages and trained a {target['parameters']:,}-parameter semantic correction head after five-frame fusion for {target['epochs']} epochs. Random and targeted fits each used {target['poses']} poses and {target['updates']} updates with matched initial weights, loss weights and sample order. Only three calibration tiles chose the checkpoints. All five variants then saw the same 1,344 poses over 16 different tiles.",
        )
    )
    a.table(
        t(
            "可见格 mIoU · 后三列为扰动图像下各类 IoU",
            "Visible-cell mIoU · last three columns give perturbed class IoU",
        ),
        t(
            ["方案", "原图", "扰动", "运动场", "道路", "水体"],
            ["Fit", "Clean", "Perturbed", "Field", "Road", "Water"],
        ),
        sample_table(t, summary),
    )
    delta = summary["comparisons"]["targeted_minus_random"]["perturbed"]
    lo, hi = delta["tile_resampling_pp"]
    scores = summary["scores"]
    diff = 100 * (
        scores["targeted"]["perturbed"]["iou"][5] - scores["random"]["perturbed"]["iou"][5]
    )
    a.p(
        t(
            f"在曝光与噪声扰动下，定向相对随机补采的运动场 IoU 相差 {diff:+.2f} 个百分点，六类 mIoU 相差 {delta['delta_pp']:+.2f} 个百分点。按街区分层配对重采样 4,096 次，后一个差值的中央 95% 为 [{lo:+.2f}, {hi:+.2f}]。这是对这批地图波动范围的描述。收益取决于补飞改变了哪些类别的比例。弱标注本身会错，迁移结果也不能代替闭环任务完成率。",
            f"With exposure and noise changes, targeted minus random is {diff:+.2f} percentage points in field IoU and {delta['delta_pp']:+.2f} in six-class mIoU. The middle 95% for the latter over 4,096 paired, stratified tile resamples is [{lo:+.2f}, {hi:+.2f}] points. This describes variability on this panel. Collection shifts the mix of other classes too. Map labels can be wrong, and recognition gains must be checked separately in closed loop.",
        ),
        "note",
    )
    a.links(
        (t("并排看两次补飞", "Replay the pairs"), "web/sorties.html?lang=" + a.lang),
        (t("下载补采记录", "Additional flights"), ASSETS + "/bev-flight-autoflight-extra.zip"),
        (t("从飞行记录训练", "Train on flight records"), "tools/train_sorties.py"),
        (t("逐街区混淆矩阵", "Tile confusion matrices"), "reports/sorties/transfer.json"),
    )
