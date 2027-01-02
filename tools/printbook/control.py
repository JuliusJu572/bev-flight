"""Detailed diagnostics for cruise overshoot and automatic data acquisition."""

from __future__ import annotations

import json
from collections import Counter

from article.controls import sample_table, sorties, speed_scores, speed_table
from article.layout import ROOT

from .layout import Book, fig, h, key, metrics, note, p, read, source, table


def distribution(data, t):
    # One horizontal bin per 0.04 m/s, one dot per positive launch.
    a = [
        '<svg viewBox="0 0 658 193" xmlns="http://www.w3.org/2000/svg" role="img">',
        '<rect width="658" height="193" fill="#f0f5f3"/>',
        '<g font-size="11" fill="#47606c" font-family="monospace">',
    ]

    def x(speed):
        return 106 + 320 * (speed - 8.0)

    for tick in (8.0, 8.25, 8.5, 8.75, 9.0, 9.25, 9.5):
        pos = x(tick)
        a.append(f'<path d="M{pos} 27V184" stroke="#c7d8d6"/>')
        a.append(f'<text x="{pos}" y="18" text-anchor="middle">{tick:g}</text>')
    a.append('<text x="631" y="18" text-anchor="end">m/s</text>')
    a.append(
        f'<path d="M{x(9)} 27V184" stroke="#a44e22" stroke-width="1.5" stroke-dasharray="4 3"/>'
    )
    for j, (name, report) in enumerate(data.items()):
        cy = 53 + 51 * j
        a.append(f'<text x="14" y="{cy + 4}" fill="#12323f" font-size="13">{name.title()}</text>')
        a.append(f'<path d="M88 {cy}H646" stroke="#8baaa8" stroke-width=".8"/>')
        for k, col in enumerate(["#bd5c26", "#007362"]):
            # Stack vertically and split into neighbouring columns for very full bins.
            counts = Counter()
            for sample in report["delta_cases"].values():
                speed = sample["horizontal_peak_mps"][k]
                if not 7.95 <= speed <= 9.64:
                    raise ValueError("speed axis too narrow")
                ix = round(speed * 25)
                n = counts[ix]
                counts[ix] += 1
                cx = x(ix / 25) + (n // 7 - 1) * 3.2
                dy = (n % 7) * 3 + 3.5
                yy = cy + (1 if k else -1) * dy
                if counts[ix] > 28:
                    raise ValueError("review stacked dots")
                a.append(f'<circle cx="{cx:.1f}" cy="{yy:.1f}" r="1.48" fill="{col}"/>')
    return fig(
        "".join(a) + "</g></svg>",
        t(
            "每个点代表一趟任务的水平速度峰值，按 0.04 m/s 分组。超限次数用未分组的原值计算。",
            "One dot per mission peak, grouped in 0.04 m/s bins. The table counts exceedances before binning.",
        ),
    )


def governor(b: Book):
    t = b.t
    logged = speed_scores()
    r = logged["large"]
    d = r["stats"]
    a, z = d["comfort_rms"], d["replans"]
    b.page(
        t("巡航目标和限速是两个数", "A cruise target and a speed ceiling"),
        t("机体约束  /  同一组起飞条件", "Airframe  /  Matched launches"),
        t(
            "设定 8 m/s 巡航后，跟踪器仍要在弯道和纠偏时追赶参考点。标准模式为此留了余量，允许达到 12 m/s。早期任务还有一项更严的要求，任一时刻的水平速度都不应超过 9 m/s。",
            "At an 8 m/s cruise target the tracker still needs to catch up through turns and position corrections. The standard envelope permits 12 m/s. An earlier mission gate also required a horizontal speed at or below 9 m/s throughout.",
        ),
        key(
            ("#bd5c26", t("原始飞行 · 上排", "Original · above")),
            ("#007362", t("附加限速 · 下排", "With cap · below")),
        ),
        distribution(logged, t),
        table(
            t(
                "每种配置均重新飞行  ·  Δt 是 96 趟平均用时之差",
                "Each profile was flown again. Δt is the mean change in duration across 96 tasks.",
            ),
            t(
                ["配置", "峰值 m/s", "超限次数", "限速后完成", "负例", "Δt 秒"],
                ["Model", "Peak m/s", "Above 9", "Capped", "Controls", "Δt s"],
            ),
            speed_table(logged),
        ),
        h(t("让规划和跟踪都知道这个上限", "Budget for braking before takeoff")),
        p(
            t(
                f"尽管 Large 原先完成了 96 项任务，仍有 {len(r['standard_flagged'])} 趟超出 9 m/s。验收因此未通过。我保留每条原始轨迹，在起飞前将任务上限同时传给规划和跟踪器，再用同一批起点、终点、姿态和扰动重飞。",
                f"Large completed all 96 tasks but exceeded 9 m/s on {len(r['standard_flagged'])} flights, so the original batch failed the speed gate. I kept the original logs and passed the cap to the planner and tracker before repeating each launch with the same pose, endpoints and perturbations.",
            )
        ),
        p(
            t(
                "每种模型还有 15 个需要停下的负例、12 趟关闭沿河偏好的对照。先用原来的 12 m/s 上限复飞 4 趟，核对轨迹。高速飞行按另一组机体约束计分。",
                "Each profile also has 15 negative controls and 12 flights with the river term off. Four reruns per profile checked parity at the original limit first. High-speed missions have a separate envelope.",
            )
        ),
        note(
            t("限速也会改变下一帧", "A ceiling changes the next observation"),
            t(
                f"Large 有 {len(r['changed_distances'])} 趟的里程发生变化。平均重规划从 {z['before_mean']:.2f} 变为 {z['after_mean']:.2f} 次。舒适代价均值从 {a['before_mean']:.3f} 变为 {a['after_mean']:.3f}，其中 {a['increased']} 趟变差。限速不能保证每趟都更平顺。",
                f"Distance changed on {len(r['changed_distances'])} Large flights. Mean replans moved from {z['before_mean']:.2f} to {z['after_mean']:.2f}. Comfort RMS moved from {a['before_mean']:.3f} to {a['after_mean']:.3f} and worsened on {a['increased']} flights. A cap cannot smooth every flight.",
            ),
        ),
        read(
            (t("机体模型", "Airframe"), source("AIRFRAME.md")),
            (t("逐趟核对", "Paired runs"), source("reports/governor/large/summary.json")),
            (t("三种目标速度", "Three target speeds"), b.site("speeds.html?case=bend")),
        ),
    )


def samples(t):
    text = (ROOT / "docs/sorties-data.js").read_text().removeprefix("window.SORTIES=")
    data = json.loads(text.strip().removesuffix(";"))["pairs"]
    seq = ['<svg viewBox="0 0 660 134" xmlns="http://www.w3.org/2000/svg">']
    for i, (tile, pair) in enumerate(data.items()):
        x = i * 111
        seq.append(
            f'<g transform="translate({x},0)"><image width="105" height="105" href="{pair["photo"]}"/><rect width="105" height="105" fill="#082131" opacity=".33"/>'
        )
        for name, color in [("random", "#ffbf79"), ("targeted", "#5effc9")]:
            track = pair[name]["track"]
            points = " ".join(f"{x * 0.105:.2f},{105 - y * 0.105:.2f}" for x, y in track)
            seq.append(
                f'<polyline points="{points}" fill="none" stroke="#092838" stroke-width="4.5"/><polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.4"/>'
            )
            for x, y in track[0], track[-1]:
                seq.append(
                    f'<circle cx="{x * 0.105:.2f}" cy="{105 - y * 0.105:.2f}" r="2.65" fill="{color}" stroke="#163439"/>'
                )
        seq.append(
            f'<text x="52.5" y="123" text-anchor="middle" fill="#314e59" font-size="11" font-family="monospace">{tile}</text></g>'
        )
    return fig(
        "".join(seq) + "</svg>",
        t(
            "橙线随机补飞，绿线定向补飞。每幅图边长 1 km，上北下南。航片 ©swisstopo。",
            "Orange shows random routes, green targeted routes. Each tile is 1 km wide with north up. ©swisstopo.",
        ),
    )


def collection(b: Book):
    t = b.t
    d, training, summary = sorties()
    initial = d["initial"]
    random, focus = (d["additional"][k] for k in ("random", "targeted"))
    trained = training["arms"]["targeted"]
    comparison = summary["comparisons"]["targeted_minus_random"]["perturbed"]
    lo, hi = comparison["tile_resampling_pp"]
    diff = 100 * (
        summary["scores"]["targeted"]["perturbed"]["iou"][5]
        - summary["scores"]["random"]["perturbed"]["iou"][5]
    )
    b.page(
        t("多飞六趟，还能漏掉一整类", "Six more flights can still miss a class"),
        t("自动采集  /  类别不平衡", "Data collection  /  Class imbalance"),
        t(
            f"19 趟自动采集保留 3 块街区作校准。其余 16 趟共记录 {sum(initial):,} 个可见格次，运动场是零。给损失函数加再大的类别权重，也不能从空样本里学出运动场。",
            f"I kept three of 19 tiles for calibration. The other 16 flights yielded {sum(initial):,} visible cell updates and no sports fields. Increasing the loss weight alone cannot teach the model a missing class.",
        ),
        samples(t),
        metrics(
            (f"{initial[-1]:,}", t("原始运动场格次", "Original field updates")),
            (f"{random[-1]:,}", t("随机新增", "Random supplement")),
            (f"{focus[-1]:,}", t("定向新增", "Targeted supplement")),
        ),
        p(
            t(
                "在训练区内，我按 105 m 方窗中运动场的密度选择航线中点。随机组和定向组在相同六个街区各取 90 个姿态，匹配航向、航程、离地高度、速度和扰动。参考标注用于离线选线和监督。飞行时只给定端点与起飞条件。",
                "Within training tiles I ranked 105 m squares by labelled field density to choose flight midpoints. Both arms collected 90 poses on the same six tiles, matched on direction, range, height, speed and noise. Labels were used offline for sampling and supervision. Each pilot received only its endpoints and launch conditions.",
            )
        ),
        table(
            t(
                "另 16 个街区的 1,344 个机位  ·  前两列为 mIoU，后三列是扰动下单类 IoU",
                "1,344 positions on 16 other tiles. Overall mIoU, then per-class IoU under perturbation.",
            ),
            t(
                ["训练组", "原图", "扰动", "运动场", "道路", "水体"],
                ["Fit", "Clean", "Perturbed", "Field", "Road", "Water"],
            ),
            sample_table(t, summary),
            css="dense",
            focus=4,
        ),
        p(
            t(
                f"冻结 Lite，在五帧融合后训练一个 {trained['parameters']:,} 参数的修正头。两种补采组都训练 {trained['epochs']} 轮，执行 {trained['updates']} 次更新。定向与随机组之差为运动场 {diff:+.2f}、六类平均 {comparison['delta_pp']:+.2f} 个百分点。",
                f"With Lite frozen I trained a {trained['parameters']:,}-parameter correction head after fusion. Both supplements used {trained['epochs']} epochs and {trained['updates']} updates. Targeted minus random was {diff:+.2f} points for fields and {comparison['delta_pp']:+.2f} points overall.",
            )
        ),
        note(
            t("有了正例之后还得看迁移", "Measure transfer after recovering positives"),
            t(
                f"按街区分层成对重采样 4,096 次，六类平均差值的中间 95% 为 [{lo:+.2f}, {hi:+.2f}]。格次包含对同一位置的重复观测。换了航线，其他类别的分布也会变。",
                f"The central 95% of 4,096 paired, stratified tile resamples spans [{lo:+.2f}, {hi:+.2f}] points overall. Cell counts include repeated views. Moving the flight path also changes the mix of other classes.",
            ),
        ),
        read(
            (t("逐帧看补采", "Inspect the frames"), b.site("sorties.html")),
            (t("训练记录", "Fit logs"), source("examples/zurich/fusion-sorties/training.json")),
            (t("跨区测试", "Transfer"), source("reports/sorties/transfer.json")),
        ),
        css="tight",
    )
