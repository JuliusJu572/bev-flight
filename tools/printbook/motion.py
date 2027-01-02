"""Replanning and dynamics from recorded, 10 Hz traces."""

import gzip
import json

import numpy as np
from article.evidence import load
from article.layout import ROOT

from bevflight.replay_codec import restore_layers

from .layout import Book, cols, fig, h, key, metrics, note, p, read, source, table

COLORS = ("#08785f", "#ce622e", "#365eae")


def bend():
    path = ROOT / "docs/demos/speed-bend.bev"
    logs = json.loads(gzip.decompress(path.read_bytes()))["runs"]
    data = [restore_layers(r) for r in logs]
    assert [r["metrics"]["cruise_target_mps"] for r in data] == [8, 12, 20]
    return data


def graph(
    b,
    traces,
    xlim,
    ylim,
    *,
    width=686,
    height=185,
    marks=(),
    bands=(),
    unit="m/s",
    ticks=4,
    zero=False,
):
    """Single data space for all traces. Markers use recorded event times."""
    left, right, top, bottom = 41, width - 19, 16, height - 26

    def x(v):
        return left + (right - left) * v / xlim

    def y(v):
        return top + (bottom - top) * (ylim[1] - v) / (ylim[1] - ylim[0])

    def text(i, j, s, align="middle", fill="#536c70"):
        return f'<text x="{i:g}" y="{j:g}" fill="{fill}" text-anchor="{align}" font-size="11.5" font-family="monospace">{s}</text>'

    svg = [f'<svg class="plot" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">']
    svg.append(f'<rect width="{width}" height="{height}" fill="#f2f5f2" rx="6"/>')
    for a, c in bands:
        svg.append(
            f'<rect x="{x(a)}" y="{top}" width="{x(c) - x(a)}" height="{bottom - top}" fill="#cbe7db"/>'
        )
    for val in np.linspace(ylim[0], ylim[1], ticks + 1):
        stroke = "#829f9b" if zero and abs(val) < 1e-7 else "#cedbd6"
        svg.append(f'<path d="M{left},{y(val)}H{right}" stroke="{stroke}"/>')
        svg.append(text(left - 6, y(val) + 4, f"{val:g}", "end"))
    for at in np.linspace(0, xlim, 6):
        svg.append(text(x(at), bottom + 18, f"{at:g}" + (" s" if at == xlim else "")))
    for mark in marks:
        svg.append(
            f'<path d="M{x(mark)},{top}V{bottom}" stroke="#80623f" stroke-width="1.2" stroke-dasharray="3 3"/>'
        )
    for color, (time, values) in zip(COLORS, traces, strict=False):
        line = " ".join(
            f"{x(a):.2f},{y(c):.2f}" for a, c in zip(time, values, strict=True) if 0 <= a <= xlim
        )
        if min(values) < ylim[0] - 0.001 or max(values) > ylim[1] + 0.001:
            raise ValueError("plot range would clip measured data")
        svg.append(
            f'<polyline points="{line}" fill="none" stroke="{color}" stroke-linejoin="round" stroke-width="1.8"/>'
        )
    svg.append(text(right - 4, top + 12, unit, "end"))
    return "".join(svg) + "</svg>"


def stitch(b: Book):
    t = b.t
    run = bend()[-1]
    a = run["metrics"]
    events = [e for e in run["events"] if e["seam"]]
    e = events[0]
    seam = e["seam"]
    t0 = e["time"]
    t1 = t0 + seam["retained"]
    before = seam["before"]
    assert max(seam["after"]) < 1e-6
    time = np.asarray(run["ticks"])[:, 0]
    acc = np.asarray(run["dynamics"])[:, 3:6]
    chart = graph(
        b,
        [(time, acc[:, i]) for i in range(3)],
        55,
        (-3, 3),
        marks=[e["time"] for e in events],
        bands=[(t1, t1 + seam["duration"])],
        unit="m/s²",
        ticks=6,
        zero=True,
    )
    b.page(
        t("重规划时，怎样接住上一段", "Joining a new plan in motion"),
        t("轨迹  /  跨段连续性", "Guidance  /  Continuity"),
        t(
            "沿河弯飞行时，相机可以每秒看一次。只在已知航段接近用完、前方风险变了，或确实偏离原计划时，才值得换一条线。",
            "A river bend can be observed every second. It merits a new path when a known segment runs short, risk changes ahead or tracking leaves the plan.",
        ),
        metrics(
            (f"{a['time_s']:.1f} s", t("弯道高速试验", "High-speed bend")),
            (a["observations"], t("观测次数", "Observations")),
            (a["replans"], t("实际换线", "Replans")),
            (f"{t0:g} s", t("第一次换线", "First replan")),
        ),
        fig(
            chart,
            t(
                "10 Hz 执行记录。虚线为换线时刻，浅绿色为第一次拼接曲线覆盖的时间。后续换线可能提前替换余段。",
                "Tracked at 10 Hz. Dashes mark replans. Shading spans the first connector as planned. A later replan can replace its tail.",
            ),
        ),
        key(
            *[
                (c, t(*names))
                for c, names in zip(
                    COLORS, [("前向", "Forward"), ("横向", "Left"), ("垂向", "Up")], strict=True
                )
            ]
        ),
        h(t("把新轨迹当成建议", "The candidate is provisional")),
        p(
            t(
                f"第 {t0:g} 秒，如果生硬地换到新候选，相接处的速度向量会相差 {before[1]:.2f} m/s，加速度会相差 {before[2]:.2f} m/s²。控制器保留旧轨迹前方 {seam['retained']:.2f} 秒，向新计划的下游找一个能接上的位置，用五次多项式同时匹配两端的位置、速度和加速度。",
                f"At {t0:g} s a direct swap would produce a {before[1]:.2f} m/s velocity mismatch and a {before[2]:.2f} m/s² acceleration mismatch. The controller retains {seam['retained']:.2f} s of the old plan and searches downstream for a join. A quintic matches position, velocity and acceleration at both ends.",
            )
        ),
        cols(
            h(t("先查可行性", "Check feasibility"))
            + p(
                t(
                    "检查整段曲线扫过的格子与导数界。拼不上时，可以沿有效旧段继续、减速或停下，不能用平滑掩盖一条穿楼的线。",
                    "Check swept cells and derivative bounds. If the join fails, use a valid prefix, slow down or stop. Smoothing cannot justify crossing a building.",
                )
            ),
            h(t("连续仍然可以有起伏", "Continuity still allows motion"))
            + p(
                t(
                    "这处拼接的三个误差均小于百万分之一。它说明两条参考线接得上。执行中的速度变化和加加速度还要单独测量。",
                    "All three join errors are below one millionth in their respective units. The reference pieces meet. Tracked speed changes and jerk still need measurement.",
                )
            ),
        ),
        note(
            t("怎么给 A* 提前计价", "How the search prices motion"),
            t(
                "按前、左、上三轴估计换速代价。对时长 T 的平滑三次换速，积分加速度平方为 6Δv²/(5T)，加加速度平方为 12Δv²/T³。连续小幅改向，比最后一刻猛转更便宜。实际执行后再用 10 Hz 记录评分。",
                "A cubic velocity blend over T incurs integrated squared acceleration 6Δv²/(5T) and squared jerk 12Δv²/T³ per axis. The search estimates these costs along forward, left and up. The executed path is scored separately at 10 Hz.",
            ),
        ),
        read(
            (
                t("检查第一次换线", "Inspect the first join"),
                b.site(f"demos/speed-bend.html?variant=v20&at={t0:g}&paused"),
            ),
            (t("轨迹拼接", "Joining code"), source("src/bevflight/stitch.py")),
            (t("舒适度计算", "Comfort model"), source("src/bevflight/comfort.py")),
        ),
    )


def pace(b: Book):
    t = b.t
    d = load("speed-study")
    rr = bend()
    traces = []
    for r in rr:
        v = np.array(r["dynamics"])
        traces.append((np.asarray(r["ticks"])[:, 0], np.linalg.norm(v[:, :2], axis=1)))
    chart = graph(b, traces, 100, (0, 22), height=167, ticks=4)
    labels = [("8 m/s", "28.8 km/h"), ("12 m/s", "43.2 km/h"), ("20 m/s", "72 km/h")]
    data = []
    for k in ("8", "12", "20"):
        q = d["by_speed"][k]
        m = q["means"]
        data.append(
            [
                k,
                f"{q['passed']}/{q['total']}",
                f"{m['time_s']:.1f}",
                f"{m['avg_horizontal_mps']:.2f}",
                f"{m['replans']:.2f}",
                f"{m['cruise_share']:.1%}",
                f"{m['comfort_rms']:.3f}",
            ]
        )
    pair = load("ablations/event-policy/updates")
    new, old = pair["events"]["mean"], pair["extra"]["mean"]
    b.page(
        t("巡航速度不是每秒都要追的数字", "Cruise speed is a target"),
        t("机体  /  三档对照", "Vehicle  /  Three speeds"),
        t(
            "我把同样的四条河道、四条道路和四条定高低空路线各飞三遍。目标速度不同，仍然要减速入弯，并在终点收住。",
            "Each of four river, four road and four level routes was flown at three target speeds. Every mode must still slow for bends and stop at the goal.",
        ),
        fig(
            chart,
            t(
                "同一条弯道上实际执行的水平速度。三条线长度不同，因为完成时间不同。",
                "Tracked horizontal speed on the same bend. Each curve ends at its own arrival time.",
            ),
        ),
        key(
            *[
                (color, name + "  ·  " + value)
                for color, (name, value) in zip(COLORS, labels, strict=True)
            ]
        ),
        table(
            t(
                "每档 12 趟，耗时与运动量为逐趟均值",
                "12 flights per speed. Time and motion use flight means.",
            ),
            t(
                ["目标 m/s", "通过", "耗时 s", "平均 m/s", "重规划", "巡航占比", "RMS"],
                ["Target m/s", "Pass", "Time (s)", "Mean m/s", "Replans", "Cruise", "RMS"],
            ),
            data,
        ),
        p(
            t(
                "巡航占比剔除起止各 4 秒，统计落在目标 ±0.75 m/s 的时间。RMS 将三轴速度偏差、加速度和加加速度分别归一化并加权，越低越平稳。它是工程比较指标。",
                "Cruise share excludes four seconds per end and uses ±0.75 m/s around the target. RMS combines normalized speed error, acceleration and jerk on three axes. Lower values indicate smoother motion in this engineering proxy.",
            ),
            "small",
        ),
        h(t("速度翻倍，弯道需要更大的空间", "A faster bend needs more space")),
        p(
            t(
                "仿真把合加速度限制在 2.5 m/s²，加加速度限制在 3.5 m/s³，上升与下降分别限制在 3.5 和 2.5 m/s。偏航角速度上限为 18°/s，角加速度为 24°/s²。只考虑横向加速度，20 m/s 匀速转弯的半径至少约 160 m。窄弯里必须主动减速。",
                "The simulated vehicle limits resultant acceleration to 2.5 m/s² and jerk to 3.5 m/s³. Climb and descent are capped at 3.5 and 2.5 m/s. Yaw rate and acceleration are limited to 18°/s and 24°/s². Even using all acceleration laterally, a steady turn at 20 m/s needs a radius of at least 160 m.",
            )
        ),
        p(
            t(
                f"另做 {pair['events']['total']} 趟成对测试。与看到新格就额外尝试更新相比，按事件触发使平均换线次数从 {old['replans']:.2f} 变为 {new['replans']:.2f}，速度反转次数从 {old['speed_reversals']:.2f} 变为 {new['speed_reversals']:.2f}。",
                f"In a separate {pair['events']['total']}-flight comparison, replacing extra refreshes on new cells with event triggers changed mean replans from {old['replans']:.2f} to {new['replans']:.2f} and speed reversals from {old['speed_reversals']:.2f} to {new['speed_reversals']:.2f}.",
            )
        ),
        note(
            t("参考边界", "Reference limits"),
            t(
                "参考 DJI Air 3 公开规格设计。上述舒适性限制由本项目设定。20 m/s 档使用单独的仿真测距，不能根据本试验推断真机在运动模式能自动避障。",
                "The DJI Air 3 specifications informed the envelope. The comfort limits are project choices. The 20 m/s study uses separate simulated ranging. It gives no evidence of real Sport-mode obstacle avoidance.",
            ),
            True,
        ),
        read(
            (t("同步回放", "Synchronized replay"), b.site("speeds.html?case=bend")),
            (t("约束与出处", "Limits and sources"), source("AIRFRAME.md")),
            (t("逐趟数据", "All runs"), source("reports/speed-study.csv")),
        ),
    )
