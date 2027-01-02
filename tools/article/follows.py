"""Paired flights on identical launches, with measurements from the flight logs."""

from __future__ import annotations

import json
from html import escape
from statistics import mean

from .evidence import load
from .layout import ROOT, Article


def changes():
    txt = (ROOT / "docs/change-data.js").read_text(encoding="utf8")
    return json.loads(txt.removeprefix("window.CHANGES=").strip().removesuffix(";"))


def plot(row, background, name):
    """Embed the real track samples in tile coordinates in a square SVG."""
    series = row["planes"]
    traces = [[(x, 10000 - y) for _, x, y, *_ in item["steps"]] for item in series]
    xy = traces[0] + traces[1]
    x, y = zip(*xy, strict=True)
    size = min(10000, max(2200, max(x) - min(x), max(y) - min(y)) * 1.26)

    def corner(a):
        return min(10000 - size, max(0, (min(a) + max(a) - size) * 0.5))

    left, top = corner(x), corner(y)
    scene = [
        f'<svg role="img" aria-label="{escape(name, quote=True)}" viewBox="{left:.1f} {top:.1f} {size:.1f} {size:.1f}" xmlns="http://www.w3.org/2000/svg">',
        f'<image href="{background}" width="10000" height="10000"/><rect width="10000" height="10000" fill="#0e2838" opacity=".42"/>',
    ]
    for i, path in enumerate(traces):
        d = " ".join(f"{u},{v}" for u, v in path)
        color = ("#ffbd73", "#62ffdc")[i]
        width = size * (0.008 if i else 0.013)
        dash = "" if i else f' stroke-dasharray="{size * 0.021:.1f} {size * 0.013:.1f}"'
        scene.append(
            f'<polyline points="{d}" fill="none" stroke="#091e30" stroke-width="{width * 1.5:.1f}" stroke-linejoin="round" opacity=".66"/>'
        )
        scene.append(
            f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="{width:.1f}" stroke-linejoin="round"{dash}/>'
        )
    for tag, (u, v) in [("S", traces[0][0]), ("G", traces[0][-1])]:
        scene.append(
            f'<circle cx="{u}" cy="{v}" r="{size * 0.032:.1f}" fill="#fff"/><text x="{u}" y="{v + size * 0.012:.1f}" fill="#102738" font-family="sans-serif" font-size="{size * 0.036:.1f}" text-anchor="middle" font-weight="700">{tag}</text>'
        )
    return "".join(scene) + "</svg>"


def cards(a, keys):
    t = a.t
    entries = changes()
    pairs = []
    for k in keys:
        row = entries[k]
        first, last = row["planes"]
        if k == "approach":
            name = t("低空进场", "Low approach")
            metric = f"{first['yaw']:.0f}° → {last['yaw']:.0f}°"
            unit = t("累计偏航", "Total yaw travel")
        else:
            name = (
                t("高速沿河", "Fast river run") if k == "water" else t("巡航沿路", "Street cruise")
            )
            metric = f"{first['share']:.1%} → {last['share']:.1%}"
            unit = t("走廊内里程比例", "Distance in corridor")
        chart = plot(row, "atlas/" + row["tile"] + "/ortho.avif", name)
        href = f"changes.html?case={k}&amp;lang={a.lang}"
        pairs.append(
            f'<a class="overlay-flight" href="{href}">{chart}<div><b>{name} ↗</b><strong>{metric}</strong><span>{unit}</span></div></a>'
        )
    a.html.append(
        '<figure class="flight-links"><div>'
        + "".join(pairs)
        + "</div><figcaption>"
        + t(
            "橙色虚线为原版，青色为调整版。点图可同步回放两个版本。",
            "Orange dashes show the first run, turquoise the revised run. Open a map for synchronised playback.",
        )
        + " · ©swisstopo</figcaption></figure>"
    )


def handoff(a: Article):
    t = a.t
    pair = changes()["approach"]
    u, v = pair["planes"]
    if not (u["replans"] == v["replans"] and u["speed"] == v["speed"] == 12):
        raise ValueError("incorrect approach case")
    a.h3(t("重规划同样多，怎么少转了一圈？", "Same number of replans, nearly one turn less"))
    a.p(
        t(
            "这一趟从体育场附近出发，目标速度 12 m/s。原来靠近终点时，有一小块地面被遮住了。穿过上方的测距射线只能证明高处可通行，不能证明目标高度也安全。原版挑了很远的下一处观测边界，绕过去再回来。现在允许飞机先靠近遮挡物的近侧，等到看清低处再决定怎么走。没有把被遮住的格子直接放开。",
            "The 12 m/s run starts near the stadium. Near its goal, a small patch is occluded. A ranging ray clears the air above it while leaving the flight altitude uncertain. The earlier planner selected a distant observation frontier, flew past the goal and doubled back. The revised planner can approach the near side of the occlusion and collect another view. The unobserved volume stays closed.",
        )
    )
    a.p(
        t(
            f"两次都重规划 {v['replans']} 次。累计偏航从 {u['yaw']:.1f}° 降到 {v['yaw']:.1f}°，超过 10° 的航向反转从 {u['changes']} 次降到 {v['changes']} 次，用时从 {u['time']:.1f} s 降到 {v['time']:.1f} s。舒适度代价均方根从 {u['comfort']:.3f} 降到 {v['comfort']:.3f}，但加加速度峰值反而从 {u['peak']:.2f} 增到 {v['peak']:.2f} m/s³。这是为解释故障挑出的例子。单看重规划次数，既看不到绕行，也看不到峰值。",
            f"Both runs replan {v['replans']} times. Cumulative yaw falls from {u['yaw']:.1f}° to {v['yaw']:.1f}°, reversals above 10° from {u['changes']} to {v['changes']}, and elapsed time from {u['time']:.1f} to {v['time']:.1f} s. RMS comfort cost falls from {u['comfort']:.3f} to {v['comfort']:.3f}, but peak jerk rises from {u['peak']:.2f} to {v['peak']:.2f} m/s³. I chose this example to illustrate a failure mode. A count of replans alone would miss both the detour and the peak.",
        )
    )
    cards(a, ("approach", "water", "road"))
    a.links(
        (
            t("两条轨迹按秒对齐", "Synchronise both approaches"),
            f"web/changes.html?case=approach&lang={a.lang}",
        ),
        (t("看沿河的取舍", "The river trade-off"), f"web/changes.html?case=water&lang={a.lang}"),
        (
            t("看道路走向", "Compare the road corridor"),
            f"web/changes.html?case=road&lang={a.lang}",
        ),
    )


def data():
    base = load("districts/view")
    keys = [k for k, r in base["cases"].items() if r["group"] in ("road", "corridor")]
    if len(keys) != 24:
        raise ValueError("incomplete corridor panel")
    results = {}
    for name in ("view", "elastic", "steady"):
        study = load("districts/" + name)
        settings = study["settings"].copy()
        gap = settings.pop("link_price", 19.0)
        turn = settings.pop("link_turn", 0.0)
        if settings != base["settings"] or any(
            base["cases"][k]["task_sha"] != study["cases"][k]["task_sha"] for k in keys
        ):
            raise ValueError("unmatched guide variants")
        rows = [study["cases"][k] for k in keys]
        shares = [
            r["within_20m_road"] if r["group"] == "road" else r["within_20m_water"] for r in rows
        ]
        if any(v is None for v in shares):
            raise ValueError("missing corridor measurements")
        results[name] = dict(
            gap=gap,
            turn=turn,
            passed=sum(study["summary"]["groups"][k]["passed"] for k in ("road", "river")),
            scans=sum(r["observations"] for r in rows),
            coverage=mean(shares),
            kilometres=sum(r["distance_m"] for r in rows) / 1000,
            yaw=mean(r["yaw_travel_deg"] for r in rows),
            reversals=sum(r["yaw_reversals_10deg"] for r in rows),
            replans=sum(r["replans"] for r in rows),
            reach=sum(r["expanded"] for r in rows),
            comfort=mean(r["comfort_rms"] for r in rows),
            cruise=mean(r["cruise_share"] for r in rows),
            speed_swaps=sum(r["speed_reversals"] for r in rows),
            risk=sum(r["time_in_band_s"] for r in rows),
            danger=len(set(keys) & set(study["summary"]["unsafe"])),
        )
    return results


def corridor(a: Article):
    t = a.t
    numbers = data()
    base, soft, turn = [numbers[k] for k in ("view", "elastic", "steady")]
    u, v = changes()["water"]["planes"]
    a.h3(t("沿河不等于紧贴河心线", "How much should a missing river cell cost?"))
    a.p(
        t(
            f"上面的高速沿河例子，两架次都到达了目的地。只用机载观测时抄近路，走廊内的航程比例为 {u['share']:.1%}。加上航拍先验后升到 {v['share']:.1%}，代价是多飞 {v['distance'] - u['distance']:.1f} m、多花 {v['time'] - u['time']:.1f} s。沿河任务应该把前一条记为失败，即使它更快。",
            f"Both high-speed river flights above arrived. The onboard-only run cut the corner and spent {u['share']:.1%} of its distance in the corridor. The aerial prior brought that up to {v['share']:.1%} at a cost of {v['distance'] - u['distance']:.1f} extra metres and {v['time'] - u['time']:.1f} s. A faster arrival still fails the follow instruction.",
        )
    )
    a.p(
        t(
            "我把道路和水体都看成有走向的连续结构。若一条直线上的 A、C 两格很像道路，B 的置信度低，就给 B 一部分邻域支持。这个补偿只降低代价，不会凭空生成一次观测。再用 10 m 范围内的连续概率来估计走廊强度 s。高置信区里路线可以左右微调，穿过桥面或树影等弱证据区也有有限价格。",
            "I treat roads and rivers as connected structures. If cells A and C on one axis both look like road, the uncertain middle cell B receives partial support. This reduces its price without fabricating an observation. Local probabilities within 10 m then define corridor strength s. The route can shift laterally in a well-supported band and pay a finite price to cross a shadow or bridge.",
        )
    )
    a.code(
        "weak = max(0, 1 − s / 0.76)\nprice = 1 + λ × weak^1.6\nedge = length_m × (price_A + price_B) / 2 + τ × (Δheading / 45°)²"
    )
    a.p(
        t(
            "这是平面引导线的代价。加入方向代价时，先求省略方向的反向最短路，把结果当作带航向状态的 A* 下界。第一步相对于实际起飞方向计价。局部三维规划器仍逐段计算高度、速度和舒适度，并且单独检查机体扫过的空间和禁飞区。",
            "This objective prices a soft 2D guide. With a turn price, a reverse shortest path that ignores turns supplies a lower bound for heading-aware A*. The first move pays relative to the actual launch heading. Local 3D planning still prices altitude, velocity and comfort, then checks swept volume and exclusion zones independently.",
        )
    )
    table = []
    for settings, label in zip(
        (base, soft, turn),
        (t("原引导", "Original"), t("减轻断点惩罚", "Softer gap"), t("再加航向", "Plus heading")),
        strict=True,
    ):
        q = settings
        table.append(
            [
                label,
                f"{q['gap']:g} / {q['turn']:g}",
                f"{q['passed']}/24",
                f"{q['coverage']:.1%}",
                f"{q['kilometres']:.2f}",
                str(q["replans"]),
                f"{q['yaw']:.1f}°",
                str(q["reversals"]),
                str(q["reach"]),
                str(q["danger"]),
            ]
        )
    a.table(
        t(
            "同一组 24 条走廊任务，贴合率和转角取每趟均值，其余取总数",
            "Same 24 follow requests. Coverage and yaw are flight means, other measurements are totals",
        ),
        t(
            [
                "引导方式",
                "λ / τ",
                "通过",
                "贴合率",
                "km",
                "重规划",
                "累计偏航",
                "航向反转",
                "局部扩展数",
                "安全失败",
            ],
            [
                "Guide",
                "λ / τ",
                "Pass",
                "Coverage",
                "km",
                "Replans",
                "Yaw travel",
                "Reversals",
                "Local expansions",
                "Safety failures",
            ],
        ),
        table,
    )
    a.p(
        t(
            f"把缺口价格降下来，平均累计偏航从 {base['yaw']:.1f}° 降到 {soft['yaw']:.1f}°。再把方向放进引导线搜索，重规划从 {soft['replans']} 次降到 {turn['replans']} 次，巡航带内的时间比例从 {soft['cruise']:.1%} 提到 {turn['cruise']:.1%}，平均累计偏航却回到 {turn['yaw']:.1f}°。三组舒适度代价均方根均值依次是 {base['comfort']:.3f}、{soft['comfort']:.3f}、{turn['comfort']:.3f}。我会优先试 λ=5、τ=0，保留带方向的选项给更看重换线次数的任务。这是同批次调参，公开的 120 条主表仍保留原版设置。",
            f"Lowering the gap price brings mean yaw travel from {base['yaw']:.1f}° to {soft['yaw']:.1f}°. Adding a heading state brings replans down from {soft['replans']} to {turn['replans']} and cruise-band time up from {soft['cruise']:.1%} to {turn['cruise']:.1%}, while yaw rises to {turn['yaw']:.1f}°. Mean RMS comfort cost is {base['comfort']:.3f}, {soft['comfort']:.3f} and {turn['comfort']:.3f}. I would try λ=5 and τ=0 first, keeping the heading option when fewer switches matter. These trials informed tuning. The 120-flight table retains its original settings.",
        )
    )
    a.links(
        (t("复查低断点惩罚", "Check softer gap pricing"), "reports/districts/elastic.json"),
        (t("复查方向代价", "Inspect the turn cost"), "reports/districts/steady.json"),
        (t("查阅引导线实现", "Read the guide code"), "src/bevflight/vision/chart.py"),
    )
