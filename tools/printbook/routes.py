"""Planning terms and a paired flight trace on the survey orthophoto."""

from __future__ import annotations

from article.evidence import load, rows
from article.layout import ROOT
from build_records import recovery_pair

from .layout import Book, cols, fig, h, key, note, p, read, source, table, uri


def risk(b: Book):
    t = b.t
    f = next(r for r in rows("urban-flights") if r["case"] == "fixed-1-level")
    d = float(f["distance_m"])
    band = float(f["distance_in_band_m"])
    at = b.data("grove-data")["at"]
    if f["pass_mission"] != "1" or f["collision_free"] != "1" or not band:
        raise ValueError("review fixed-height example")
    b.page(
        t("5 米之内，路线依然可选", "Inside the 5 m band"),
        t("加权 A*  /  约束与偏好", "Weighted A*  /  Costs and constraints"),
        t(
            "机体接触障碍就算碰撞。向外延伸 5 m 的区域只增加代价。窄处依然可走，路程相近时，飞机更愿意远离障碍。",
            "Touching an obstacle counts as a collision. Within 5 m of the surface, flight costs a little more. This keeps narrow passages open and favours more space on similar routes.",
        ),
        cols(
            b.photo(
                "grove-seen.jpg",
                t("预测 BEV  ·  累积的语义与高度", "Predicted BEV  ·  Class and height history"),
            ),
            b.photo(
                "grove-risk.jpg",
                t(
                    "同一时刻  ·  按当前飞行高度显示风险",
                    "Same instant  ·  Cost at the current altitude",
                ),
            ),
        ),
        key(
            ("#faaf32", t("加价可通行", "Passable at a cost")),
            ("#e44329", t("当前高度被占用", "Occupied at this altitude")),
            ("#d83e76", t("明确禁飞", "Explicit exclusion")),
        ),
        h(t("从二维地块展开到三维动作", "From a map column to a flight action")),
        p(
            t(
                "每秒更新机头前 200 m、后 100 m、左右各 100 m 的局部地图。搜索状态有平面位置、5 m 高度层、八个航向和进入速度类型。斜爬时取水平与上升用时的较大值。上升和下降上限分别为 3.5 和 2.5 m/s。定高任务只保留一层。",
                "Every second the map updates up to 200 m ahead, 100 m behind and 100 m on each side. Search states include position, 5 m altitude level, eight headings and incoming velocity class. A diagonal climb takes the longer of its horizontal and vertical times. Ascent and descent are limited to 3.5 and 2.5 m/s. Fixed-height tasks keep one level.",
            )
        ),
        p(
            t(
                "终点在视野之外时，同时比较多个边界点。已知段计入时间、转向、升降、平顺性和任务代价。未知段只估计续航时间并按米加价。发现已知屏障还会估计绕路。每次只执行已检查的前段。启发式权重为 1.18，不保证全局最短。",
                "Several frontiers compete. Known segments pay for time, turning, climb, comfort and mission preferences. The unknown tail estimates time plus a per-metre cost and accounts for known detours. Only the checked prefix is flown. The heuristic weight of 1.18 trades global optimality for search speed.",
            )
        ),
        '<div class="math">ΔC / Δt  =  (0.85 + 0.25 σ / √n) · max(0, 1 − d / 5)²</div>',
        p(
            t(
                "d 是机体外缘到障碍实体的三维距离，σ 是高度分歧，n 是观测次数。d = 4.9 m 时，单独的距离项只增加 0.034% 的时间代价。判碰另查整段扫过的范围。建筑投影禁飞与矩形禁区在所有高度生效。",
                "Here d measures the distance from the aircraft envelope to a solid, σ the height disagreement and n the observation count. At d = 4.9 m the distance term alone adds 0.034% of travel time. Collision checks cover swept segments independently. Roof bans and rectangular exclusions apply at all heights.",
            ),
            "small",
        ),
        note(
            t("在定高穿行中验证", "A fixed-height example"),
            t(
                f"fixed-1-level 保持街区坐标高度 25 m。全程 {d:.1f} m，其中 {band:.1f} m（{band / d:.1%}）在风险带内，完成任务且没有接触。带内里程按 10 Hz 的参考表面采样估计。",
                f"At 25 m in the local height frame, fixed-1-level flew {d:.1f} m, including {band:.1f} m ({band / d:.1%}) within the band. It finished without contact. Band distance uses 10 Hz samples of the reference surface.",
            ),
        ),
        read(
            (t("查看风险带", "Inspect the band"), b.replay("grove", "risk", at)),
            (t("查看 A* 实现", "A* implementation"), source("src/bevflight/planner.py")),
        ),
        css="tight",
    )


def on_map(t, pair):
    image = uri(ROOT / "docs/atlas/2679-1250/ortho.avif")
    out = [
        f'<svg class="plot" role="img" aria-label="{t("苏黎世河道两次航迹对照", "Two routes on the same river")}" viewBox="0 390 785 397" xmlns="http://www.w3.org/2000/svg"><image x="0" y="0" width="1000" height="1000" href="{image}"/><rect y="390" x="0" width="785" height="397" fill="#0d1e2b" fill-opacity=".37"/>'
    ]
    old, new = pair.values()
    paths = []
    for name in ("recovery", "loop"):
        points = pair[name]["track"]
        if not all(0 < x < 785 and 390 < 1000 - y < 787 for _, x, y in points):
            raise ValueError("uncropped flight trace required")
        paths.append("M" + " ".join(f"{x:.2f},{1000 - y:.2f}" for _, x, y in points))
    for path in paths:
        out.append(
            f'<path d="{path}" fill="none" stroke="#071f24" stroke-opacity=".9" stroke-linejoin="round" stroke-width="6"/>'
        )
    out.append(
        f'<path d="{paths[0]}" stroke="#51ffcc" fill="none" stroke-linecap="round" stroke-linejoin="round" stroke-width="3.4"/>'
    )
    out.append(
        f'<path d="{paths[1]}" stroke="#ffba62" fill="none" stroke-dasharray="6 5" stroke-linecap="round" stroke-linejoin="round" stroke-width="2.7"/>'
    )
    change = next(a for a in new["track"] if a[0] >= new["changes"][0])
    for (x, y), msg, dx, dy, color in [
        (old["start"], t("起点", "Start"), 0, 38, "#fff"),
        (old["goal"], t("终点", "Goal"), 0, -33, "#51ffcc"),
        (old["track"][-1][1:], t("原策略超时", "Timeout"), 0, -34, "#ffba62"),
        (change[1:], t("首次修正", "First change"), 24, 90, "#51ffcc"),
    ]:
        y = 1000 - y
        cx = max(66, min(720, x + dx))
        cy = y + dy
        width = 98 if len(msg) <= 7 else 122
        out.append(f'<path d="M{x} {y} L{cx} {cy}" stroke="{color}" stroke-width="1.1"/>')
        out.append(
            f'<circle cx="{x}" cy="{y}" r="7" fill="{color}" stroke="#061b24" stroke-width="2"/>'
        )
        out.append(
            f'<rect x="{cx - width / 2}" y="{cy - 16}" width="{width}" height="32" rx="4" fill="#0e2730"/><text text-anchor="middle" x="{cx}" y="{cy + 6}" fill="{color}" style="font-size:16px;font-weight:600">{msg}</text>'
        )
    out.append(
        '<g fill="#fff"><rect x="648" y="738" width="100" height="4"/><text text-anchor="middle" x="698" y="763" style="font-weight:620;font-size:15px">100 m</text><text x="743" y="425" style="font-weight:620;font-size:17px">N ↑</text></g>'
    )
    return fig("".join(out) + "</svg>") + key(
        ("#c57924", t("虚线 · 原策略", "Dashed · original")),
        ("#008466", t("实线 · 带进度检查", "Solid · progress check")),
        ("#496570", t("每秒采样 · 北向上", "One sample per second · north up")),
    )


def river(b: Book):
    t = b.t
    pair = recovery_pair(ROOT / "reports")
    old, new = pair.values()
    data = load("urban-curves")
    on, off = data["rules"], data["plain"]
    b.page(
        t("沿河飞，为什么会越飞越远", "A wrong turn at the fork"),
        t("闭环诊断  /  弯河任务 bend-2-rest", "Flight analysis  /  bend-2-rest"),
        t(
            f"原策略有 {old['share']:.1%} 的里程靠近水体，飞了 {old['distance']:.0f} m 却超时了。每次重规划都找到了便宜的临水路径，连在一起却在支流上折返。",
            f"The aircraft stayed near water for {old['share']:.1%} of the distance and flew {old['distance']:.0f} m before timing out. A succession of cheap waterfront plans kept it doubling back along the wrong branch.",
        ),
        on_map(t, pair),
        table(
            "",
            t(
                ["同一起点与随机种子", "结果", "时间", "里程", "近水里程"],
                ["Matched launch and seed", "Result", "Time", "Distance", "Near water"],
            ),
            [
                [
                    mode,
                    status,
                    f"{v['seconds']:.1f} s",
                    f"{v['distance']:.0f} m",
                    f"{v['share']:.1%}",
                ]
                for mode, status, v in [
                    (t("原策略", "Original"), t("超时", "Timeout"), old),
                    (t("加入进度检查", "Progress check"), t("到达", "Arrived"), new),
                ]
            ],
            focus=1,
        ),
        p(
            t(
                "水体影响按概率乘以高斯距离衰减，尺度 14 m，权重 3.2。建筑代价按概率乘以指数衰减，尺度 9 m，权重 2.2。对同一类取周边最强影响，避免把同一栋楼重复计价。",
                "Water evidence decays as a Gaussian over 14 m with weight 3.2. Building evidence decays exponentially over 9 m with weight 2.2. Each influence scales with class probability. I use the strongest nearby response per class to avoid counting one building many times.",
            )
        ),
        p(
            t(
                f"如果最近约 80 m 水平航程只换来不足 20% 的有效前进，就暂时提高低进展边界点的代价，恢复到 45% 才退出。首次修正出现在第 {new['changes'][0]:g} 秒。短距离绕障时仍然允许背离终点。",
                f"If about 80 m of horizontal travel closes less than 20% of that distance to the goal, slow-progress frontiers cost more until progress returns to 45%. The first correction came at {new['changes'][0]:g} s. A temporary retreat around an obstacle remains possible.",
            )
        ),
        p(
            t(
                f"另一组 12 对弯河飞行中，关掉沿河偏好时，平均近水里程占 {off['mean_share']:.1%}，通过 {off['passed']}/12。开启后为 {on['mean_share']:.1%}，通过 {on['passed']}/12。水面本身开阔，建筑避让也会把飞机推向河道。",
                f"In a separate set of 12 pairs, turning the river term off gave {off['mean_share']:.1%} near water and {off['passed']}/12 passes. With it on, the results were {on['mean_share']:.1%} and {on['passed']}/12. Open water and building avoidance already favour the river.",
            ),
            "small",
        ),
        read(
            (t("同步播放两趟航迹", "Play both traces"), b.web + "#bendPair"),
            (t("弯河对照原表", "Paired route data"), source("reports/urban-curves.csv")),
        ),
        css="tight",
    )
