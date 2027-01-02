"""Evidence from matched sensor rays, observed before scoring the commands."""

from __future__ import annotations

from .evidence import load
from .layout import Article


def optical_rows(t):
    base = load("paired/review-rays")["metrics"]["both"]
    rows = []
    for k, title in (
        ("compact", t("基础网络", "Compact")),
        ("pull", t("直接吸附柱面", "Snap to column")),
        ("image", t("图像修正", "Image residual")),
        ("range", t("图像与测距", "Range fusion")),
        ("attention", t("门控注意力", "Gated attention")),
    ):
        match = base["matched"][k]
        rows.append(
            (
                title,
                f"{base['labels'][k]['miou']:.2%}" if k != "pull" else "—",
                f"{base['all'][k]['absrel']:.4f}" if k != "pull" else "—",
                f"{match['mae_3d']:.2f}",
                f"{match['p50']:.2f}",
                f"{match['p90']:.2f}",
                f"{match['within_5']:.1%}",
            )
        )
    return rows


def geometry(a: Article):
    t = a.t
    r = load("paired/review-rays")
    q = load("paired/review-uncertainty")
    m = r["metrics"]["both"]
    n = m["matched"]["range"]["n"]
    if n != sum(
        q["n"] for q in [r["metrics"][c]["matched"]["compact"] for c in ("front", "down")]
    ):
        raise ValueError("ray counts")
    a.h3(t("框已经对了，点为什么还会偏？", "A good box can still put a point in the wrong place"))
    a.p(
        t(
            f"一条斜射线可以先穿过树冠，再撞到后面的外墙。5 m 的柱子只存一层顶高，把像素强行移到第一次碰到的柱面，可能会把墙上的点拉到树梢上。我在 {len(r['cases'])} 条搜索航线上固定了 {m['views'] // 2:,} 对曝光。不同模型重看相同的像素，即便某个模型早就想转弯，几何测量也沿原来的搜索方向继续。真正的任务完成率另算。",
            f"An oblique ray can cross foliage on its way to a wall. Each 5 m column stores one top height. Snapping every pixel to its first column intersection can move the wall onto a tree. I fixed {m['views'] // 2:,} synchronized exposure pairs along {len(r['cases'])} search legs. For geometry each model sees the same pixels through the end of the scan, even if its policy would already have turned. I score closed-loop flights separately.",
        )
    )
    a.table(
        t("固定双相机，苏黎世旧区域复测", "Body-fixed cameras, previously studied areas"),
        t(
            ["版本", "图像 mIoU", "AbsRel", "平均 m", "中位 m", "P90 m", "≤5 m"],
            ["Model", "Image mIoU", "AbsRel", "Mean m", "Median m", "P90 m", "≤5 m"],
        ),
        optical_rows(t),
    )
    a.p(
        t(
            f"前两列覆盖全图的语义及可见表面的深度。深度统计排除了直接测距的锚点，共 {m['all']['range']['n']:,} 个像素。后四列对照 {n:,} 条共同射线，只纳入参考类别吻合、有检测框支持、基础语义网络能认出且能求柱面交点的像素。它们不足以估计漏检率。最后一列的 5 m 衡量定位误差，与飞行靠近障碍时的软代价无关。",
            f"The first two columns cover image semantics and depth on visible surfaces. Depth excludes direct range anchors, leaving {m['all']['range']['n']:,} pixels. The last four use {n:,} matched rays with the correct reference class, box support, compact semantic support and a valid column intersection. This subset cannot measure missed detections. The 5 m column measures localization error. It is separate from the soft price for passing near a solid.",
        ),
        "footnote",
    )
    e = q["estimates"]
    effects = e["contrasts"]["both"]
    change = effects["range minus compact"]["mae_3d"]
    extra = effects["attention minus range"]["mae_3d"]
    lo, hi = sorted(-v for v in change["percentile_95"])
    attention = 100 * abs(extra["delta"])
    a.p(
        t(
            f"我按 {len(q['by_tile'])} 个起飞地块做了 {e['draws']:,} 次配对重采样。图像与测距联合修正后，三维平均误差下降 {-change['delta']:.2f} m，95% 百分位区间为 {lo:.2f} 到 {hi:.2f} m。{change['tile_count']} 个有共同射线的地块中，{change['favorable_tiles']} 个改善。门控注意力平均再降 {attention:.1f} cm，只在 {extra['favorable_tiles']} 个地块改善。相邻地块仍可能共享物体。小幅优势是否值得额外计算，要结合闭环结果判断。",
            f"I ran {e['draws']:,} paired resamples over {len(q['by_tile'])} launch tiles. Range fusion reduced mean 3D error by {-change['delta']:.2f} m, with a 95% percentile interval of {lo:.2f} to {hi:.2f} m. It improved {change['favorable_tiles']} of {change['tile_count']} tiles with matched rays. Gated attention saved another {attention:.1f} cm on average, improving {extra['favorable_tiles']} tiles. Adjacent tiles can share objects. Closed-loop outcomes matter when deciding whether the extra computation pays off.",
        )
    )
    a.links(
        (t("分镜头误差", "Errors by camera"), "reports/paired/review-rays.json"),
        (t("地块统计与区间", "Tile sums and intervals"), "reports/paired/review-uncertainty.json"),
    )
