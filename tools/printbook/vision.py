"""Show what enters the model, the selection procedure and geographic transfer."""

from __future__ import annotations

from statistics import mean

from article.evidence import load

from .layout import Book, fig, h, metrics, note, p, read, source, table


def schema(b):
    t = b.t
    nodes = [
        (0, 134, t("五路相机", "Five views"), "96 × 64 RGB"),
        (166, 142, t("深度与语义", "Depth & classes"), t("稀疏深度", "Sparse depth")),
        (340, 141, t("反投影", "Projection"), t("位姿与测高", "Pose & ranges")),
        (513, 150, t("五帧地图", "Five-frame BEV"), t("概率与高度", "Class & height")),
    ]
    out = ['<svg class="plot" role="img" aria-label="RGB → depth → map" viewBox="0 0 664 79">']
    for i, (x, w, a, c) in enumerate(nodes):
        cx = x + w / 2
        out.append(
            f'<rect fill="{"#113f45" if i == 3 else "#e5f3ee"}" x="{x}" y="3" width="{w}" height="73" rx="6"/>'
        )
        out.append(
            f'<text x="{cx}" y="33" style="font-weight:650;font-size:15px" fill="{"#fff" if i == 3 else "#143a38"}" text-anchor="middle">{a}</text>'
        )
        out.append(
            f'<text x="{cx}" y="54" fill="{"#aee8d7" if i == 3 else "#425d5a"}" text-anchor="middle">{c}</text>'
        )
        if i:
            out.append(
                f'<path d="M{x - 26} 39 h20 m-7 -6 l7 6 -7 6" fill="none" stroke="#087261" stroke-width="2"/>'
            )
    return fig("".join(out) + "</svg>")


def vision(b: Book):
    t = b.t
    tr = load("training-inputs")
    m = tr["mesh"]
    total = sum(q["views"] for q in tr.values())
    n = sum(q["clips"] for q in tr.values())
    dev = {k: load("urban-city-" + k) for k in ("compact", "small", "base", "large")}
    large = dev["large"]
    selected = load("mesh-protocol")["selected"]
    if selected != "large" or total != 33304 or n != 1977:
        raise ValueError("review training attribution")
    b.page(
        t("先看图像，再把证据放回地图", "From pixels to height columns"),
        t("感知  /  训练与选型", "Perception  /  Training and selection"),
        t(
            "我记得当年改过 Qwen3.5 的视觉主干，具体配方已记不清。这里保留两阶段思路，比较小型卷积网络与三种尺寸的 Depth Anything V2。",
            "I remember adapting a Qwen3.5 visual backbone, though the exact recipe is lost. Here I compare a small convolutional network with three sizes of Depth Anything V2.",
        ),
        schema(b),
        h(t("先学会估计距离，再考虑如何飞", "Learning depth before choosing a route")),
        p(
            t(
                "Large 从第 5、12、18、24 层读出特征。冻结编码器，只在最后两层的 Q 和 V 上加秩 8 的可训练增量，联合优化图像任务头。第一阶段估计深度和像素类别。第二阶段把射线投影到地图，估计地面、顶高和语义，再用格子预测修正深度相符的像素。",
                "Large reads layers 5, 12, 18 and 24. The encoder stays frozen while rank-8 updates to Q and V in the last two layers learn alongside the image heads. Stage one predicts depth and pixel classes. Stage two projects rays onto a grid to estimate terrain, surface and class. Cells feed semantic predictions back to depth-consistent pixels.",
            )
        ),
        p(
            t(
                f"四轮输入合计 {n:,} 段、{total:,} 张图。最后一轮使用 19 块训练地图的 {m['clips']} 段、{m['views']:,} 张图，覆盖 3 至 7 帧、起始离地 16 至 165 m、水平速度 2 至 7.5 m/s。训练中加入曝光、色偏和噪声变化，定向采样运动场、道路和水体，并按类别调整损失。",
                f"The four input sets comprise {n:,} clips and {total:,} views. The last pass used {m['clips']} clips and {m['views']:,} views on 19 training tiles. Clips span 3–7 frames, nominal starting heights of 16–165 m and speeds of 2–7.5 m/s. I varied exposure, colour and noise in training, targeted sports areas, roads and water, and reweighted class losses.",
            )
        ),
        table(
            t(
                "开发集  ·  五块街区的六类 mIoU 与深度误差",
                "Development  ·  Six-class mIoU and depth error across five tiles",
            ),
            t(
                ["主干", "图像¹", "AbsRel", "单帧 BEV", "五帧 BEV", "扰动五帧"],
                ["Backbone", "Image¹", "AbsRel", "1-frame BEV", "5-frame BEV", "Noisy 5-frame"],
            ),
            [
                [
                    k.title(),
                    f"{u['clean']['image_miou_excl_sky']:.2%}",
                    f"{u['clean']['image_absrel']:.4f}",
                    f"{u['clean']['one']['miou']:.2%}",
                    f"{u['clean']['five']['miou']:.2%}",
                    f"{u['perturbed']['five']['miou']:.2%}",
                ]
                for k, u in dev.items()
            ],
            focus=3,
        ),
        p(
            t(
                f"¹ 前视、下视去掉天空后，按混淆矩阵合并。Large 的干净图像 mIoU 在回投前为 {large['clean']['before_feedback_miou_excl_sky']:.2%}。AbsRel 越低越好。四种配置共用测距融合头，训练历史不同。按两种条件中较低的五帧 BEV 分数选出 Large。",
                f"¹ Pooled front and nadir views excluding sky, after feedback. Large scored {large['clean']['before_feedback_miou_excl_sky']:.2%} before feedback on clean images. Lower AbsRel is better. The four configurations share range heads and differ in training history. Large won on the lower of its two five-frame BEV scores.",
            ),
            "small",
        ),
        note(
            t("一个会改变结果的前提", "A sensor assumption that matters"),
            t(
                "输入包括已知位姿、每 8 × 8 像素一个的深度采样和可见格的模拟测高。测高误差限定在 ±0.75 m。单靠一台 RGB 相机能否达到相同效果，当前实验回答不了。",
                "The model receives pose, one depth sample per 8 × 8 pixels and simulated surface measurements for visible cells. The assumed range error is bounded by ±0.75 m. Performance using a single RGB camera alone remains unknown.",
            ),
            True,
        ),
        read(
            (t("训练参数与命令", "Training recipe"), source("EXPERIMENTS.md")),
            (t("选型协议", "Selection protocol"), source("reports/mesh-protocol.json")),
        ),
        css="tight",
    )


def class_chart(t, values):
    names = t(
        ["水体", "建筑", "树木", "其他", "道路", "运动场"],
        ["Water", "Buildings", "Trees", "Other", "Roads", "Sports"],
    )
    keys = ("WATER", "BUILDING", "TREE", "OTHER", "ROAD", "FIELD")
    out = ['<svg class="plot" role="img" aria-label="Class IoU" viewBox="0 0 664 154">']
    for i, k in enumerate(keys):
        top = 4 + i * 25
        value = values[k]
        color = "#057766" if value > 0.5 else "#b46123"
        out.append(f'<text x="0" y="{top + 13}" fill="#153d42">{names[i]}</text>')
        out.append(f'<rect x="87" y="{top}" width="512" height="15" fill="#e6efeb" rx="2"/>')
        out.append(
            f'<rect x="87" y="{top}" width="{512 * value:.2f}" height="15" fill="{color}" rx="2"/>'
        )
        out.append(
            f'<text x="661" y="{top + 13}" fill="#143942" text-anchor="end" font-weight="600">{value:.1%}</text>'
        )
    return fig(
        "".join(out) + "</svg>",
        t(
            "八块留出街区  ·  五帧 BEV，干净图像，各类 IoU",
            "Eight held-out tiles  ·  Class IoU on clean views with five-frame BEV",
        ),
    )


def fusion(b: Book):
    t = b.t
    results = load("urban-reserve")
    r = results["clean"]
    z = r["five"]
    h1, h5 = r["one"]["mae_m"], z["mae_m"]
    tiles = results["by_tile"]
    local = mean(x["clean"]["five"]["miou"] for x in tiles.values())
    improves = sum(x["clean"]["five"]["miou"] > x["clean"]["one"]["miou"] for x in tiles.values())
    old = load("urban-blind-large")["clean"]["five"]["miou"]
    b.page(
        t("同一格多看四次，改善了什么", "What four more looks improve"),
        t("时间融合  /  独立地域检查", "Temporal fusion  /  Geographic check"),
        t(
            "五台相机在同一时刻看向不同方向。五帧指的是跨时间的五次观测。前者扩展视野，后者帮助估计同一格有多高、像什么。",
            "Five cameras look in different directions at one instant. Five frames revisit the same cells over time. One extends coverage, the other refines height and class estimates.",
        ),
        metrics(
            (f"{h1:.3f} m", t("单帧顶高 MAE", "Single-frame top MAE")),
            (f"{h5:.3f} m", t("五帧顶高 MAE", "Five-frame top MAE")),
            (f"−{1 - h5 / h1:.1%}", t("顶高误差变化", "Change in top error")),
        ),
        p(
            t(
                "每秒对齐最近五次观测。同一格的类别按可见支持度加权，顶高同时保留均值与判碰上界。相容的测量区间取交集，有冲突时保留更高的障碍。距飞机超过 225 m 后，4 × 4 个细格合为 20 m 块，保留高障碍和观测历史，细窄通道可能暂时消失。",
                "Every second I align the last five observations and weight class evidence by visible support. Height retains a mean and a collision bound. Consistent intervals intersect. Conflicting ones retain the higher obstacle. Beyond 225 m, blocks of 4 × 4 cells merge into 20 m squares. This preserves tall obstacles and observation history but can hide narrow gaps.",
            )
        ),
        table(
            t(
                "选型后另测八块街区  ·  Large，每块 16 段，每段五帧",
                "Large after selection  ·  Eight new tiles, 16 clips of five frames per tile",
            ),
            t(
                ["条件", "图像", "AbsRel", "单帧 BEV", "五帧 BEV", "五帧顶高 MAE"],
                ["Views", "Image", "AbsRel", "1 frame", "5 frames", "5-frame top MAE"],
            ),
            [
                [
                    name,
                    f"{u['image_miou_excl_sky']:.2%}",
                    f"{u['image_absrel']:.4f}",
                    f"{u['one']['miou']:.2%}",
                    f"{u['five']['miou']:.2%}",
                    f"{u['five']['mae_m']:.3f} m",
                ]
                for name, u in [
                    (t("干净", "Clean"), r),
                    (t("扰动", "Noisy"), results["perturbed"]),
                ]
            ],
        ),
        class_chart(t, z["iou"]),
        h(t("高度改善明显，语义改善有限", "The height gain is much clearer")),
        p(
            t(
                f"按可见格合并，干净图像的 BEV mIoU 提升 {(z['miou'] - r['one']['miou']) * 100:.2f} 个百分点，{improves}/8 个街区改善。水体容易识别，运动场依然薄弱。直接平均八个街区的五帧分数只有 {local:.2%}。类别组成和面积差异会影响统计结果。",
                f"Pooled over matched cells, clean BEV mIoU improves by {(z['miou'] - r['one']['miou']) * 100:.2f} percentage points, with gains on {improves}/8 tiles. Water stands out. Sports areas remain weak. Giving each tile equal weight yields only {local:.2%} five-frame mIoU. Area and class mix matter.",
            )
        ),
        p(
            t(
                f"更早一轮在另外五块留出地图上得到 {old:.2%}。那次检查促成了后续改进，两轮数据分开保留。主评测使用开发地图，八区的闭环补充检查另计。当前结果不能外推到其他城市。",
                f"An earlier configuration scored {old:.2%} on five different held-out tiles. That check motivated further work. The two sets stay separate. The main flights use development maps. A separate flight check covers these eight tiles. Transfer to other cities remains untested.",
            ),
            "small",
        ),
        read(
            (t("逐格看概率", "Follow a cell"), b.web + "#perception"),
            (t("八区原始结果", "Tile-level results"), source("reports/urban-reserve.json")),
        ),
        css="tight",
    )
