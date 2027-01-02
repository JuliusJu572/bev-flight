"""Compute claims are read from matched cases, including failed candidates."""

from __future__ import annotations

import json

from .evidence import load
from .layout import ROOT, Article

FORMATS = {"fp32": "FP32", "fp16": "FP16", "fp8": "FP8", "fp8fit": "FP8 fit"}


def training(a: Article):
    t = a.t
    cfg = json.loads((ROOT / "examples/zurich/fusion/training.json").read_text())
    init = load("deploy/accuracy")
    r = init["rows"]
    fitted = load("fusion/compact/portable")
    more = load("fusion/ema/portable")
    if any(
        d["inputs_sha256"] != init["inputs_sha256"] or d["poses"] != 100 for d in [fitted, more]
    ):
        raise ValueError("deployment input mismatch")
    a.h3(t("能把四次推理变成一次吗？", "Can one pass replace four?"))
    a.p(
        t(
            "最直接的省时办法是少算几遍。便携版原先把 BEV 特征转四个方向，再把四份预测转回去平均。我先固定相机和测距，只留一个方向。五帧 BEV 降幅超出了我给压缩预留的一个百分点。",
            "Portable rotates the grid features four ways, maps the four outputs back to the original orientation and averages them. I kept the cameras and range samples fixed and tried just one orientation. Five-frame BEV accuracy fell outside the one-point loss budget.",
        )
    )
    a.p(
        t(
            f"我给单方向版加了一个 {cfg['parameters']:,} 参数的门控融合头。它对齐每格最近几次观测，读取类别概率、周围高差和相机里的小块纹理。三种尺度的特征汇合后，每格学一个门值，决定保留多少旧判断、采用多少上下文。这个头只能改类别概率。它没有权限修改高度、抹去障碍或填出从没看到的地面。",
            f"I added a gated fusion head with {cfg['parameters']:,} parameters to the single pass. It aligns recent observations of each cell and reads class probabilities, local relief and small image patches. A gate combines earlier evidence with context at three scales. The head updates category probabilities only. It cannot change heights, erase an obstacle or mark unseen ground visible.",
        )
    )
    w = cfg["weight"]
    a.p(
        t(
            f"这次自动生成了 {len(cfg['views'])} 块训练区域上的 {cfg['fit_views']:,} 个拟合机位和 {cfg['dev_views']:,} 个调参机位，按图块隔开。道路和场地的损失权重分别为 {w[4]:.2f} 和 {w[5]:.2f}，建筑为 {w[1]:.2f}。在本机 GPU 训练 {cfg['epochs']} 轮，保留第 {cfg['selected']} 轮。另一版把通道加宽并对参数做指数移动平均，成绩反而低。两版训练设置也有差异，不能只归因于宽度。",
            f"The simulation generated {cfg['fit_views']:,} fitting poses and {cfg['dev_views']:,} calibration poses over {len(cfg['views'])} training-area tiles, split by tile. Road, field and building loss weights were {w[4]:.2f}, {w[5]:.2f} and {w[1]:.2f}. I trained on the local GPU for {cfg['epochs']} epochs and retained epoch {cfg['selected']}. A wider run with an exponential moving average scored lower. Other training settings differed too, so width alone cannot explain the change.",
        )
    )
    models = [
        ("Large", r["large-reference"]),
        ("Portable · 4×", r["portable-fp32"]),
        ("Portable · 2×", r["portable-fp32-r2"]),
        ("Portable · 1×", r["portable-fp32-r1"]),
        ("1× + Fusion 32 EMA", more),
        ("1× + Fusion 24", fitted),
    ]

    def stats(key, d):
        def score(x):
            return x["five"]["miou"] if "five" in x else x["bev"]

        a, b = score(d["clean"]), score(d["perturbed"])
        return [key, f"{a:.2%}", f"{b:.2%}", f"{100 * (b - a):+.2f}"]

    a.table(
        t("同一批 100 个机位 · 五帧 BEV mIoU", "Same 100 poses · five-frame BEV mIoU"),
        t(
            ["推理方式", "原图", "扰动", "变化 (百分点)"],
            ["Inference", "Original", "Perturbed", "Δ (pp)"],
        ),
        [stats(k, d) for k, d in models],
    )
    a.links(
        (t("融合结构", "Fusion architecture"), "src/bevflight/vision/fusion_model.py"),
        (t("逐轮训练", "Training curve"), "examples/zurich/fusion/training.json"),
        (t("单方向基线", "Rotation study"), "reports/deploy/accuracy.json"),
        (t("较宽的模型", "Wider model"), "reports/fusion/ema/portable.json"),
    )


def temporal(a: Article):
    t = a.t
    study = load("fusion/transfer")
    ss = study["rows"]
    if set(ss) != {"lite", "lite-fp8fit", "portable", "large"} | {
        "portable-" + k for k in FORMATS
    }:
        raise ValueError("missing transfer profile")
    sample = load("fusion/strips/portable-fp8fit")
    x = sample["perturbed"]
    r = ss["portable-fp8fit"]["perturbed"]
    a.h3(t("把模型带到更远的街区", "Testing against longer, faster sequences"))
    a.p(
        t(
            f"接着换到 {study['tiles']} 个没有参与这些网络训练的街区。{study['clips']} 条片段共有 {study['poses']:,} 个机位。标称速度取 3、8、12、20 m/s，起始离地高度分 18–35、40–75、85–150 m 三组，长度有 5、7、9 帧。每条片段从空历史开始。原图和扰动图各有 {x['five']['cell_updates']:,} 格次，同一格被连续看到会重复计数。这批区域也做过飞行实验，结果只说明这批苏黎世样本。",
            f"Next I used {study['tiles']} tiles outside the networks' training area. The {study['clips']} clips have {study['poses']:,} poses at nominal speeds of 3, 8, 12 and 20 m/s. Launch heights span 18–35, 40–75 and 85–150 m above ground. Each 5-, 7- or 9-frame clip starts with an empty history. Original and perturbed inputs each contain {x['five']['cell_updates']:,} cell updates, including revisits. These areas also appear in flight experiments. The evidence concerns this sample of Zürich.",
        )
    )
    table = []
    for label, k in [
        ("Lite", "lite"),
        ("Lite + Fusion · FP8 fit", "lite-fp8fit"),
        ("Large", "large"),
        ("Portable · 4×", "portable"),
        *(("1× + Fusion · " + v, "portable-" + p) for p, v in FORMATS.items()),
    ]:
        clean, noise = (ss[k][j] for j in ("clean", "perturbed"))
        table.append(
            [
                label,
                f"{clean['miou']:.2%}",
                f"{noise['one']:.2%}",
                f"{noise['miou']:.2%}",
                f"{noise['mae_m']:.3f}",
                f"{noise['image_miou']:.2%}",
                f"{noise['image_absrel']:.4f}",
            ]
        )
    a.table(
        t(
            "除第二列外均用扰动图 · BEV 列为 mIoU，顶高误差用 m",
            "Perturbed inputs except column two · BEV mIoU and top error in m",
        ),
        t(
            ["版本", "原图五帧", "单帧", "五帧", "顶高 MAE", "图像 mIoU", "AbsRel"],
            ["Profile", "Clean ×5", "×1", "×5", "Top MAE", "Image mIoU", "AbsRel"],
        ),
        table,
    )
    lo, hi = r["temporal"]["tile_resampling_pp"]
    a.p(
        t(
            f"以五相机 FP8 fit 为例，加扰动后，多帧让顶高 MAE 从 {x['one']['mae_m']:.3f} m 变成 {x['five']['mae_m']:.3f} m，分割变化 {r['temporal']['delta_pp']:+.2f} 个百分点。按街区成对重采样 4,096 次，分割差值的中间 95% 范围为 [{lo:+.2f}, {hi:+.2f}] 个百分点。这个范围保留了同一街区内的相关性。它没有覆盖换城市、换传感器的风险。",
            f"For the five-camera FP8 fit profile under perturbations, multi-frame fusion moved top MAE from {x['one']['mae_m']:.3f} to {x['five']['mae_m']:.3f} m and changed BEV mIoU by {r['temporal']['delta_pp']:+.2f} points. The central 95% of 4,096 paired tile resamples spans [{lo:+.2f}, {hi:+.2f}] points. Grouping keeps observations within a tile together. The interval does not cover changing city or sensor.",
        )
    )
    scores = x["five"]["iou"]
    a.p(
        t(
            f"同一行的分地物 IoU 中，水面 {scores['WATER']:.1%}，道路 {scores['ROAD']:.1%}，场地 {scores['FIELD']:.1%}。从空中看，一段被树冠挡住的窄路和一块普通草坪很难给出可靠名称，参考标注也有漏项。任务用到哪一类，就得看那一类的证据。把六个数平均以后看不出这点。",
            f"On this row water scored {scores['WATER']:.1%} IoU, roads {scores['ROAD']:.1%} and fields {scores['FIELD']:.1%}. A narrow lane under trees or a patch of grass is hard to label from the air, and the reference also has gaps. A flight that depends on one class needs evidence about that class. An average hides that distinction.",
        )
    )
    a.links(
        (
            t("分速度、高度和距离查看", "Slice by speed, height and range"),
            "web/runtime.html?lang=" + a.lang + "#frames",
        ),
        (t("逐版本对照", "Transfer study"), "reports/fusion/transfer.json"),
        (t("分组混淆矩阵", "Confusion by slice"), "reports/fusion/strips/portable-fp8fit.json"),
    )


def storage(a: Article):
    t = a.t
    d = load("deploy/runtime")
    rec = d["cases"]
    opt = rec["portable-fp8fit-r1-fusion"]
    logs = {k: load("fusion/flights/" + k) for k in FORMATS}
    strips = load("fusion/transfer")["rows"]
    q = logs["fp8fit"]
    full = q["full"]
    if (
        any(len(v["rows"]) != 123 or set(v["rows"]) != set(q["rows"]) for v in logs.values())
        or q["identity"]["total_bytes"] != opt["bytes"]
    ):
        raise ValueError("incomplete deployment run")
    if len({v["identity"]["tasks_sha"] for v in logs.values()}) != 1:
        raise ValueError("different deployment routes")
    a.h3(
        t("权重有多小，实际运行要多大内存？", "How small are the files, and what runs in memory?")
    )
    a.p(
        t(
            f"五相机、单方向和 Fusion 24 一起部署，四份 FP8 fit ONNX 文件共 {opt['bytes']:,} 字节，{opt['fitted']:,} 个可训练参数。文件大小不包含地图、渲染器、推理库或临时张量。用它重新闭环跑 96 个正例，按各自任务要求通过 {full['positive']} 个。其余 27 条包括 15 个拒绝或停止对照和 12 条关掉沿河规则的消融，不计入正例。",
            f"The five-camera, single-pass Fusion 24 stack has {opt['fitted']:,} fitted parameters. Its four FP8 fit ONNX files total {opt['bytes']:,} bytes, excluding maps, renderer, inference library and temporary tensors. In a new closed-loop run it passed {full['positive']} of 96 positive missions under their respective criteria. The other 27 runs comprise 15 stop or rejection controls and 12 flights without a river preference. They do not enter the positive count.",
        )
    )
    results = []
    for k, label in FORMATS.items():
        row = rec["portable-" + k + "-r1-fusion"]
        panel = logs[k]["full"]
        condition = panel["routes"]["by_type"]
        controls = sum(condition[x]["passed"] for x in ("enclosed", "absent"))
        if not (
            panel["total"] == 96
            and sum(condition[x]["total"] for x in ("enclosed", "absent")) == 15
            and all(v["safe"] for v in logs[k]["rows"].values())
        ):
            raise ValueError("unexpected conditions on flight comparison")
        if logs[k]["identity"]["total_bytes"] != row["bytes"]:
            raise ValueError("timed a different set of files")
        noise = strips["portable-" + k]["perturbed"]
        results.append(
            [
                label,
                f"{row['bytes'] / 2**20:.3f}",
                f"{noise['relative_to_fp32']['delta_pp']:+.3f}",
                f"{row['sensor_ms']:.1f}",
                f"{row['p95_ms']:.1f}",
                f"{row['peak_rss_kib'] / 1024:,.0f}",
                f"{panel['positive']}/{panel['total']}",
                f"{controls}/15",
            ]
        )
    a.table(
        t(
            "同一结构 · ONNX 单线程，复用投影并启用原生纹理统计",
            "Matched architecture · single-threaded ONNX, shared projection and native texture statistics",
        ),
        t(
            ["权重", "MiB", "Δ mIoU¹", "P50 ms", "P95 ms", "RSS MiB", "完成", "对照"],
            ["Weights", "MiB", "Δ mIoU¹", "P50 ms", "P95 ms", "RSS MiB", "Passed", "Controls"],
        ),
        results,
    )
    a.p(
        t(
            "¹ 差值是上一表的扰动五帧 BEV 与同结构 FP32 之差，单位为百分点。耗时另用 75 个固定机位，包括仿真渲染和测距。四种格式按相同任务、起步条件和随机种子各飞 123 次。最后两列给出 96 条正例和 15 条应停对照，余下 12 条关闭走廊规则的对照单列。闭环用普通投影，测时版复用中间结果，两条路径另做逐字节检查。",
            "¹ Differences in points use the perturbed five-frame BEV results above against the same FP32 architecture. Timing uses a separate 75-pose run including rendering and ranging. All four formats flew 123 matched cases with the same launches and seeds. The last two columns count 96 positives and 15 stop controls. Twelve corridor ablations are listed separately. Flights used ordinary projection. The timed implementation reuses intermediates and has a separate byte-for-byte check.",
        ),
        "footnote",
    )
    precision_effects(a, logs)
    metal = load("deploy/metal-capabilities")["results"]
    if any(metal[k]["accepted"] for k in ("float8_e4m3fn", "float8_e5m2")):
        raise ValueError("revise precision note")
    probe = load("deploy/fusion-kernels-coreml")["packs"]["portable-fp8fit-r1"]
    kernels = probe["coreml_kernels"]
    cpu = probe["calls"].get("CPUExecutionProvider", 0)
    a.p(
        t(
            f"我在 M4 上实际试过 E4M3FN 和 E5M2 卷积，当前 PyTorch 的 MPS 后端都拒绝了。这里的 FP8 只压缩部分卷积权重。加载图里显式转回 FP32 并乘每个输出通道的尺度，fit 版会搜索重建误差较低的尺度。请求 Core ML 的 FP8 fit 三帧探针里，运行时记录到 {kernels} 次 Core ML 内核调用、{cpu} 次 CPU 调用。表里的时间采用 CPU 执行器。不能从文件名推断原生 FP8 吞吐量，文件减小也未必让进程内存同比减小。",
            f"On this M4 the PyTorch MPS backend rejected both E4M3FN and E5M2 convolutions. FP8 here compresses selected convolution weights. The graph casts them to FP32 and applies an output-channel scale. The fit variant searches for a scale with less reconstruction error. In a three-frame FP8 fit probe requesting Core ML, the runtime recorded {kernels} Core ML kernel calls and {cpu} CPU calls. The table uses the CPU provider. File precision alone cannot establish native FP8 throughput or predict process memory savings.",
        ),
        "note",
    )
    a.links(
        (t("计算预算筛选器", "Explore compute budgets"), "web/runtime.html?lang=" + a.lang),
        (t("ONNX 飞行记录", "ONNX mission logs"), "reports/fusion/flights/fp8fit.json"),
        (t("硬件精度探针", "Device probe"), "reports/deploy/metal-capabilities.json"),
        (t("执行器记录", "Kernel providers"), "reports/deploy/fusion-kernels-coreml.json"),
    )


def cost(a: Article):
    t = a.t
    scan = load("deploy/scan-reuse")["summary"]
    s = load("search-timing")
    mem = load("search-memory")
    a.h3(t("哪些计算可以少做？", "Which computations can we remove?"))
    q = scan["fp8fit"]
    if len(scan) != 4 or not all(v["frames"] == 50 and v["identical"] for v in scan.values()):
        raise ValueError("unmatched scan optimization")
    a.p(
        t(
            f"对同一帧而言，取色和聚合都需要知道哪个像素落在哪一格。我让这两步共享投影，只保存可见格的索引，把局部 5×5 采样的统计移到 C。四种精度各检查 50 帧，每一种都在本精度内对齐了输出摘要。以 FP8 fit 为例，这段代码的每帧耗时从 {q['mean_ms']['dense']:.2f} ms 变成 {q['mean_ms']['both']:.2f} ms。测试固定输入并轮换顺序，各段先取多轮中位数再平均。这里没有把渲染和搜索算进去。",
            f"Texture sampling and aggregation need the same pixel-to-cell assignment. I reused projections, kept indices for visible cells and moved the local 5×5 statistics into C. Each of four precisions used 50 frames. Every variant matched its own precision's output digests. For FP8 fit this stage went from {q['mean_ms']['dense']:.2f} to {q['mean_ms']['both']:.2f} ms per frame, averaging clip medians with rotating execution order. This measurement excludes rendering and search.",
        )
    )
    known = s["summary"]
    a.table(
        t("A* 搜索 · 同一份代价图，单位 ms", "A* on matched cost volumes · ms"),
        t(
            ["展开节点", "次数", "参考 P50", "原生 P50", "原生 P95", "总耗时比"],
            ["Expansions", "Calls", "Ref P50", "Native P50", "Native P95", "Time ratio"],
        ),
        [
            [
                label,
                str(d["calls"]),
                f"{d['reference']['p50_ms']:.2f}",
                f"{d['native']['p50_ms']:.2f}",
                f"{d['native']['p95_ms']:.2f}",
                f"{d['aggregate_speedup']:.2f}×",
            ]
            for label, k in [
                (t("全部", "All"), "all"),
                ("< 500", "under_500"),
                ("≥ 500", "500_plus"),
            ]
            if (d := known.get(k))
        ],
    )
    m = mem["summary"]
    a.p(
        t(
            f"参考版已有 C 辅助函数。我把二维代价扫描和稀疏开放集一起放到原生代码里。取 {len(s['flights'])} 趟仿真中每次搜索的输入，用两套实现交替求解，核对轨迹点、代价、展开量和无路结果。每次取 {s['repeats']} 轮中位数，总耗时比用参考版除以原生版。原生版有 {known['all']['faster']}/{known['all']['calls']} 次更快。建图、平滑和控制没有计入搜索。",
            f"The reference already uses C helpers. The new code runs planar sweeps and the sparse open set natively. I replayed every search from {len(s['flights'])} simulated flights in alternating order and checked path points, costs, expansion counts and no-path outcomes. Each call uses the median of {s['repeats']} repetitions. The ratio divides reference time by native time. Native was faster on {known['all']['faster']}/{known['all']['calls']} calls. Map updates, smoothing and control are outside these times.",
        )
    )
    a.p(
        t(
            f"我另外追踪了 {m['search_calls']} 次搜索的内存分配。代价图建好后，临时分配峰值 P95 从 {m['python_peak']['p95_bytes'] / 2**20:.2f} MiB 变到 {m['native_peak']['p95_bytes'] / 2**20:.2f} MiB。在 {m['observations']:,} 次地图快照上，远处合并格子比给所有已知格保留完整记录节约 {m['compression_saving']:.1%}。逐次还原时，要求可见掩码一致且障碍顶高不能低于压缩前。这是记录存储量的变化，规划仍要展开工作数组。",
            f"A separate allocation audit covered {m['search_calls']} searches. P95 traced peak above the prepared cost volume went from {m['python_peak']['p95_bytes'] / 2**20:.2f} to {m['native_peak']['p95_bytes'] / 2**20:.2f} MiB. Over {m['observations']:,} map snapshots, coarsening distant cells saved {m['compression_saving']:.1%} relative to a full record per known cell. Each restored snapshot kept the known mask and never reduced a recorded obstacle top. This is record storage. Planning still expands scratch arrays.",
        )
    )
    a.links(
        (t("逐次 A* 计时", "Search latencies"), "reports/search-timing.json"),
        (t("分配记录", "Allocation traces"), "reports/search-memory.json"),
        (t("投影与纹理对照", "Projection and texture study"), "reports/deploy/scan-reuse.json"),
    )


def efficiency(a: Article):
    training(a)
    temporal(a)
    storage(a)
    connected(a)
    cost(a)


def precision_effects(a, logs):
    t = a.t
    observed = []
    for fmt, name in FORMATS.items():
        log = logs[fmt]
        d = log["full"]["bends"]
        on, off = d["rules"], d["plain"]
        r = log["rows"]["bend-1-glare"]
        if not (
            on["total"] == off["total"] == 12
            and not on["unsafe"]
            and not off["unsafe"]
            and r["variant"] == "rules"
            and log["rows"]["bend-1-glare-plain"]["variant"] == "plain"
        ):
            raise ValueError("unmatched bend records")
        observed.append(
            [
                name,
                f"{on['passed']}/12",
                f"{off['passed']}/12",
                f"{on['mean_share']:.1%}",
                f"{off['mean_share']:.1%}",
                f"{r['within_20m_water']:.1%}",
                str(r["replans"]),
            ]
        )
    a.table(
        t(
            "只关掉沿河偏好，保留建筑代价与硬约束",
            "Removing the river preference while keeping building costs and hard constraints",
        ),
        t(
            [
                "格式",
                "开 · 通过",
                "关 · 通过",
                "开 · 贴合",
                "关 · 贴合",
                "首弯强光 · 开",
                "该趟重规划",
            ],
            [
                "Format",
                "On · pass",
                "Off · pass",
                "On · share",
                "Off · share",
                "Bend 1 glare · on",
                "Replans there",
            ],
        ),
        observed,
    )
    case = logs["fp8fit"]["rows"]["bend-1-glare"]
    if case["status"] != "arrived" or case["within_20m_water"] >= 0.8:
        raise ValueError("revisit difficult example")
    a.p(
        t(
            f"以 FP8 fit 的第一处河弯为例。偏航起步并加入曝光与噪声扰动后，飞机飞了 {case['distance_m']:.0f} m，在终点 {case['goal_error_m']:.2f} m 内停稳。距离参考水体 20 m 以内的航程却只有 {case['within_20m_water']:.1%}，低于要求的 80%。而在这一小组里，关掉偏好后的平均贴合率反倒更高。沿河代价使用的是预测水体，误判同样能吸引路径。判分用的是参考水体。仅凭到达数或整幅图的 mIoU 都看不出这个问题。",
            f"On the first bend, FP8 fit flew {case['distance_m']:.0f} m from an offset heading under exposure and noise changes. It settled within {case['goal_error_m']:.2f} m of the goal. Only {case['within_20m_water']:.1%} of the distance lay within 20 m of reference water, below the required 80%. In this small set the mean share was higher with the preference switched off. The planner discounts predicted water, so false positives can attract a path. The score uses reference water. Arrival counts and global mIoU alone miss this distinction.",
        )
    )
    if (
        logs["fp8fit"]["full"]["bends"]["rules"]["mean_share"]
        >= logs["fp8fit"]["full"]["bends"]["plain"]["mean_share"]
    ):
        raise ValueError("revisit ablation sign")
    a.links(
        *[
            (label + " · 123", "reports/fusion/flights/" + k + ".json")
            for k, label in FORMATS.items()
        ]
    )


def capped():
    results = {}
    for fmt in FORMATS:
        archive = load("fusion/capped/" + fmt + "/paired")
        s = archive["summary"]
        diff = s["paired"]
        base, linked = s["standard"], s["guided"]
        if (
            len(archive["rows"]) != 150
            or diff["extra"] != 27
            or diff["effect"]["within_20m_water"]["n"] != 24
            or diff["effect"]["comfort_rms"]["n"] != 27
            or diff["shared"] != 96
            or max(base["max_mps"], linked["max_mps"]) > 9.000001
            or base["completed"] + len(diff["gained"]) - len(diff["lost"]) != linked["completed"]
            or max(
                base["velocity_jump"],
                linked["velocity_jump"],
                base["accel_jump"],
                linked["accel_jump"],
            )
            > 0.0001
        ):
            raise ValueError("paired follow audit incomplete")
        results[fmt] = archive
    return results


def capped_rows(logs):
    rows = []
    for fmt, label in FORMATS.items():
        s = logs[fmt]["summary"]
        a, b = s["standard"], s["guided"]
        d = s["paired"]
        support = d["effect"]["within_20m_water"]
        rows.append(
            [
                label,
                str(len(d["original_over"])),
                f"{a['completed']}/96",
                f"{b['completed']}/96",
                f"{b['controls']}/15",
                f"{b['max_mps']:.3f}",
                f"{support['before']:.1%} → {support['after']:.1%}",
            ]
        )
    return rows


def connected(a):
    t = a.t
    logs = capped()
    entry = logs["fp8fit"]
    cloud = entry["rows"]
    first, after = cloud["bend-1-glare"], cloud["bend-1-glare-guided"]
    pair = entry["summary"]["paired"]
    impact = pair["effect"]
    a.h3(
        t(
            "两条都能到终点的线，哪一条真正沿河？",
            "Both reach the goal. Which one follows the river?",
        )
    )
    a.p(
        t(
            "上表有一个容易误读的地方。关掉沿河规则，有时平均贴合率反而更高。逐格计价能让眼前的一片水变便宜，却没有告诉飞机哪一段水会继续通往终点。强光下从侧面进入河弯，沿岸的一条街恰好也能很快抵达。用更高精度的权重重算，并没有解决这个选择。",
            "Mean coverage sometimes improved when the follow rule was removed. Pricing each square makes nearby water cheap. It tells the aircraft little about which branch continues toward the destination. On this bend a nearby street leads to a fast arrival. Higher weight precision alone did not resolve the choice.",
        )
    )
    a.p(
        t(
            "我在已有观测上多做一次二维搜索。先用 10 m 范围内的水体支持度连一条低代价路线，未观测段保留中性估计。线外 5 m 以内不收横向偏离代价，再向外才逐渐加价。三维 A* 可以离开这条线绕过树和桥。接近实体和禁飞区时仍用原来的检查。这一组没有读外部航片，也没加感知网络。",
            "I added a 2-D search over accumulated observations. It links support for water within a 10 m neighbourhood and keeps a neutral forecast over unknown space. The guide adds no lateral charge within 5 m of its centreline. Further out the charge rises gradually. The 3-D A* can leave the guide to avoid trees and bridges. Obstacle and no-fly checks are unchanged. These flights used no prior aerial image or extra network.",
        )
    )
    a.p(
        t(
            "这里又做了两项分开的核对。先给四个版本都加上 9 m/s 水平上限，用共享投影与加速纹理代码各跑 123 趟。再只切换走廊连通性，重飞 24 趟沿河任务和 3 趟兼有沿河偏好的楼顶禁飞任务。其余 96 条记录由两列共用。表里的超速是最初任务额外的 9 m/s 检查，和机体极限分开列。贴合率是距水体 20 m 内的航程占比，只对以此判分的 24 趟沿河任务取平均。",
            "First I reran all 123 launches per format with a 9 m/s horizontal cap, shared projections and faster texture extraction. I then switched on the guide for 24 river cases and three roof restrictions with a secondary river preference. The other 96 records are shared. The original exceedance count uses the extra mission threshold of 9 m/s on positive launches. Each adherence column averages 24 fractions of travel within 20 m of reference water.",
        )
    )
    a.table(
        t(
            "同一限速下逐格计价与连通引导的差别，峰值单位为 m/s",
            "Same ceiling with and without the guide. Peak speed in m/s",
        ),
        t(
            ["权重", "原超速", "逐格", "连通", "对照", "连通峰值", "贴合率变化"],
            ["Weights", "Over 9", "Cells", "Linked", "Controls", "Peak", "Adherence"],
        ),
        capped_rows(logs),
    )

    def changes(k, precision=1):
        values = impact[k]
        return f"{values['before']:.{precision}f} → {values['after']:.{precision}f}"

    a.p(
        t(
            f"FP8 fit 在 27 对任务中新增通过 {len(pair['gained'])} 趟，同时失去 {len(pair['lost'])} 趟。平均重规划次数 {changes('replans')}，平均耗时 {changes('time_s')} 秒，舒适代价 {changes('comfort_rms', 3)}。沿河是一项有代价的要求，即使可以直接抵达，也得给绕行留出时间。",
            f"Of the 27 FP8 fit pairs, {len(pair['gained'])} newly passed and {len(pair['lost'])} lost a pass. Mean replans changed from {changes('replans')}, time from {changes('time_s')} s and comfort cost from {changes('comfort_rms', 3)}. Following a bend can require extra travel even when a direct route is open.",
        )
    )
    a.p(
        t(
            f"回看已知的第一处强光河弯，两次都停在目标点附近。仅把沿河的连接方式改掉，10 m 内的航程从 {first['within_10m_corridor']:.1%} 升到 {after['within_10m_corridor']:.1%}。累计偏航从 {first['yaw_travel_deg']:.0f}° 降到 {after['yaw_travel_deg']:.0f}°，但单次偏航角速度峰值从 {first['yaw_rate_peak_dps']:.1f} 升至 {after['yaw_rate_peak_dps']:.1f}°/s。交互页可切换 0、10、20、40 m 范围。它们只影响飞完后的显示，任务判定一直用 20 m。这是出错后的复测，不能当成新街区上的盲测。",
            f"On the original glare failure both flights came to rest near the goal. Changing the guide raised travel within 10 m of the water from {first['within_10m_corridor']:.1%} to {after['within_10m_corridor']:.1%}. Total yaw fell from {first['yaw_travel_deg']:.0f}° to {after['yaw_travel_deg']:.0f}°, while peak yaw rate rose from {first['yaw_rate_peak_dps']:.1f} to {after['yaw_rate_peak_dps']:.1f}°/s. Try 0, 10, 20 and 40 m in the viewer. Those are post-flight overlays. The score always uses 20 m. This is a rerun after diagnosing a failure, so it cannot measure generalisation to a new district.",
        )
    )
    a.code(
        "bevflight zurich --mission examples/missions/bend-glare.json \\\n  --seed 409 --perturb --profile portable --speed-cap 9 \\\n  --deploy examples/zurich/deploy/portable-fp8fit-r1 \\\n  --fusion examples/zurich/fusion/fp8fit.onnx --fast-texture \\\n  --reuse-scan --compare guide --lang "
        + a.lang
        + " --out runs/glare"
    )
    a.links(
        (
            t("切换评分范围", "Change the scoring overlay"),
            "web/changes.html?case=glare&at=43&lang=" + a.lang,
        ),
        (
            t("从同一秒回放", "Replay from 43 s"),
            "web/demos/pair-glare.html?variant=connected&view=seen&at=43&paused&lang=" + a.lang,
        ),
        (t("核对全部记录", "Audit every pair"), "tools/strict_pack.py"),
        (t("对照原始数据", "FP8 fit data"), "reports/fusion/capped/fp8fit/paired.json"),
    )
