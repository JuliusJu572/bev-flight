"""Compare temporal prediction quality separately from packing and execution."""

from __future__ import annotations

import json

from article.efficiency import FORMATS
from article.evidence import load
from article.layout import ROOT

from .layout import Book, h, metrics, note, p, read, source, table


def temporal(b: Book):
    t = b.t
    study = load("fusion/transfer")
    cfg = json.loads((ROOT / "examples/zurich/fusion/training.json").read_text())
    fits = load("fusion/compact/portable")
    baseline = load("deploy/accuracy")
    original = baseline["rows"]
    if fits["inputs_sha256"] != baseline["inputs_sha256"] or fits["poses"] != 100:
        raise ValueError("unmatched orientation study")
    reference = original["portable-fp32"]["perturbed"]["bev"]
    one = original["portable-fp32-r1"]["perturbed"]["bev"]
    combined = fits["perturbed"]["five"]["miou"]
    scores = study["rows"]
    candidate = scores["portable-fp8fit"]["perturbed"]
    sample = load("fusion/strips/portable-fp8fit")["perturbed"]
    roll = sample["five"]["iou"]
    lower, upper = candidate["temporal"]["tile_resampling_pp"]
    results = []
    for label, k in [
        ("Lite", "lite"),
        ("Lite + Fusion FP8 fit", "lite-fp8fit"),
        ("Large", "large"),
        ("Portable ×4", "portable"),
        *(("×1 + Fusion " + fmt, "portable-" + key) for key, fmt in FORMATS.items()),
    ]:
        clean, loss = (scores[k][j] for j in ("clean", "perturbed"))
        results.append(
            [
                label,
                f"{clean['miou']:.2%}",
                f"{loss['one']:.2%}",
                f"{loss['miou']:.2%}",
                f"{loss['mae_m']:.3f}",
                f"{loss['image_miou']:.2%}",
                f"{loss['image_absrel']:.3f}",
            ]
        )
    b.page(
        t("五帧，能多看清多少", "What do five frames recover?"),
        t("时序融合  /  跨街区感知", "Temporal fusion  /  Held-out tiles"),
        t(
            f"我用 {study['tiles']} 个训练之外的街区，生成 {study['clips']} 段短航迹和 {study['poses']:,} 个机位。速度从 3 到 20 m/s，起飞离地高度分 18–35、40–75、85–150 m 三档。每段 5、7 或 9 帧，历史从空开始。",
            f"{study['clips']} clips contain {study['poses']:,} poses on {study['tiles']} tiles outside training. Speeds range from 3 to 20 m/s, starting heights from 18–35, 40–75 or 85–150 m above ground. Each 5-, 7- or 9-frame clip starts with empty memory.",
        ),
        metrics(
            (
                f"{candidate['temporal']['delta_pp']:+.2f}",
                t("扰动 BEV mIoU 增幅，百分点", "BEV gain, percentage points"),
            ),
            (
                f"{sample['one']['mae_m']:.3f} → {sample['five']['mae_m']:.3f}",
                t("顶高平均绝对误差，米", "Mean absolute top error, m"),
            ),
            (f"{sample['five']['cell_updates']:,}", t("FP8 fit 可见格次", "FP8 fit cell updates")),
        ),
        table(
            t(
                "上方为五相机 FP8 fit  ·  下表除原图列外均加扰动  ·  顶高误差单位为米",
                "Above, five-camera FP8 fit  ·  Perturbed except Clean  ·  Top error in metres",
            ),
            t(
                ["模型", "原图五帧", "单帧", "五帧", "顶高", "图像¹", "AbsRel"],
                ["Profile", "Clean ×5", "×1", "×5", "Top", "Image¹", "AbsRel"],
            ),
            results,
            css="dense",
            focus=7,
        ),
        p(
            t(
                f"¹ 前三列是 BEV 的六类 mIoU。最后两列是图像分割 mIoU 和深度相对绝对误差。五相机 FP8 fit 的水面 IoU 为 {roll['WATER']:.1%}，道路仅 {roll['ROAD']:.1%}，场地 {roll['FIELD']:.1%}。航拍中一条树荫下的小路远比大片水面难辨。",
                f"¹ First three columns are six-class BEV mIoU. Final columns report image mIoU and depth AbsRel. For five-camera FP8 fit, water IoU is {roll['WATER']:.1%}, road {roll['ROAD']:.1%} and field {roll['FIELD']:.1%}. A shaded lane is much harder to recognise than open water.",
            )
        ),
        h(t("单方向推理如何补回损失", "Can a single pass recover the loss?")),
        p(
            t(
                f"另一组 100 个相同机位的扰动测试里，Portable 把四个方向转回再平均，得 {reference:.2%}。只算一个方向降到 {one:.2%}。加入 {cfg['parameters']:,} 参数的门控融合头，读对齐纹理、概率和周围高差，回升至 {combined:.2%}。头部训练用了 {cfg['fit_views']:,} 个机位，验证用了另 {cfg['dev_views']:,} 个，训练 {cfg['epochs']} 轮，选第 {cfg['selected']} 轮。",
                f"In a separate 100-pose perturbation test, averaging four grid orientations scored {reference:.2%}. Keeping one scored {one:.2%}. A {cfg['parameters']:,}-parameter gated head using aligned textures, probabilities and relief reached {combined:.2%}. With {cfg['fit_views']:,} training and {cfg['dev_views']:,} validation poses, epoch {cfg['selected']} of {cfg['epochs']} was selected.",
            )
        ),
        note(
            t("不要把格次当成独立样本", "Cells are correlated"),
            t(
                f"同一格可以反复出现。按街区成对重采样 4,096 次，五相机 FP8 fit 的五帧增幅中间 95% 为 [{lower:+.2f}, {upper:+.2f}] 个百分点。这个范围没有包含换城市或换传感器的影响。",
                f"Across 4,096 paired tile resamples, the central 95% of five-frame gains for five-camera FP8 fit spans [{lower:+.2f}, {upper:+.2f}] points. This excludes changes of city or sensor.",
            ),
        ),
        read(
            (t("跨区表", "Transfer"), source("reports/fusion/transfer.json")),
            (t("训练曲线", "Learning curve"), source("examples/zurich/fusion/training.json")),
            (t("模型对比", "Compare models"), b.site("runtime.html")),
        ),
    )


def versions(b: Book):
    t = b.t
    rt = load("deploy/runtime")
    hardware = rt["machine"]
    stats = load("search-timing")["summary"]["all"]
    mem = load("search-memory")["summary"]
    comp = load("deploy/scan-reuse")["summary"]["fp8fit"]
    rows = []
    for mode, name in FORMATS.items():
        tag = "portable-" + mode
        q = rt["cases"][tag + "-r1-fusion"]
        result = load("fusion/flights/" + mode)["full"]
        if (
            q["bytes"] != load("fusion/flights/" + mode)["identity"]["total_bytes"]
            or result["total"] != 96
        ):
            raise ValueError("incompatible run")
        rows.append(
            [
                name,
                f"{q['bytes'] / 2**20:.3f}",
                f"{q['sensor_ms']:.1f}",
                f"{q['p95_ms']:.1f}",
                f"{q['peak_rss_kib'] / 1024:.0f}",
                f"{result['positive']}/96",
            ]
        )
    b.page(
        t("模型变小，飞行会更快吗", "Does a smaller model fly faster?"),
        t("部署  /  传感器和搜索分开计时", "Deployment  /  Timing sensing and search"),
        t(
            f"在 {hardware['chip']}、{hardware['memory'] / 2**30:.0f} GiB 统一内存的机器上，每个配置单独启动进程，预热后在相同 75 个机位计时。下表用单线程 ONNX CPU 执行器，包含仿真渲染和测距。",
            f"On {hardware['chip']} with {hardware['memory'] / 2**30:.0f} GiB of unified memory, each configuration runs in a fresh process after warm-up on 75 shared poses. This table uses the single-threaded ONNX CPU provider. It includes rendering and ranging.",
        ),
        table(
            t("同一五相机结构 · 延迟单位为毫秒", "Same five-camera architecture · Latency in ms"),
            t(
                ["权重", "文件 MiB", "P50", "P95", "RSS MiB", "正例完成"],
                ["Weights", "File MiB", "P50", "P95", "RSS MiB", "Missions"],
            ),
            rows,
            focus=3,
        ),
        p(
            t(
                "RSS 是进程驻留内存峰值。最后一列另跑闭环任务，排除了 15 次停车或拒绝对照和 12 次去掉走廊偏好的实验。",
                "RSS is peak process resident memory. The final column uses a separate closed loop. It excludes 15 stopping or refusal controls and 12 trials without corridor guidance.",
            )
        ),
        note(
            t("这里的 FP8 表示权重存储", "FP8 means weight storage here"),
            t(
                "MPS 上两种 FP8 卷积尝试均未通过。图中选定卷积的权重按通道缩放并解码为 FP32，fit 版另外搜索缩放系数。不能据此声称获得原生 FP8 加速。",
                "Both FP8 convolution probes failed on MPS. Selected weights decode to FP32 with a per-channel scale. The fit variant searches for a better scale. These measurements cannot establish native FP8 acceleration.",
            ),
        ),
        h(t("同一张代价图，重放每次 A*", "Replay A* on identical costs")),
        metrics(
            (f"{stats['calls']}", t("搜索次数", "Search calls")),
            (f"{stats['native']['p95_ms']:.2f} ms", t("原生搜索 P95", "Native search P95")),
            (
                f"{stats['aggregate_speedup']:.2f}×",
                t("参考与原生总耗时比", "Reference / native time"),
            ),
        ),
        p(
            t(
                f"比较两条实现的路径、总代价、展开量和无路结果。{stats['faster']} 次原生版更快。另一次内存测试里，搜索临时分配的 P95 峰值从 {mem['python_peak']['p95_bytes'] / 2**20:.2f} MiB 变为 {mem['native_peak']['p95_bytes'] / 2**20:.2f} MiB。远处合并地图格节省了 {mem['compression_saving']:.1%} 的记录空间。",
                f"Paths, costs, expansions and no-path outcomes were checked. Native won {stats['faster']} calls. In a separate allocation test, p95 scratch space changed from {mem['python_peak']['p95_bytes'] / 2**20:.2f} MiB to {mem['native_peak']['p95_bytes'] / 2**20:.2f} MiB. Merging distant records saved {mem['compression_saving']:.1%} in map storage.",
            )
        ),
        p(
            t(
                f"在 50 帧 FP8 fit 输入上，共享投影并改用原生纹理统计，局部计算从 {comp['mean_ms']['dense']:.2f} 降到 {comp['mean_ms']['both']:.2f} ms/帧。输出摘要逐帧一致。",
                f"Over 50 FP8 fit frames, reusing projections and native texture statistics changed this stage from {comp['mean_ms']['dense']:.2f} to {comp['mean_ms']['both']:.2f} ms/frame with matching digests.",
            )
        ),
        read(
            (t("完整设备矩阵", "All providers"), b.site("runtime.html")),
            (t("搜索记录", "Search traces"), source("reports/search-timing.json")),
            (
                t("执行器探针", "Provider probes"),
                source("reports/deploy/fusion-kernels-coreml.json"),
            ),
        ),
    )


def run(b: Book):
    from article.layout import REPO, REV

    t = b.t
    b.page(
        t("复现一趟飞行", "Reproduce a flight"),
        t("使用  /  从原始图像到轨迹", "Practice  /  From pixels to flight"),
        t(
            "先下载本地运行包并解压，进入 bev-flight-0.2.0。无需装训练框架就能复核双相机记录。运行仿真需要 Python 3.10 以上和 OpenGL 上下文。",
            "Download the local package, unzip it and enter bev-flight-0.2.0. Recompute the camera example with Python alone. Simulation needs Python 3.10 or newer and an OpenGL context.",
        ),
        h(t("离线复算建筑与小水面的坐标", "Recompute the building and pond fixes")),
        "<pre>python3 tools/check_landmark.py examples/onboard/building --pixels\npython3 tools/check_landmark.py examples/onboard/pond --pixels</pre>",
        h(t("从两个实时渲染的视角开始", "Start from two live rendered views")),
        "<pre>python3 -m venv .venv\n. .venv/bin/activate\npython -m pip install -e '.[city]' ./accelerators/rays\nbevflight locate --mode dense --registration temporal --save-rgb --out runs/fix</pre>",
        p(
            t(
                "上面用随包 ONNX 模型，默认不读巡测先验，不启动 YOLO。打开生成的 cameras.html 可核对双路图像、射线和坐标。要做开词表实验，按机载说明单独准备检测权重，再启用 pair 或 hybrid。",
                "This uses the bundled ONNX heads, without a prior or detector. Open cameras.html for images, rays and coordinates. For open-vocabulary tests, obtain detector weights separately and select pair or hybrid as documented.",
            )
        ),
        h(t("沿路飞，比较两条曲线", "Compare two trajectories on a road")),
        "<pre>bevflight course --case review/road-24 --map-root examples/east &#92;\n  --method link --compare passage --lang "
        + b.lang
        + " --out runs/road</pre>",
        note(
            t("仿真、署名与使用范围", "Simulation, credits and terms"),
            t(
                "本项目用于仿真研究。原创部分按自定义非商业源码可用许可发布，禁止军事用途和为 Claude 训练。分发或提供网络服务时须按相同许可提供相应源码。第三方材料及既有 MIT 授权分别适用。测绘与航片 ©swisstopo，部分地类来自 GIS-ZH, Kanton Zürich。",
                "Simulation only. Original work is under a noncommercial source-available license prohibiting military use and training Claude. Distribution or network service requires corresponding source on the same terms. Third-party terms and previous MIT grants remain in force. Maps and imagery ©swisstopo. Additional land cover from GIS-ZH, Kanton Zürich.",
            ),
        ),
        read(
            (
                t("本地运行包", "Local package"),
                f"{REPO}/releases/download/{REV}/bev-flight-0.2.0-local.zip",
            ),
            (t("机载说明", "Onboard guide"), source(t("ONBOARD.zh-CN.md", "ONBOARD.md"))),
            (t("交互图集", "Interactive"), b.web),
            (t("许可", "License"), source(t("LICENSES/zh-CN.md", "LICENSE"))),
        ),
    )
