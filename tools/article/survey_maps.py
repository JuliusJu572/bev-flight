"""Compare autonomous survey posteriors on identical 5 m cells."""

from __future__ import annotations

from .evidence import load
from .layout import Article


def scores(d, t):
    a, b = d["review"]["models"], d["transfer"]["models"]
    for model, label in (
        ("patrol", t("巡测图像和测距", "Survey RGB and range")),
        ("canton", t("仅州地表覆盖", "Canton fractions alone")),
        ("joint", t("两者联合", "Joint model")),
        ("context", t("加水体专用头", "With water specialist")),
        ("extend", t("继续训练", "Longer fit")),
        ("distil", t("同尺寸，Large 蒸馏", "Same size, distilled from Large")),
        ("patch", t("增加小图块", "Extra image patches")),
        ("patch-distil", t("小图块与蒸馏", "Patches and distillation")),
        ("small", "DA V2 · Small"),
        ("base", "DA V2 · Base"),
        ("large", "DA V2 · Large"),
    ):
        r = a[model]["clean"]
        m = b[model]
        yield (
            label,
            f"{r['miou']:.2%}",
            *[f"{m[k]['miou']:.2%}" for k in ("clean", "dim", "bright")],
            f"{m['clean']['iou'][-1]:.2%}",
            f"{m['clean']['ece']:.2%}",
        )


def chapter(a: Article):
    t = a.t
    d = load("coverage/survey-digest")
    old, new = d["review"], d["transfer"]
    if set(old["tiles"]) & set(new["tiles"]) or (len(old["tiles"]), len(new["tiles"])) != (55, 24):
        raise ValueError("geographic separation changed")
    a.h3(t("加大模型前，先算清哪些地块真正见过", "Which cells did the aircraft actually see?"))
    a.p(
        t(
            f"我又划了三片各 4 km × 2 km 的区域。每块一平方公里，飞机在接任务前先飞六条测线。向下拍的画面按位姿和测距拼到一起，再给每格估计类别。新区域的 {new['possible']:,} 个格子里有 {new['observed']:,} 个拿到了观测，覆盖 {new['observed'] / new['possible']:.2%}。评分时，所有模型只能在同一批有观测的格子上作答。飞行时，空白格不能给目标投票。",
            f"I added three rectangles, each 4 km by 2 km. The aircraft first flies six strips per square kilometre. Pose and range align the downward images into a survey mosaic. Models then estimate a class distribution per cell. Of {new['possible']:,} cells in these new areas, {new['observed']:,} had observations ({new['observed'] / new['possible']:.2%}). All models answer on the same observed cells. Blank cells cannot vote for a target in flight.",
        )
    )
    a.p(
        t(
            "巡测分支有 28 个影像特征和 9 个测高与可见性特征。联合版再接入苏黎世州公开图层的 7 种地表覆盖比例，包括街道、流水、静水和水池。州数据和评分地图可能使用部分相同的来源，采集年份也不一定一致。所有使用该图层的结果都标作外部资料辅助。这里比较的是巡测之后生成的地图，YOLO 的输入仍然只有前视和下视相机。",
            "The survey branch uses 28 image features and 9 height and visibility features. The joint model adds seven public cantonal land-cover fractions, including roads, running water, standing water and basins. The two geographic inventories can share sources and differ in date. Every use of this layer counts as external assistance. These models process an earlier survey. YOLO still receives only the forward and downward camera images.",
        )
    )
    a.p(
        t(
            "训练用 16 个街区，另外 3 个选轮次、校准概率。旧的 55 块已经帮我发现过问题。新 24 块在这批预测前固定了区域、模型和任务。暗图的亮度增益在 0.68 到 0.87 之间，亮图在 1.16 到 1.36 之间。另加每通道偏色、标准差在 2 到 9 个灰度级之间的噪声，暗图还有轻微模糊。这些扰动加在同一次采集的图像上，训练和测试使用同类扰动。",
            "I used 16 tiles to fit the heads and three to select epochs and calibrate probabilities. The earlier 55 tiles already informed development. I fixed the new 24 tiles, models and requests before this comparison. Gain ranges from 0.68 to 0.87 for dim exposures and 1.16 to 1.36 for bright ones. I add a channel cast and noise with a standard deviation of 2 to 9 intensity levels, plus slight blur for dim images. Training and evaluation use the same types of perturbation on the captured mosaics.",
        )
    )
    a.table(
        t(
            "六类 mIoU。后三列中的运动场 IoU 与校准误差取自新区域原图。",
            "Six-class mIoU. Field IoU and calibration error use clean images in the new areas.",
        ),
        t(
            ["巡测模型", "旧 55", "新 24", "新 · 暗", "新 · 亮", "运动场", "校准误差 ↓"],
            ["Survey model", "Earlier 55", "New 24", "Dim", "Bright", "Field", "ECE ↓"],
        ),
        list(scores(d, t)),
    )
    a.p(
        t(
            "首行只用巡测，第二行只看州图层，后续各行都用两种来源。DA V2 的三种尺寸把巡测影像送进冻结的 Depth Anything V2，取四层特征，分块投影后再用门控残差并入地块特征。运动场是六类中最容易被草地混淆的一类。最后一列衡量最高预测概率与实际正确率的偏差。它很重要，因为规划器直接用概率计价。",
            "The first row uses the survey alone, the second only cantonal cover, and all later rows use both. The three DA V2 variants extract four levels from frozen Depth Anything V2 encoders, project features in strips and add a gated residual to the cell features. Sports fields can blend into ordinary grass. The final column is expected calibration error of the top prediction. Calibration matters because probabilities directly affect route costs.",
        ),
        "footnote",
    )

    def water(x, k):
        return x["models"][k]["clean"]["pool"]

    a.p(
        t(
            f"面积决定抽样机会时，大水面会挤掉小水池。我把一个批次的八个裁块分成三块随机位置、五块围绕目标，再把目标抽样改成先选连通区域、后选格子。轮流抽河、湖、池。水池的端到端 IoU 在旧区域从 {water(old, 'pixels'):.2%} 变成 {water(old, 'objects'):.2%}，在新区域从 {water(new, 'pixels'):.2%} 变成 {water(new, 'objects'):.2%}。把地面认成池塘也算错。这个比较只改抽样方式，两边的水体专用头都看州图层。",
            f"Sampling by area can bury small pools under large bodies of water. Each batch contains three random crops and five targeted crops, rotating among river, lake and pool. I compared sampling individual cells with choosing a connected component first and a cell second. End-to-end pool IoU changed from {water(old, 'pixels'):.2%} to {water(old, 'objects'):.2%} on the earlier tiles and from {water(new, 'pixels'):.2%} to {water(new, 'objects'):.2%} on new ones. Land mistaken for a pool counts against the score. Both specialists see the same cantonal inputs.",
        )
    )
    q = new["paired"]["distil minus extend"]
    p = new["paired"]["base minus small"]
    v = load("coverage/distil/distil-training")["model"]
    w = load("coverage/context-training")["model"]
    if (
        v["parameters"] != load("coverage/distil/extend-training")["model"]["parameters"]
        or v["teacher_size"] != "large"
    ):
        raise ValueError("unmatched student capacity")
    lo, hi = p["interval"]
    a.p(
        t(
            f"六类主干继续训练和用 Large 蒸馏的版本各有 {v['parameters']:,} 个参数，另接同一个 {w['parameters']:,} 参数水体头。两边都练 18 轮。新区域全部可见格合并后，蒸馏相对继续训练的变化是 {100 * q['pooled_change']:+.2f} 个百分点。换成 Base 相对 Small 则是 {100 * p['pooled_change']:+.2f} 个百分点。给每个街区相同权重，Base 在 {p['win']}/{p['n']} 块上领先。按街区成对重采样 5,000 次，平均差的 95% 区间为 {100 * lo:+.2f} 到 {100 * hi:+.2f} 个百分点。相邻街区仍有关联，换一座城市还要再测。",
            f"The two compact heads each have {v['parameters']:,} parameters plus the same {w['parameters']:,}-parameter water specialist. Both train for 18 epochs. On pooled new-area observations, Large distillation changes mIoU by {100 * q['pooled_change']:+.2f} percentage points relative to continued training. Base versus Small changes it by {100 * p['pooled_change']:+.2f} points. Weighting tiles equally, Base leads on {p['win']}/{p['n']}. In 5,000 paired resamples the 95% interval for the mean tile difference is {100 * lo:+.2f} to {100 * hi:+.2f} points. Adjacent tiles remain correlated. A new city still needs its own evaluation.",
        )
    )
    a.links(
        (
            t("滑动对比 24 张预测图", "Compare all 24 survey maps"),
            "web/forecast/index.html?lang=" + t("zh", "en"),
        ),
        (t("网格与配对统计", "Cell and paired estimates"), "reports/coverage/survey-digest.json"),
        (
            t("逐类混淆矩阵", "Class confusion matrices"),
            "reports/transfer24/forecasts/quality.json",
        ),
        (t("水体抽样与模型", "Water sampling and architecture"), "tools/train_shore.py"),
    )
