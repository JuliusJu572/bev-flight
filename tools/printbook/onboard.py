"""Plot the two synchronized optical images with their supporting pixels."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import zlib

from article.evidence import load
from article.layout import ROOT
from PIL import Image

from .layout import Book, cols, fig, h, metrics, note, p, read, source, table


def pair():
    folder = ROOT / "examples/onboard/building"
    data = json.loads((folder / "localization.json").read_text())
    step = data["proof"][-1]
    i = int(step["time"])
    doc = (ROOT / "docs/onboard/rgb-building.html").read_text()
    pictures = json.loads(doc.split("const encoded=", 1)[1].split(";", 1)[0])
    pixels = zlib.decompress(base64.b64decode(pictures[i]))
    if (
        hashlib.sha256(pixels).hexdigest() != data["boxes"][i]["rgb"]
        or len(pixels) != 2 * 480 * 480 * 3
        or data["external_prior"]
    ):
        raise ValueError("the figures must be the original detector inputs")
    for j, name in enumerate(["front", "down"]):
        item = next(k for k in step["observations"] if k["camera"] == name)
        f = io.BytesIO()
        stride = 480 * 480 * 3
        Image.frombytes("RGB", (480, 480), pixels[j * stride : (j + 1) * stride]).save(f, "PNG")
        raw = base64.b64encode(f.getvalue()).decode()
        x, y, r, b = item["xyxy"]
        u, v = item["pixel"]
        if not (x <= u < r and y <= v < b):
            raise ValueError("pixel lacks box support")
        art = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 480">
        <image href="data:image/png;base64,{raw}" width="480" height="480"/>
        <rect x="{x}" y="{y}" width="{r - x}" height="{b - y}" fill="none" stroke="#76eed3" stroke-width="2.5"/>
        <g transform="translate({u} {v})" fill="none">
        <circle r="11" stroke="#023740" stroke-width="7"/><circle r="11" stroke="#ffdb6e" stroke-width="3.5"/>
        <circle r="2" fill="white"/></g></svg>"""
        yield item, art


def witness(b: Book):
    t = b.t
    record = load("paired/reprojection")["trials"]
    trial = record["adaptive"]
    other = record["named"]
    images = []
    rows = []
    for (view, art), name in zip(pair(), (t("前视", "Front"), t("下视", "Down")), strict=True):
        images.append(
            fig(art, f"{name} · {view['word']} · ({view['pixel'][0]}, {view['pixel'][1]})")
        )
        rows.append([name, f"{view['optical_z']:.2f}", *[f"{v:+.2f}" for v in view["body"]]])
    rows.append([t("跨帧融合", "Fused"), "—", *[f"{v:+.2f}" for v in trial["body"]]])
    b.page(
        t("两个像素，一栋楼", "Two pixels on the same building"),
        t("机载定位  /  第 5 秒", "Onboard coordinates  /  Second 5"),
        t(
            "收到的指令没有目标坐标。第 5 秒，前视和下视同时看到一栋楼。浅绿框是 YOLO-World 的候选区域，黄圈是实际用于定位的像素。两张图在同一个机位，只能投一票。",
            "No target coordinates were supplied. At second 5 the front and down cameras see the same building. Teal boxes show YOLO-World proposals. Yellow rings mark the selected pixels. This synchronized pair contributes one pose.",
        ),
        cols(*images, css="witness"),
        table(
            t(
                "机体坐标与相机光轴深度，单位 m",
                "Body coordinates and camera-axis depth in metres",
            ),
            t(
                ["来源", "光轴深度", "前", "右", "下"],
                ["Source", "Optical Z", "Forward", "Right", "Down"],
            ),
            rows,
            focus=2,
        ),
        p(
            t(
                "图像深度结合稀疏测距，先把各自像素沿射线抬到三维，再用相机外参换到机体系。不同秒的观测通过位姿对齐在世界系中，由五米格和三维距离筛选。最终把融合点换回转向时刻的机体系。前视的光轴深度并不等于向前的距离。",
                "Depth is assisted by sparse range samples. Each ray lifts into 3D. Camera extrinsics convert it to body axes. Aircraft poses align measurements across time in world coordinates. Grid and 3D checks retain a consistent surface point. The final row uses the body frame at confirmation.",
            )
        ),
        metrics(
            (f"{trial['votes']}", t("支撑机位", "Supporting poses")),
            (f"{trial['box_rays']}", t("有框支持的射线", "Box-supported rays")),
            (f"{trial['mean_error']:.2f} m", t("与首个交点的平均间距", "Mean first-hit distance")),
        ),
        note(
            t("再看一次没有命中框的飞行", "When proposals miss"),
            t(
                f"另一趟小水面搜索中，{other['n']} 对图像都经过检测，最终被采纳的 {other['votes']} 个机位没有一条射线得到框支持。依靠图像语义和测距仍然触发了动作。这次成功不能算作 YOLO 检出。",
                f"In a second flight all {other['n']} pairs went through the detector. None of the {other['votes']} accepted poses had box support. Dense semantics and range triggered the turn. The detector received no credit.",
            ),
        ),
        read(
            (t("逐像素核算", "Check pixels"), b.site("onboard/rgb-building.html")),
            (t("机载水面", "Water example"), b.site("onboard/rgb-pond.html")),
            (t("离线复算程序", "Offline check"), source("tools/check_landmark.py")),
        ),
        css="tight",
    )


def temporal(b: Book):
    t = b.t
    rows = []
    for k, label in (
        ("geometry", t("保留原始分支", "Base features")),
        ("current", t("增加当帧语义", "Current posterior")),
        ("temporal", t("增加五帧语义", "Five posteriors")),
    ):
        r = load("paired/registration/" + k)
        d = r["quality"]
        rows.append(
            [
                label,
                f"{d['all']['main']['miou']:.2%}",
                f"{d['frames'][-1]['main']['miou']:.2%}",
                f"{d['perturbed']['main']['miou']:.2%}",
                f"{d['all']['types']:.2%}",
            ]
        )
    meta = load("paired/registration/observations")
    b.page(
        t("五米格里留下什么", "What stays in a five-metre cell?"),
        t("双相机  /  两阶段语义融合", "Two cameras  /  Two-stage fusion"),
        t(
            "一帧里看不清的岸线，下一秒可能转到下视里。两台相机先预测图像语义、深度和不确定性，再把可信的信息投到同一个世界坐标格，最多保存最近五次观测。",
            "A bank hidden in one view can appear in the next. Two cameras estimate image semantics, depth and uncertainty. The second stage projects credible evidence onto world cells and keeps up to five observations.",
        ),
        metrics(
            (f"{meta['pairs']:,}", t("同步图像对", "Image pairs")),
            (f"{r['model']['params']:,}", t("第二阶段读出参数", "Readout parameters")),
            (
                f"{meta['peak_bank_bytes'] / 1024:.0f} KiB",
                t("记录的融合缓存峰值", "Peak posterior cache"),
            ),
        ),
        h(t("让观测置信度参与决策", "Using confidence in the decision")),
        p(
            t(
                "一个格子既可能像树，也可能像建筑。飞行先用保守的占用高度判断能否通过，再把概率带入各类代价。道路或河道旁的格子即使没有被判为该类，只要概率升高，也可以降低一点绕行代价。禁飞规则单独检查。",
                "A cell can resemble a tree and a roof at the same time. A conservative occupied height screens motion first. Class probabilities then weight soft costs. Growing river or road probability can make a nearby path cheaper before it wins the label. Exclusions are checked separately.",
            )
        ),
        h(t("只开关新增的光学分支", "Isolating the extra optical branch")),
        p(
            t(
                "三组实验共用五帧几何和基础感知，模型尺寸、采样、初始化与九轮训练相同。在 16 个街区拟合，以另外 3 个街区选轮次。下表是开发集，水类一列要求同时识别水体及其子类。",
                "All variants keep five-frame geometry and the base perception stack, with the same capacity, sampling, initialization and nine epochs. Sixteen training tiles and three development tiles are disjoint. Scores below are development results. The last column requires both water and the correct subtype.",
            )
        ),
        table(
            t("六类 BEV mIoU 和三类水体平均 IoU", "Six-class BEV mIoU and three-class water IoU"),
            t(
                ["输入", "全部", "第 5 帧", "有扰动", "水类"],
                ["Inputs", "All", "Frame 5", "Perturbed", "Water types"],
            ),
            rows,
            focus=2,
        ),
        note(
            t("水体和水池是两种难度", "The hard part is the subtype"),
            t(
                "五帧略有改善，但水池端到端 IoU 为零。开发集中水池样本高度集中，且公开图层可能把工业池也算在内。把同一片水面重复拍很多次，无法替代采集更多种水池。",
                "The optical history gives a small gain. End-to-end pool IoU remains zero. The development labels concentrate on one site and can include industrial basins. Repeated views of one facility cannot substitute for variety across sites.",
            ),
            True,
        ),
        p(
            t(
                "这一页测的是识别分支。树荫下即使能辨出一片水，也不能把树冠从避障地图里擦掉。低估高度、缺测和运动目标仍然可能造成危险。",
                "This experiment changes recognition. Finding water beneath trees cannot remove the canopy from the collision map. Underestimated heights, missing returns and moving objects remain hazards.",
            )
        ),
        read(
            (
                t("训练曲线", "Training curves"),
                source("reports/paired/registration/temporal.json"),
            ),
            (t("投影实现", "Projection"), source("src/bevflight/vision/semantic_bank.py")),
        ),
    )
