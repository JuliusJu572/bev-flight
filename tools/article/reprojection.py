"""Trace online decisions back to actual accepted pixels, including a negative control."""

from __future__ import annotations

from .evidence import load
from .layout import ASSETS, Article


def witness(a: Article):
    t = a.t
    records = load("paired/reprojection")["trials"]
    b = records["adaptive"]
    w = records["named"]
    if not all(r["strict"] for r in records.values()):
        raise ValueError("recheck all pixels in the online examples")
    if w["box_rays"] or b["box_rays"] != len(b["checks"]):
        raise ValueError("box support changed")
    if w["hashes"]["flight.csv"] != records["dense"]["hashes"]["flight.csv"]:
        raise ValueError("counterfactual changed")
    a.h3(t("转弯那一刻，检测框究竟起了什么作用？", "Which pixels actually caused the turn?"))
    a.p(
        t(
            "我在同一条找楼指令上换了融合头，保留完全相同的搜索画面。第 2、3、4 秒各有一个前视像素参与，第 5 秒前视和下视各有一个。五个像素都有检测框支持，来自四个不同机位。换了融合头，系统可能改选墙上的另一个点，机体坐标也跟着变。",
            "I changed the column head and replayed the building request from the same launch. The search images matched exactly. At seconds 2, 3 and 4 the front camera contributed one pixel each. At second 5 each camera contributed one. Five pixels had box support across four distinct poses. Changing the head can select another point on the same wall and change the body coordinates.",
        )
    )
    rows = []
    for key, name in (
        ("baseline", t("建筑 · 原版", "Building · original")),
        ("adaptive", t("建筑 · 自适应", "Building · adaptive")),
        ("named", t("湖面 · 启用检测", "Lake · detector on")),
        ("dense", t("湖面 · 关闭检测", "Lake · detector off")),
    ):
        v = records[key]
        rows.append(
            [
                name,
                f"{v['time']:g} s",
                str(v["votes"]),
                f"{v['box_rays']}/{len(v['checks'])}",
                " / ".join(f"{c:.2f}" for c in v["body"]),
                f"{v['mean_error']:.2f} m",
            ]
        )
    a.table(
        t(
            "两条指令的在线复跑。右为负表示目标在左边。",
            "Two online commands. A negative right component points left.",
        ),
        t(
            ["指令", "触发", "机位", "框支持", "前 / 右 / 下 (m)", "平均间距"],
            ["Request", "Trigger", "Poses", "Box support", "F / R / D (m)", "Mean distance"],
        ),
        rows,
    )
    f = w["typed_footprint"]
    if f["kind"] != 2 or f["touches_boundary"]:
        raise ValueError("verify water geometry")
    a.p(
        t(
            f"另一条指令是“看到湖面后右转 150 米，再左转 120 米”。前后 {w['n']} 对图都跑了检测，最后采用的三个像素却全来自第 8 到第 10 秒的前视语义和测距，没有框支持。把检测器关掉再飞，10 Hz 飞行状态逐字节相同。这一例说明系统能靠另一条感知路径完成任务，对 YOLO 识别湖面的能力没有提供正面证据。",
            f"“Turn right for 150 m at the lake, then left for 120 m.” The detector processed all {w['n']} image pairs. None of the three accepted pixels had a supporting box. All came from front-view semantics and ranging at seconds 8 through 10. With detection switched off, the 10 Hz state log was byte-identical. The example demonstrates how a second recognition path works. It supplies no evidence that YOLO recognized the lake.",
        )
    )
    a.p(
        t(
            f"回看原图，树间只有一小片池塘。swisstopo 的水体图层把它归为 lake。把相邻的同类格按四邻域接起来，只有 {f['cells']} 格，约 {f['area_m2']:,} m²。这里的面积来自栅格化标签。读者日常所说的“湖”可能大得多。",
            f"The frame shows a small pond between trees. The swisstopo water layer uses the class lake here. Its four-connected footprint occupies just {f['cells']} cells, roughly {f['area_m2']:,} m² after rasterization. An ordinary speaker may have a much larger lake in mind.",
        )
    )
    a.p(
        t(
            "表里最后一列是事后复核。飞完后我按记录的位姿重渲染，检查检测输入的 RGB 摘要，再用每个入选像素的首个交点量到融合点的三维距离并取平均。不同版本可能选了不同像素，这不是同一固定地标的绝对误差。比较模型性能时要用后面的同像素评测。",
            "For the last column I rendered the logged poses after landing, verified the hashes of detector inputs and measured from each selected ray’s first hit to the fused point in 3D. The column averages these distances. Selected rays can differ across versions, so the number cannot measure absolute error to a fixed landmark. The later matched-pixel experiment compares models on identical rays.",
        )
    )
    a.links(
        (
            t("定位到建筑 · 第 5 秒", "Building at 5 s"),
            f"web/onboard/adaptive.html?paused&view=seen&at=5&lang={a.lang}",
        ),
        (
            t("定位到小水面 · 第 10 秒", "Pond at 10 s"),
            f"web/onboard/lake.html?paused&view=seen&at=10&lang={a.lang}",
        ),
        (t("逐条射线", "Ray records"), "reports/paired/reprojection.json"),
        (t("离线回放和日志", "Offline replays and logs"), f"{ASSETS}/bev-flight-onboard.zip"),
    )

    camera_files(a)


def camera_files(a: Article):
    import math

    t = a.t
    source = load("paired/inputs")["examples"]
    trials = load("paired/locate")
    r = trials["trials"]
    n = sum(len(v["exposures"]) for v in source.values())
    if n != 17 or not all(v["exposures"] and v["flight"] for v in trials["same"].values()):
        raise ValueError("camera pairs or trajectory changed")
    if any(not u["strict"] or u["views"] != ["front"] for u in r.values()):
        raise ValueError("unexpected sensor participation")
    cm = 100 * math.dist(r["named"]["world"], r["typed-control"]["world"])
    a.h3(t("把两路原图和检测日志放在一起", "Match the actual camera bytes to the detector log"))
    a.p(
        t(
            f"相机窗口里的黄框、BEV 和轨迹都在检测结束后才画上去。我用保存的机位重新渲染了上面两次飞行。{n} 对原始输入的摘要都和检测进程记录的一致。走到第 5 秒，关闭辅助线，再单独打开前视的 (282, 357) 和下视的 (287, 22)。两条射线共同约束了一个表面点。网页还可以直接导出送进进程的 RGB 字节。",
            f"Boxes, the BEV and flight tracks are overlays added after detection. I rendered the two searches again from the logged poses. All {n} raw input digests matched the detector records. At 5 s, hide the overlays, then inspect front (282, 357) and down (287, 22). Both rays constrain a single visible point. You can download the exact RGB bytes sent to the detector.",
        )
    )
    a.links(
        (
            t("楼前的两路原图", "Original building views"),
            f"web/onboard/rgb-building.html?lang={a.lang}",
        ),
        (t("小水面的两路原图", "Original pond views"), f"web/onboard/rgb-pond.html?lang={a.lang}"),
        (t("逐帧摘要", "Frame digests"), "reports/paired/inputs.json"),
    )
    a.p(
        t(
            "再从同样两个起点飞五次，换上同时预测表面与水体细类的新模型。这次我直接保存了每张输入。前视和下视都在工作，这五次最终被采用的射线却只来自前视。头三行只看本次飞行的观测。后两行额外读取先前的自动巡测和州地表覆盖图。",
            "I flew from the same two starts again with a new head for surfaces and water subtypes. I saved both live images at every exposure. Only forward pixels contributed to the selected rays in these five runs. The first three rows used current-flight observations alone. The last two also used a previous autonomous survey and cantonal land cover.",
        )
    )
    title = t(
        [
            "小模型 · 稠密",
            "小模型 · 要求框",
            "Small · 要求框",
            "小模型 · 辅助混合",
            "小模型 · 辅助稠密",
        ],
        [
            "Compact · dense",
            "Compact · box required",
            "Small · box required",
            "Compact · assisted hybrid",
            "Compact · assisted dense",
        ],
    )
    rows = []
    for label, k in zip(
        title, ("compact", "boxed", "small", "named", "typed-control"), strict=True
    ):
        v = r[k]
        rows.append(
            [
                label,
                f"{v['time']:g}",
                f"{v['box_rays']} / {len(v['checks'])}",
                " / ".join(f"{i:+.2f}" for i in v["body"]),
                f"{v['mean_error']:.2f}",
            ]
        )
    a.table(
        t("仅替换感知组件，重复在线飞行", "Repeated online flights with changes to perception"),
        t(
            ["感知版本", "触发 s", "有框射线", "前 / 右 / 下 m", "间距 m"],
            ["Reader", "Trigger s", "With box", "Forward / right / down m", "Separation m"],
        ),
        rows,
    )
    a.p(
        t(
            f"最后两行有框支持的射线都是零，为什么位置差了 {cm:.1f} cm？第 3 秒有个框，按像素到框中心的距离加权后只剩 0.01477，低于 0.015 的计数门槛。混合模式仍用这份连续的权重参与融合。微小的位置差没有改变这条指令的触发时刻或后续轨迹。两种感知输入要分别记录，才能查清这一点。",
            f"Why did the last two fixes differ by {cm:.1f} cm when neither counted a supporting box? At 3 s a box had weight 0.01477 after accounting for the pixel position. That falls below the 0.015 counting threshold. Hybrid mode still used the continuous weight in fusion. The small shift left trigger time and subsequent flight unchanged. Recording both inputs makes that distinction testable.",
        )
    )
    a.code(
        "bevflight locate --mode dense --save-rgb --tables-only --out runs/eyes\npython tools/check_landmark.py runs/eyes --pixels"
    )
    a.links(
        (
            t("两种检测模式如何重飞", "Run both detection modes"),
            t("ONBOARD.zh-CN.md", "ONBOARD.md"),
        ),
        (t("五次飞行的对照记录", "Five paired flight records"), "reports/paired/locate.json"),
        (t("逐字节核验代码", "Byte-level verifier"), "tools/check_ports.py"),
    )
