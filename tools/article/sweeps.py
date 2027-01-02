"""Trace the survey flights to their effect on a second aircraft."""

from __future__ import annotations

from .evidence import load
from .layout import ASSETS, Article


def survey_table(t):
    doc = load("sweeps/comparison")
    arms = doc["results"]
    names = t(
        ["固定航点", "滚动目标", "保持直线", "保持直线", "保持直线"],
        ["Waypoints", "Rolling target", "Guarded line", "Guarded line", "Guarded line"],
    )
    rows = []
    scoring = []
    if list(arms) != ["corners", "rolling", "guard-20", "guard-12", "guard-8"]:
        raise ValueError("different mapping arms")
    for label, r in zip(names, arms.values(), strict=True):
        v = r["all"]
        stop = load("sweeps/train-stops")["2684-1248"]["corners"][10]
        if (
            v["tiles"] != 45
            or v["no_contact"] != 45
            or v["arrived"] != 44
            or v["incomplete"] != ["2684-1248"]
            or not stop["blocked"]
            or v["max_jump"] > 1e-4
            or not stop["upper"] > stop["ground"] > stop["z"]
        ):
            raise ValueError("collection outcome changed")
        speed = v["targets"][0]
        rows.append(
            [
                f"{label} · {speed:g}",
                f"{v['coverage']:.2%}",
                f"{v['replan_total']:,}",
                v["reversals"],
                f"{v['speed_reversals']:,}",
                *(f"{v['speed'][k]['within_one']:.1%}" for k in ("interior", "full")),
            ]
        )
        common = r["recognition"]["relief"]["common"]
        tasks = r["tasks"]
        if not all(x["n"] == 48 and x["safe"] == 48 for x in tasks.values()):
            raise ValueError("wrong follow-up panel")
        scoring.append(
            [
                f"{label} · {speed:g}",
                f"{common['miou']:.2%}",
                *(tasks[k]["passed"] for k in ("rgb", "relief", "transfer")),
            ]
        )
    return rows, scoring, arms, stop


def mapping(a: Article):
    t = a.t
    rows, scores, arms, stop = survey_table(t)
    q = arms["guard-20"]
    v = q["all"]
    corner = arms["corners"]["all"]
    a.h3(t("为什么直线飞得越久，地图反而越完整", "A straighter survey sees more of the city"))
    a.p(
        t(
            "我给每个街区画了六条相同的扫描线，不给飞机看下一趟任务的起终点。每个折返点要求停稳，直线上每秒更新观测。下视相机把一张张照片拼起来，测距读数把画面落到有高度的格子里。两者都没看到的位置保持空白。这一趟得到的地图，下一趟才拿来用。",
            "I assigned the same six strips to each district without revealing the next flight’s endpoints. Each bend requires a stop. On a straight leg, the aircraft senses once per second. The nadir camera supplies a mosaic and range observations locate the pixels on measured columns. Missing coverage stays blank. The next flight can take a copy of the resulting map.",
        )
    )
    a.p(
        t(
            "第一次把远处的折返点直接交给 A*。前方能看到 200 m，剩下的直线却有几百米。局部规划总要为还没看到的部分留出刹停余地。第二次把目标设到前方 275 m，每前进 100 m 移一次。地图完整了，重规划次数却增加了。",
            "I first gave A* the distant turn point. The forward view ends after 200 m, hundreds of metres short of the turn, so local plans must reserve room to stop. I then tried an aim point 275 m ahead and moved it after every 100 m. Coverage rose, along with the number of replans.",
        )
    )
    a.p(
        t(
            f"第三次，先算完整条直线的加减速曲线。每秒只放行下一小段，同时验证一条能在观测范围内停住的轨迹。到第 373 秒，街区 2681-1248 的前方条件不允许继续沿线，A* 接过这段飞行。目标速度 20 m/s 的 45 趟合计校验 {v['issued']:,} 次，转交 {v['handovers']} 次。表内把更新飞行意图和检查旧路线分开计数。",
            f"On the third attempt I planned acceleration and braking for the whole line. Every second the controller releases a short prefix with a verified stop inside observed space. At 373 s on tile 2681-1248, the continuation check failed and A* took over the leg. Across 45 runs at 20 m/s, there were {v['issued']:,} checks and {v['handovers']} handoffs. The table counts changes of plan separately from checks on an existing line.",
        )
    )
    a.links(
        (
            t("跳到接管前一秒", "One second before handoff"),
            f"web/patrol.html?lang={a.lang}&tile=2681-1248&survey=guard-20&at=372&paused=1",
        ),
        (
            t("核查航迹和原始相机拼图", "Patrol logs and camera mosaics"),
            f"{ASSETS}/bev-flight-sweeps.zip",
        ),
        (t("读取五组原始统计", "Read all five comparisons"), "reports/sweeps/comparison.json"),
    )
    a.table(
        t(
            "每行覆盖 45 km²。速度为目标值，单位 m/s。最后两列统计水平速度落在目标 ±1 m/s 内的时间占比。",
            "45 km² per row. Set point in m/s. Last two columns count time within 1 m/s of the requested horizontal speed.",
        ),
        t(
            ["采集方式", "覆盖率", "重规划", "航向反转", "速度反转", "直线中段", "全程"],
            [
                "Survey",
                "Covered",
                "Replans",
                "Yaw reversals",
                "Speed reversals",
                "Interior",
                "Full flight",
            ],
        ),
        rows,
    )
    a.p(
        t(
            f"直线中段剔除了距任一停靠点 120 m 以内的样本。20 m/s 这一行全程只有 {v['speed']['full']['within_one']:.1%} 的时间接近目标速度，折返和刹停确实花时间。与固定航点相比，45 趟总用时缩短了 {1 - v['seconds'] / corner['seconds']:.1%}。五组各有 44 趟完成，共 225 趟没有碰撞。同一个失败在五次里都出现了。街区 2684-1248 索引 10 的必经点高度是 {stop['z']:g} m，地面已经达到 {stop['ground']:g} m，表面顶高 {stop['upper']:g} m，三者采用同一局部基准。",
            f"Interior excludes every sample within 120 m of any mandatory stop. At 20 m/s only {v['speed']['full']['within_one']:.1%} of the entire flight was near that speed. Turns and stops take time. Total time fell {1 - v['seconds'] / corner['seconds']:.1%} from the waypoint baseline. Each method completed 44 of 45 flights. All 225 avoided contact. They failed at the same place. Stop index 10 on tile 2684-1248 is set at {stop['z']:g} m. The ground reaches {stop['ground']:g} m and the upper surface {stop['upper']:g} m in the same local frame.",
        )
    )
    support = q["recognition"]["relief"]["common"]["n"]
    a.h3(t("带着上一趟的地图再飞", "Does a survey help the next flight?"))
    a.p(
        t(
            f"我拿出没用于这次训练的 26 个街区，把五种采集方式都看到的 {support:,} 个格子放在一起算六类 mIoU。再从另一批起点飞 24 条沿路任务和 24 条沿水任务。这里水体包括河、湖和池。每条路线要求至少八成航程在对应地物横向 20 m 范围内，还要按条件到达。不同方法复用相同任务，只计 48 个问题。",
            f"I scored six-class mIoU on the {support:,} cells seen by all five survey methods in 26 districts excluded from this training. I then launched 24 road and 24 water missions from separate starts. Here water includes rivers, lakes and pools. At least 80% of the path must pass within 20 m horizontally of the feature, in addition to successful arrival. Repeating the same requests across methods leaves 48 distinct questions.",
        )
    )
    a.table(
        t(
            "第二列是相机加测距的分割成绩。后三列分别换用三种地图预测器，报告完成数 / 48。",
            "Second column shows camera and range segmentation. The last three count completions out of 48 using different prior predictors.",
        ),
        t(
            ["测绘方式", "共同区域 mIoU", "相机", "相机＋测距", "迁移模型"],
            ["Survey", "Common mIoU", "Camera", "Camera + range", "Transfer"],
        ),
        scores,
    )
    local, relief, external = (q["tasks"][k] for k in ("local", "relief", "aerial"))
    a.p(
        t(
            f"只靠本趟观测通过 {local['passed']}/48。加上 20 m/s 直线测绘得到的类别概率，通过 {relief['passed']}/48，其中沿路 {relief['road']}/24，沿水 {relief['river']}/24。两次失败都是飞到了终点却离路太远。直接使用已有航片训练出的地图通过 {external['passed']}/48。自采路线要多花一趟飞行，优点是能更新覆盖范围内的信息，也能明确指出哪些地方没拍到。覆盖增加并不保证完成数同步提高。",
            f"Local sensing alone passed {local['passed']}/48. Adding class probabilities from the guarded 20 m/s survey raised that to {relief['passed']}/48, with {relief['road']}/24 roads and {relief['river']}/24 water corridors. Both misses arrived but strayed too far from the road. Predictions from existing aerial imagery passed {external['passed']}/48. Collecting a map costs another flight and gives us updated evidence and an explicit record of holes. Covering more area did not always increase completions.",
        )
    )
