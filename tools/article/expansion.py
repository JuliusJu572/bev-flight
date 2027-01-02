"""Measure path changes for different perception stacks on common challenges."""

from statistics import median

from .districts import TITLES, ratio
from .evidence import load
from .layout import Article


def paired():
    design = load("expansion/tasks")
    proof = load("expansion/comparison")
    lite, packed = (load("expansion/" + k) for k in ("lite", "fp8fit"))
    keys = set(design["tasks"])
    if (
        len(keys) != 96
        or set(proof["cases"]) != keys
        or any(set(arm["cases"]) != keys for arm in (lite, packed))
        or any(lite["cases"][k]["task_sha"] != packed["cases"][k]["task_sha"] for k in keys)
        or lite["protocol"] != packed["protocol"]
        or design["endpoints"] != 192
        or design["min_separation_m"] < 25
        or len(design["tiles"]) != 16
        or design["perturb"] != 48
        or proof["clean"]["matched_initial_rgb"] != 48
    ):
        raise ValueError("unmatched fixed-route pairs")
    return design, proof, lite, packed


def performance(arm):
    rows = list(arm["cases"].values())
    return dict(
        **arm["summary"],
        replans=sum(r["replans"] for r in rows),
        scans=sum(r["observations"] for r in rows),
        joins=sum(r["retained_joins"] for r in rows),
        max_jump=max(r["seam_max_jump"] for r in rows),
        search=sum(r["expanded"] for r in rows),
        median_yaw=median(r["yaw_travel_deg"] for r in rows),
        contacts=sum(not r["collision_free"] for r in rows),
    )


def example(proof):
    # Require the same front/nadir RGB including perturbations. Select cases
    # by a public rule, independent of both flight scores and class accuracy.
    matched = {k: v for k, v in proof["cases"].items() if not v["max_dn"]}
    stable = min(
        matched,
        key=lambda k: (
            -matched[k]["different"] / matched[k]["cells"] if matched[k]["within"] else 0,
            k,
        ),
    )
    diverged = max(matched, key=lambda k: (matched[k]["peak_m"], k))
    return stable, diverged


def describe(a: Article):
    t = a.t
    d, p, first, second = paired()
    x, y = performance(first), performance(second)
    all_pairs = p["all"]
    a.h3(t("换掉感知模型，飞机还会走同一条路吗？", "Does changing perception change the flight?"))
    a.p(
        t(
            f"再换一组定点任务。16 个街区共 96 条路线，{d['endpoints']} 个起终点彼此至少相隔 {d['min_separation_m']:g} m。出题时只看静态几何。每类 12 条，其中一半带曝光和噪声扰动。沿路、沿河共 24 条，如果从头到尾飞直线，没有一条能达到走廊要求。这两类任务可以用同一份航片概率图，其余六类没有这份先验。",
            f"The next 96 routes span 16 more tiles. All {d['endpoints']} start and goal locations are at least {d['min_separation_m']:g} m apart. Task generation uses static geometry. Half of the 12 examples in each family use exposure changes and noise. A straight flight would fail the corridor requirement on all 24 road and water routes. Only these two families use the shared aerial prior.",
        )
    )
    a.p(
        t(
            "每条都由两套感知系统各飞一次。Lite 用两路相机，另一组用五路相机、一次姿态对齐的预测和带训练参数的 Fusion 24 融合头，部分权重按 FP8 储存。二者的模型、输入和计算量都不同。想看量化本身的影响，要读后面结构相同的精度对照。",
            "Each route was flown twice. Lite uses two views. Its counterpart uses five views, a single orientation pass, the learned Fusion 24 head and selected weights stored as FP8. The inputs, models and computation all differ. A separate experiment below holds architecture constant to measure quantization.",
        )
    )
    rows = []
    for group in x["groups"]:
        order = [k for k, r in d["tasks"].items() if r["group"] == group]
        delta = [p["cases"][k]["peak_m"] for k in order]
        if len(order) != 12 or sum(d["tasks"][k]["perturb"] for k in order) != 6:
            raise ValueError("check perturbation split")
        rows.append(
            [
                t(*TITLES[group]),
                ratio(x["groups"][group]),
                ratio(y["groups"][group]),
                str(sum(p["cases"][k]["within"] for k in order)),
                f"{median(delta):.2f}",
                f"{max(delta):.2f}",
            ]
        )
    a.table(
        t(
            "按 0.1 秒对齐两架次，先停下的一侧保留末位置",
            "Time-aligned at 0.1 s. The earlier finisher holds its final position",
        ),
        t(
            ["任务", "Lite 完成", "FP8 fit 完成", "全程差 ≤1 m", "峰差中位 m", "最大峰差 m"],
            ["Family", "Lite", "FP8 fit", "≤1 m throughout", "Median peak m", "Max peak m"],
        ),
        rows,
    )
    a.p(
        t(
            f"两版都完成了 {p['both_pass']}/96 条。{all_pairs['within_one_metre_throughout']} 对的同步距离始终不超过 1 m，{all_pairs['identical_positions']} 对的位置采样完全相同。这里比较的是同一秒飞到了哪里。只要转弯时一边多减了几秒速，即使经过同一条街也会拉开距离。",
            f"Both versions passed on {p['both_pass']} of 96 routes. Separation stayed within 1 m on {all_pairs['within_one_metre_throughout']} pairs, with identical position samples on {all_pairs['identical_positions']}. This compares where the aircraft were at the same time. Slowing down a few seconds longer at a turn can create separation even along the same street.",
        )
    )
    stats = []
    for label, s in [("Lite", x), ("FP8 fit", y)]:
        stats.append(
            [
                label,
                ratio(s),
                str(s["arrivals"]),
                f"{s['flown_km']:.2f}",
                f"{s['scans']:,}",
                str(s["replans"]),
                str(s["joins"]),
                f"{s['search']:,}",
                str(len(s["unsafe"])),
            ]
        )
    a.table(
        t("同一验收程序。首次规划不计入重规划", "Shared scoring. Replans exclude the first plan"),
        t(
            ["配置", "通过", "到达", "km", "观测", "重规划", "保留旧段", "搜索展开", "违规"],
            [
                "Stack",
                "Passed",
                "Arrived",
                "km",
                "Scans",
                "Replans",
                "Retained joins",
                "Expanded",
                "Violations",
            ],
        ),
        stats,
    )
    for label, summary in [("Lite", x), ("FP8 fit", y)]:
        if summary["failed"]:
            a.p(
                t(
                    f"{label} 未通过的任务有 " + "、".join(summary["failed"]) + "。",
                    f"{label} missed " + ", ".join(summary["failed"]) + ".",
                )
            )
    clean = p["clean"]
    stable, diverged = example(p)
    near = p["cases"][stable]
    far = p["cases"][diverged]
    if not near["within"]:
        raise ValueError("the illustrated invariant changed")
    a.p(
        t(
            f"先看 {stable}。起飞时，同一个前视和下视画面里有 {near['cells']:,} 个可见格，其中 {near['different']:,} 格的首选类别不同。两版的规划顶高平均相差 {near['top_delta_m']:.2f} m，位置差峰值只有 {near['peak_m']:.2f} m。这是全程相差 1 m 以内、首帧 RGB 一致的样例中，起飞类别分歧比例最大的一条。",
            f"Start with {stable}. With the same initial front and downward RGB pair, the top class differed in {near['different']:,} of {near['cells']:,} visible columns. Planning heights differed by {near['top_delta_m']:.2f} m on average. Peak position separation was {near['peak_m']:.2f} m. This example has the largest initial class disagreement rate among pairs with matching launch RGB that stayed within 1 m.",
        )
    )
    a.p(
        t(
            f"也有反例。首帧 RGB 相同的任务里，{diverged} 在第 {far['peak_at_s']:.1f} 秒分开 {far['peak_m']:.2f} m。走哪条岔路常常取决于很少几个格子。所有干净起步画面共有 {clean['columns']:,} 个格次，类别分歧占 {clean['launch_class_disagreements'] / clean['columns']:.1%}。这只衡量两版的差异，无法判断谁更接近实景。相机数量影响扰动随机数的消耗，因此 {p['perturbed']['flights']} 个扰动任务里，前下视起步画面逐像素相同的有 {p['perturbed']['matched_initial_rgb']} 对。",
            f"At the other extreme, {diverged} reached {far['peak_m']:.2f} m separation at {far['peak_at_s']:.1f} s among matched launches. A few cells can determine a choice at a fork. Across {clean['columns']:,} clean launch columns, class predictions differed on {clean['launch_class_disagreements'] / clean['columns']:.1%}. This measures disagreement, not correctness. Camera count affects the stream of perturbations. The initial front and downward RGB images matched pixel for pixel on {p['perturbed']['matched_initial_rgb']} of {p['perturbed']['flights']} noisy runs.",
        )
    )
    a.links(
        (
            t("看类别分歧最大的一对", "Class disagreement"),
            f"web/trials.html?case={stable}&lang={a.lang}",
        ),
        (
            t("看同步位置差最大的一对", "Largest synchronized gap"),
            f"web/trials.html?case={diverged}&lang={a.lang}",
        ),
        (t("冻结的起终点和任务", "Locked tasks"), "reports/expansion/tasks.json"),
        (t("96 对逐项差异", "All 96 comparisons"), "reports/expansion/comparison.json"),
        ("Lite", "reports/expansion/lite.json"),
        ("FP8 fit", "reports/expansion/fp8fit.json"),
    )
