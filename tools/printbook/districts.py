"""Two geographic panels and synchronised routes from the flight logs."""

from __future__ import annotations

import json
from statistics import mean

import numpy as np
from article.districts import TITLES, ratio
from article.evidence import load
from article.expansion import example, paired, performance
from article.layout import ROOT
from build_trials import samples

from .layout import Book, cols, fig, h, key, metrics, note, p, read, source, table, uri


def districts(b: Book):
    t = b.t
    design = load("district-tasks")
    local = load("districts/view-onboard")
    aid = load("districts/view")
    extra = load("districts/context")
    groups = aid["summary"]["groups"]
    if any(local["cases"][k]["task_sha"] != r["task_sha"] for k, r in aid["cases"].items()):
        raise ValueError("mismatched route set")
    body = []
    for name, title in TITLES.items():
        subset = [i for i, v in design["tasks"].items() if v["group"] == name]
        rows = [aid["cases"][k] for k in subset]
        body.append(
            [
                t(*title),
                ratio(local["summary"]["groups"][name]),
                ratio(extra["summary"]["groups"][name])
                if name in extra["summary"]["groups"]
                else "—",
                ratio(groups[name]),
                f"{mean(x['observations'] for x in rows):.1f}",
                f"{mean(x['replans'] for x in rows):.1f}",
            ]
        )
    x, y = local["summary"], aid["summary"]
    scans = sum(v["observations"] for v in aid["cases"].values())
    replans = sum(v["replans"] for v in aid["cases"].values())
    b.page(
        t("抵达终点，却错过了河道", "Arrived, but missed the river"),
        t("跨街区测试  /  Lite 与地图先验", "Districts  /  Lite with and without a map"),
        t(
            f"在 {len(design['tiles'])} 个街区预先确定 120 条路线。{design['endpoint_count']} 个起终点互不重复，相隔至少 {design['min_spacing_m']:g} m。两组用相同的机体、起飞条件和种子。沿河和沿路另加一组斜视相机对照。",
            f"Across {len(design['tiles'])} tiles, the 120 routes have {design['endpoint_count']} unique endpoints at least {design['min_spacing_m']:g} m apart. Vehicle, launch and seed match. Road and river tasks add a third run with an oblique camera.",
        ),
        metrics(
            (ratio(x), t("只看前视和下视", "Front and nadir only")),
            (ratio(y), t("走廊可用航片先验", "Aerial prior available")),
            (f"{y['flown_km']:.1f} km", t("含先验组总航程", "Assisted panel distance")),
        ),
        table(
            t(
                "每类 12 条  ·  后两列是有先验版本的每条平均次数",
                "12 per family  ·  Mean counts for the assisted panel in the last two columns",
            ),
            t(
                ["任务", "前视与下视", "加斜视和连线", "航片辅助", "观测", "重规划"],
                ["Family", "Onboard", "+ oblique & links", "Prior", "Scans", "Replans"],
            ),
            body,
            css="dense",
        ),
        p(
            t(
                f"有航片时共观测 {scans:,} 次，重规划 {replans} 次，不含初次起飞规划。机载组 {x['arrivals']} 次抵达。沿路和沿河还要求至少 80% 的实际里程在对应地物 20 m 内。视野外的弯道和岔路会使飞行器抄近路，削弱只靠机载观测的表现。",
                f"The assisted run logged {scans:,} scans and {replans} replans, excluding launch plans. Onboard alone reached {x['arrivals']} destinations. Road and river tasks also need 80% of distance within 20 m of the feature. A bend or fork outside the visible region invites a shortcut.",
            )
        ),
        h(t("一张概率图能补什么", "What the map adds")),
        p(
            t(
                "仅在 24 条走廊任务上，提前从航拍 RGB 预测六类概率，连起相邻高概率格。飞机偏离这条线时成本逐渐增加。没有预装地形、净空或最优路径。地图只改变偏好，不能宣布前方无障碍。",
                "Only 24 corridors use the offline RGB prediction. It links neighbouring cells with high class probability. Deviation adds cost gradually. No terrain or route is encoded in the prior, and it cannot declare a cell safe.",
            )
        ),
        note(
            t("怎样读这张表", "Reading the comparison"),
            t(
                "破折号表示没有另飞斜视实验。斜视和局部连线同时启用，所以不能把增益全部归给相机。部分街区用于开发。这些数字没有跨城市外推能力。",
                "Dashes mark tasks without an oblique run. The camera and local linking changed together. Some tiles informed development. This cannot predict performance in a new city.",
            ),
        ),
        read(
            (t("回放 120 条路线", "Replay 120 routes"), b.site("districts.html?trial=d-road-08")),
            (t("只看机载", "Onboard"), source("reports/districts/view-onboard.json")),
            (t("斜视对照", "Oblique"), source("reports/districts/context.json")),
            (t("航片辅助", "Assisted"), source("reports/districts/view.json")),
        ),
    )


def paired_map(item):
    tracks = [samples(r["track"])[:, :3] for r in item["runs"]]
    xy = np.vstack(tracks)[:, :2]
    lo, hi = xy.min(0), xy.max(0)
    ref = (lo + hi) * 0.5
    w = max(hi[0] - lo[0] + 95, (hi[1] - lo[1] + 105) * 1.55)
    ht = w / 1.55
    left = np.clip(ref[0] - w / 2, 0, 1000 - w)
    bottom = np.clip(ref[1] - ht / 2, 0, 1000 - ht)
    top = 1000 - bottom - ht
    background = uri(ROOT / "docs/atlas" / item["tile"] / "ortho.avif")
    lines = [
        f'<svg width="100%" viewBox="{left} {top} {w} {ht}" xmlns="http://www.w3.org/2000/svg">',
        f'<image href="{background}" width="1000" height="1000"/>',
        '<rect width="1000" height="1000" fill="#042034" opacity=".40"/>',
    ]
    for x, y, a, b in item["boxes"]:
        lines.append(
            f'<rect x="{x}" y="{1000 - b}" width="{a - x}" height="{b - y}" stroke="#ff8a80" stroke-width="3.8" fill="#db3a2c" fill-opacity=".42"/>'
        )
    colors = ("#63ffca", "#ffbf61")
    for i, track in enumerate(tracks):
        pts = " ".join(f"{x:.2f},{1000 - y:.2f}" for x, y, _ in track)
        for color, size in (("#0a1c29", 12), (colors[i], 6.4)):
            dash = 'stroke-dasharray="14 13"' if i else ""
            lines.append(
                f'<polyline points="{pts}" stroke="{color}" fill="none" {dash} stroke-width="{size}" stroke-linejoin="round"/>'
            )
    when = item["stats"]["peak_at_s"]
    if when:
        q = [z[min(len(z) - 1, round(when * 10))] for z in tracks]
        if abs(np.linalg.norm(q[1] - q[0]) - item["stats"]["peak_m"]) > 0.02:
            raise ValueError("track separation differs from score")
        for (x, y, _), color in zip(q, colors, strict=True):
            lines.append(
                f'<circle cx="{x}" cy="{1000 - y}" r="10" fill="{color}" stroke="#051b24" stroke-width="4"/>'
            )
    for j, (x, y, _) in enumerate([item["start"], item["goal"]]):
        lines.append(
            f'<circle cx="{x}" cy="{1000 - y}" r="16" fill="#082339" stroke="#fff" stroke-width="3"/><text x="{x}" y="{1000 - y + 7}" font-size="19" font-weight="650" fill="white" text-anchor="middle">{"AB"[j]}</text>'
        )
    lines.append(
        f'<path d="M{left + 24} {top + ht - 22}h100" stroke="white" stroke-width="4"/><text x="{left + 24}" y="{top + ht - 38}" font-size="20" fill="white">100 m</text></svg>'
    )
    return "".join(lines)


def twins(b: Book):
    t = b.t
    d, proof, a, z = paired()
    x, y = performance(a), performance(z)
    total = proof["all"]
    one, two = example(proof)
    first, second = [proof["cases"][k] for k in (one, two)]
    web = (ROOT / "docs/trials-data.js").read_text()
    items = json.loads(web.removeprefix("window.FLIGHTS=").strip().removesuffix(";"))["items"]
    b.page(
        t("同一个目标，两条航迹", "One goal, two flight paths"),
        t("另 16 个街区  /  96 组配对飞行", "16 more tiles  /  96 pairs of flights"),
        t(
            f"8 类任务各 12 条，一半加曝光和噪声扰动。起终点共 {d['endpoints']} 个，间隔至少 {d['min_separation_m']:g} m。24 条走廊任务共用航片先验，按直线飞行都无法达标。其余任务都只看机载。",
            f"Eight families, 12 routes each, half with exposure changes and noise. The {d['endpoints']} endpoints are at least {d['min_separation_m']:g} m apart. All 24 corridors defeat a straight chord and share an aerial prior. The rest fly onboard only.",
        ),
        cols(
            fig(
                paired_map(items[one]),
                f"{one}  ·  {first['different']}/{first['cells']} "
                + t("格类别不同", "labels differ"),
            ),
            fig(
                paired_map(items[two]),
                f"{two}  ·  {second['peak_at_s']:g} s  ·  Δ {second['peak_m']:.1f} m",
            ),
        ),
        key(
            ("#10a37a", "Lite"),
            ("#dc9229", "Portable FP8 fit"),
            ("#ea6552", t("禁飞区", "Exclusion")),
        ),
        p(
            t(
                "两例起飞时的前视和下视 RGB 完全相同。左图选自始终相距 1 m 以内的任务，起飞类别分歧占比最高。两条轨迹重合。右图是同图起飞后相距最远的一对，两个圆点代表同一时刻的位置。峰值是三维空间距离，图中是水平投影。",
                "Both examples have matching front and nadir RGB at launch. Left, the greatest label disagreement among close pairs, with identical tracks. Right, the widest separation with matched images. Dots mark simultaneous positions. The peak is 3D, the map a horizontal projection.",
            )
        ),
        table(
            t(
                "每个配置各飞 96 次  ·  不共享飞行中的观测",
                "96 flights per stack  ·  Separate observations after launch",
            ),
            t(
                ["感知", "完成", "接触", "距离 km", "观测", "重规划", "搜索展开"],
                ["Stack", "Pass", "Hits", "km", "Scans", "Replans", "Expanded"],
            ),
            [
                [
                    label,
                    ratio(r),
                    r["contacts"],
                    f"{r['flown_km']:.2f}",
                    f"{r['scans']:,}",
                    r["replans"],
                    f"{r['search']:,}",
                ]
                for label, r in [("Lite", x), ("Portable FP8 fit", y)]
            ],
            css="dense",
        ),
        h(t("同分不能推出行为相同", "The score hides route changes")),
        p(
            t(
                f"每 0.1 秒对齐，先完成的一方留在终点。{total['flights']} 对中只有 {total['within_one_metre_throughout']} 对从未分开超过 1 m，峰值间距的中位数为 {total['median_peak_separation_m']:.2f} m。扰动组虽然种子相同，两路和五路相机抽取的噪声不同。",
                f"Align every 0.1 s and hold the earlier finisher at its last position. Only {total['within_one_metre_throughout']} pairs stay within 1 m. Median peak separation is {total['median_peak_separation_m']:.2f} m. Equal seeds can produce different noise when camera counts differ.",
            )
        ),
        note(
            t("两套完整的感知系统", "Two complete perception stacks"),
            t(
                "Lite 使用前视和下视，Portable 用五路相机和 Fusion 24。FP8 fit 仅将部分权重以八位浮点保存。模型与相机数都变了，量化本身的影响需要单独比较。",
                "Lite uses front and nadir views. Portable uses five views and Fusion 24, with selected weights stored as FP8. Inputs and models both change. A separate study isolates precision.",
            ),
        ),
        read(
            (t("对齐回放", "Play both"), b.site("trials.html?case=" + two)),
            (t("重合的轨迹", "Identical paths"), b.site("trials.html?case=" + one)),
            (t("96 对记录", "All pairs"), source("reports/expansion/comparison.json")),
        ),
    )
