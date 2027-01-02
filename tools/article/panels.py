"""Interactive figures. Their tables and captions also appear in the text reports."""

from __future__ import annotations

from .layout import ASSETS, Article


def flow(a: Article):
    t = a.t
    items = (
        (t("观测", "Sense"), t("相机、位姿和稀疏测距", "Cameras, pose and sparse range")),
        (t("记忆", "Remember"), t("五帧对齐，近细远粗", "Five timestamps, two map scales")),
        (
            t("规划和跟踪", "Plan and track"),
            t("局部 A*、曲线拼接和反馈", "Local A*, a smooth join and feedback"),
        ),
    )
    a.html.append(
        '<div class="flow">'
        + "".join(
            f"<div><i>0{i}</i><b>{name}</b><span>{label}</span></div>"
            for i, (name, label) in enumerate(items, 1)
        )
        + "</div>"
    )


def geometry(a: Article):
    t = a.t
    a.p(
        t(
            "三维模型与碰撞几何也各有分工。先把屋顶三角形裁到每个 5 m 方格，再与实测表面取较高者，向上取整到 0.1 m。判碰使用这些实心柱和水平半宽 1 m 的方形机体。高度按街区的局部基准表示。把街区间的高度直接相减会出错，固定高度也不等于离地高度固定。",
            "To build the collision geometry, I clip each roof triangle to each 5 m square, take the higher of the clipped geometry and surveyed surface, and round up to 0.1 m. Contacts use those filled columns and a square footprint with a 1 m half-width. Heights use a local tile datum. A constant local altitude can mean a changing height above ground.",
        ),
        "note",
    )
    a.links(
        (t("地图制作与来源", "Data preparation"), "DATA.md"),
        (t("建筑数据清单", "CityGML inventory"), "reports/zurich-buildings.json"),
    )


def city(a: Article):
    t = a.t
    a.movie(
        "zurich",
        "arena.jpg",
        t(
            "27 秒城市漫游。六段虚拟摄影机运镜，只展示地图和渲染质量。",
            "A 27-second tour. Six virtual camera moves show the map and rendering quality.",
        ),
    )
    a.links(
        (
            t("下载 1080p 城市漫游", "Download city tour · 1080p"),
            f"{ASSETS}/Zurich-City-Tour-1080p.mp4",
        ),
        (t("自己飞过街区", "Explore in 3D"), "web/city.html?lang=" + a.lang),
        (
            t("拖动比较两种画质", "Compare the two renders"),
            "web/media/compare.html?lang=" + a.lang,
        ),
    )


def probes(a: Article, data):
    t = a.t
    a.html.append(f"""
<div class="lab" role="group" aria-label="{t("五帧融合", "Five-frame fusion")}">
<div id="probeTitle"><strong>{t("沿河飞行中的一个地块", "A single cell on the river flight")}</strong><span id="tile"></span></div>
<label for="frames">{t("观测次数", "Observation")}<input id="frames" type="range" min="1" max="5" value="3"><output id="frameN" for="frames"></output></label>
<div id="dist"></div>
<div class="probeData">
<div><span>{t("时刻", "Time")}</span><b id="timeCell"></b></div>
<div><span>{t("顶高均值", "Mean top")}</span><b id="heightCell"></b></div>
<div><span>{t("高度离散度", "Spread")}</span><b id="spreadCell"></b></div>
<div><span>{t("语义代价", "Semantic cost")}</span><b id="costCell"></b></div>
</div>
<small id="reference"></small>
<button id="seeCell">{t("跳到回放中的这一秒", "Jump to this time in the replay")} ↗</button>
</div>""")
    cell = data["river"]["cell"]
    a.p(
        t(
            "取样规则是从起终点中间向外寻找第一格有完整五次连续观测且首帧最大类别概率低于 85% 的地块。选格没有使用参考标签。图中数值来自回放的压缩记录，存在少量量化误差。",
            "Starting at the midpoint between start and goal, I take the nearest cell with five consecutive observations and a first-frame top class below 85%. Reference labels play no role in the selection. The replay log introduces slight quantisation.",
        ),
        "footnote",
    )
    names = t(
        ["其他", "建筑", "树木", "水体", "道路", "运动场"],
        ["Other", "Building", "Tree", "Water", "Road", "Sports"],
    )
    rows = []
    for f in cell["frames"]:
        i = f["p"].index(max(f["p"]))
        rows.append(
            f"| {f['t']:.1f} | {names[i]} | {f['p'][i]:.1%} | {f['z']:.1f} | {f['sigma']:.2f} | {f['soft_cost']:.2f} |"
        )
    a.md.extend(
        [
            f"{cell['tile']} · {cell['xy'][0]}, {cell['xy'][1]} m",
            t(
                "| 秒 | 首选类别 | 概率 | 顶高 m | σ m | 语义代价 |",
                "| Time (s) | Top class | Probability | Top (m) | σ (m) | Semantic cost |",
            )
            + "\n| ---: | --- | ---: | ---: | ---: | ---: |\n"
            + "\n".join(rows),
        ]
    )


def band(a: Article):
    t = a.t
    a.html.append(f"""
<div class="lab" role="group" aria-label="{t("风险带演算", "Risk band calculator")}">
<label for="range">{t("距障碍表面", "Distance")}<input id="range" type="range" min="0" max="80" value="49"><output id="metres" for="range"></output></label>
<div id="slice" style="--spot:61.25%" aria-hidden="true">
<span class="wall">{t("障碍", "Solid")}</span><div class="shade"></div>
<svg viewBox="0 0 30 30" id="plane" fill="none" stroke="currentColor" stroke-width="2"><path d="M6 6L24 24M6 24L24 6M15 9V21" stroke-width="3"/>
<circle cx="6" cy="6" r="4"/><circle cx="6" cy="24" r="4"/><circle cx="24" cy="6" r="4"/><circle cx="24" cy="24" r="4"/></svg>
<span class="tick" style="left:0">0</span><span class="tick" style="left:25%">2 m</span>
<span class="tick" style="left:62.5%">5 m</span><span class="tick" style="left:100%">8 m</span></div>
<div class="preset"><button data-d="0">{t("接触", "Contact")}</button><button data-d="10">1 m</button><button data-d="25">2.5 m</button><button data-d="49">4.9 m</button><button data-d="50">5 m</button></div>
<output id="surcharge" for="range"></output><small id="bandResult"></small></div>""")
    a.md.extend(
        [
            t("只考虑距离项的演算。", "Isolating the proximity term."),
            t("| 距离 | 额外时间代价 |", "| Distance | Time surcharge |")
            + "\n| --- | ---: |\n| 0 m | "
            + t("接触，禁止", "Contact, blocked")
            + " |\n| 1 m | 54.4% |\n| 2.5 m | 21.25% |\n| 4.9 m | 0.034% |\n| ≥ 5 m | 0% |",
        ]
    )


def cost(a: Article):
    t = a.t
    a.html.append(f"""
<div class="lab" role="group" aria-label="{t("概率代价计算", "Probability-weighted costs")}">
<label for="prob">{t("类别概率", "Probability")}<input id="prob" type="range" min="0" max="100" value="80"><output id="probValue" for="prob"></output></label>
<label for="scale">{t("距离尺度", "Length scale")}<input id="scale" type="range" min="3" max="30" value="14"><output id="value" for="scale"></output></label>
<canvas id="plot" role="img" aria-label="{t("建筑与水体沿距离变化的代价曲线", "Costs as a function of distance to a building or water")}"></canvas>
<div class="keys"><span>{t("避开建筑", "Avoid buildings")}</span><span>{t("沿水体走", "Follow water")}</span></div>
<small id="sampleCost"></small></div>""")
    a.p(
        t(
            "单个格子，概率 p，距离尺度 L，距格边 x。建筑代价为 p × exp(−x/L)，沿河代价为 1 − p × exp(−(x/L)²)。图中两条曲线共用参数，只为演示。实际计算截断在四个距离尺度。",
            "For one cell with probability p, length scale L and edge distance x, the building term is p × exp(−x/L) and the water term is 1 − p × exp(−(x/L)²). The plot uses the same settings for both curves to illustrate their shape. Influence is truncated beyond four scales.",
        ),
        "footnote",
    )


def trials(a: Article):
    t = a.t
    a.html.append(f"""
<div class="trialBox">
<div class="trialFilter">
<div id="trialStack" role="group" aria-label="{t("选择模型", "Sensor profile")}">
<button type="button" data-model="large" aria-pressed="true">Large</button>
<button type="button" data-model="portable" aria-pressed="false">Portable</button>
<button type="button" data-model="lite" aria-pressed="false">Lite</button>
</div>
<label><span>{t("色阶", "Colour")}</span>
<select id="trialColour">
<option value="state">{t("任务结果", "Outcome")}</option>
<option value="time_in_band_s">{t("风险带内时间", "Band time")}</option>
<option value="speed_reversals">{t("速度反转次数", "Speed reversals")}</option>
<option value="replans">{t("重规划次数", "Replans")}</option>
</select></label></div>
<div id="trialLegend" aria-live="polite"></div>
<div id="trialRows"></div>
<div id="trialInfo" aria-live="polite"><div class="trialMeta"><span id="trialTitle"></span><span id="trialResult"></span></div>
<div id="trialStats"></div><div id="matchedFlights"></div></div>
<p class="footnote">{t("点击格子查看同一次起飞在三个配置下的实测。每组三格依次为平飞、静止和扰动。后两行是负例。切换模型不影响下方主评测表。", "Select a launch to compare the three profiles. Each triplet reads level, rest and perturbed. The last two rows are controls. The main table below always reports Large.")}</p>
</div>""")
