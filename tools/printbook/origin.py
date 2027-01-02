"""How the problem was posed, where the data come from and how the aircraft sees."""

from __future__ import annotations

from article.evidence import load
from article.layout import REPO

from .layout import Book, cols, h, metrics, note, p, read, source


def cover(b: Book):
    t = b.t
    b.page(
        b.title,
        t(
            "飞行器导航与规控   /   技术回忆与复刻",
            "Aerial navigation and control   /   A reconstruction from memory",
        ),
        t(
            "让相机每秒更新一张 2.5D 鸟瞰图。前方的河岸被楼房挡住时，飞机怎样决定去哪里找下一段河，又怎样平稳地接上新航线？",
            "An aircraft updates a 2.5D map every second. When buildings hide the next turn in the river, where should it look, and how can it change course smoothly?",
        ),
        b.photo(
            "oldtown.jpg",
            t(
                "利马特河与苏黎世老城  ·  实测城市几何与航片渲染",
                "The Limmat and the Old Town  ·  Rendered from survey geometry and aerial imagery",
            ),
        ),
        note(
            t("这份报告来自我的个人回忆", "What I remember from XPENG AEROHT"),
            t(
                "我在小鹏汇天工作时，内部版本使用了国内多个地区的高精地图和配套的三维网格模型（Mesh）。据我回忆，当时在那批数据上的复杂任务成功率超过 80%。我手边没有原始任务清单、完整统计口径和日志，无法复核这个数字。它仅用于交代背景，不代表公司正式披露。",
                "At XPENG AEROHT we used high-definition maps and matching 3D meshes from several regions in China. I recall a success rate above 80% on complex missions in those data. I lack the original task list, scoring protocol and logs to verify that figure. This is a personal recollection, independent of any company disclosure.",
            ),
        ),
        p(
            t(
                "这次我用苏黎世的公开测绘数据，从头写了感知、规划与跟踪代码。实现与当年的内部仓库不同，没有使用或公开公司的代码、地图、权重或飞行记录。下文的数据来自新的仿真，任务和统计口径均有变化，两组成绩无法直接比较。",
                "I rebuilt the system independently on public Zürich data, using no company code, maps, weights or flight logs. The implementation differs from the internal repository. The following simulations use different tasks and scoring rules, so their results cannot be compared directly with the historical figure.",
            )
        ),
        read(
            (t("打开交互博客", "Interactive article"), b.web),
            (t("看三维航线", "3D flights"), b.site("routes.html")),
            (t("查看源码", "Source code"), REPO),
        ),
        css="cover",
    )


def city(b: Book):
    t = b.t
    at = b.data("grove-data")["at"]
    b.page(
        t("一座城市，三种看法", "Three ways to see one street"),
        t("三维场景  /  视角", "Geometry  /  Camera pose"),
        t(
            "一栋楼不会因为飞机转弯就换个位置。把短时间内看到的屋顶、树冠和道路都放回世界坐标，刚才看过的街角就能帮助飞机选择下一段路线。",
            "A building stays put as the aircraft turns. Projecting roofs, trees and streets into world coordinates lets an earlier glimpse around a corner inform the next decision.",
        ),
        b.photo(
            "grove-world.jpg",
            t(
                f"苏黎世定高穿行  ·  第 {at:g} 秒。第三人称城市全景供读者对照，规划器只能读取传感器观测和已发布的限制。",
                f"Fixed-altitude flight at {at:g} s. This city view is for the reader. The planner receives sensor observations and declared constraints.",
            ),
        ),
        cols(
            b.photo(
                "grove-front.jpg",
                t("同一位置向前看  ·  楼与树之间的间隙", "Forward view at the same pose"),
            ),
            b.photo(
                "grove-down.jpg",
                t("同一位置向下看  ·  机身正下方的地表", "Nadir view beneath the aircraft"),
            ),
        ),
        p(
            t(
                "三维浏览器覆盖 53 km²。含训练和复测在内，六个仿真数据包共 98 km²。地形、表面、屋顶三角形、墙面和航片来自瑞士联邦地形测绘局。五块核心区的展示层按需加载 10 cm 航片。训练和评测沿用 50 cm 航片、4 m 地形网格与实测 LoD2 建筑。",
                "The 3D viewer spans 53 km². Six simulation packages cover 98 km² including training and transfer tiles. Terrain, surface heights, roof triangles, walls and aerial images come from swisstopo. Five central tiles load 10 cm imagery for display. Training and evaluation use 50 cm imagery, 4 m terrain meshes and surveyed LoD2 buildings.",
            )
        ),
        p(
            t(
                "外墙纹理、窗格、光照和树冠细节由程序生成。展示相机与模型的小图分开渲染，二者共享地图和位姿。单根高度柱无法表达桥下空间，仿真也没有建模动态交通。",
                "Facades, windows, lighting and crown details are procedural. Display and model cameras use separate renders with a common map and pose. A single solid column cannot describe space beneath a bridge. Moving traffic is outside the simulation.",
            ),
            "small",
        ),
        read(
            (t("自由探索苏黎世", "Explore in 3D"), b.site("city.html?site=street")),
            (t("比较画质", "Compare detail"), b.site("media/compare.html")),
            (t("数据来源与处理", "Data processing"), source("DATA.md")),
        ),
        css="tight city",
    )


def collect(b: Book):
    t = b.t
    sample = b.data("sample")["0"]
    r = load("collection")
    if (sample["pixel"], sample["cell"], sample["dist"], sample["tag"]) != (
        "48 , 41",
        "119 , 141",
        "47.87 m",
        "Tree",
    ):
        raise ValueError("sample projection changed")
    names = t(
        ["前视", "下视", "左视", "后视", "右视"], ["Front", "Nadir", "Left", "Rear", "Right"]
    )
    plates = "".join(
        b.photo(
            f"{group}-{i}.png",
            names[i] if group == "rgb" else "",
            css="sample",
            alt=names[i] + " · " + tag,
        )
        for group, tag in [
            ("rgb", "RGB"),
            ("depth", t("深度", "Depth")),
            ("label", t("语义", "Semantics")),
        ]
        for i in range(5)
    )
    b.page(
        t("让飞机自己采集训练片段", "Collecting data without a pilot"),
        t("自动采集  /  模拟监督", "Automated collection  /  Supervision"),
        t(
            "静态场景可以反复飞。同一段街道，换个高度、朝向、速度或曝光，就能重新生成相机输入和标签，感知训练不依赖飞手的操作示范。",
            "In a static city I can vary height, bearing, speed and exposure on the same street. Camera inputs and labels can be generated without a pilot’s control demonstrations.",
        ),
        '<div class="plates">' + plates + "</div>",
        p(
            t(
                "街区 2677-1250  ·  第 31 秒，离地 20.6 m。行依次为 96 × 64 相机图、稠密深度与弱语义标签。下两行用于监督和核对，飞行时只能拿到稀疏深度和模拟测高。",
                "Tile 2677-1250 at 31 s, 20.6 m above terrain. Rows show 96 × 64 RGB, dense depth and weak semantic labels. The last two are training targets. Flight measurements include sparse depth and simulated altimetry.",
            ),
            "small",
        ),
        '<div class="inset"><div>'
        + h(t("一个像素落在哪里", "Where does this pixel land?"))
        + p(
            t(
                "前视图中选中像素 (48, 41)。沿光轴深度为 47.87 m。用它缩放相机射线，按姿态旋转，再加上相机位置。得到局部坐标 (596.6, 707.9, 9.0) m，落在 5 m 栅格 (119, 141)，弱标签为树。",
                "Take pixel (48, 41) in the front camera. Scale its ray by the 47.87 m optical depth, rotate by camera attitude and add the origin. The point (596.6, 707.9, 9.0) m falls in grid cell (119, 141) at 5 m resolution. The weak label is tree.",
            )
        )
        + "</div>"
        + b.photo("map-0.png", alt=t("从相机到该树的射线", "Ray from the camera to the tree"))
        + "</div>",
        metrics(
            (str(len(r["tiles"])), t("训练街区各飞一趟", "Training tiles flown once")),
            (str(r["saved_frames"]), t("自动保存的时刻", "Timestamps saved")),
            (f"{r['camera_images']:,}", t("五路相机图像", "Views from five cameras")),
        ),
        p(
            t(
                "这批示例在模型选定后单独采集。起步、转弯附近和末段各取 3、5、7 帧。18 趟到达，1 趟超时。失败也能留下有用样本。这批片段未参与下文的模型训练或任务计分。",
                "These samples were collected after model selection. I saved 3, 5 and 7 frames at launch, near a turn and towards the end. Eighteen flights arrived and one timed out. All produced labels. I excluded these clips from training and scoring.",
            )
        ),
        read(
            (
                t("点选另一个像素", "Project a different pixel"),
                b.site("collect.html?tile=2677-1250&frame=4"),
            ),
            (t("逐帧核对记录", "Collection log"), source("reports/collection.json")),
        ),
        css="tight",
    )
