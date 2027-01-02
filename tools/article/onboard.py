"""Separate the on-aircraft experiment from aerial priors and inspection flights."""

from __future__ import annotations

from .evidence import load
from .layout import Article


def live(a: Article):
    t = a.t
    r = load("paired/live")
    v = r["mps"]
    when = v["time"]
    f, y, d = v["body"]
    if (
        r["cpu"]["rgb"] != v["rgb"]
        or len(v["rgb"]) != when + 1
        or "flight.csv" not in r["identical_outputs"]
    ):
        raise ValueError("live proof differs")
    a.h3(
        t(
            "看到一栋楼，怎样知道它在飞机的哪一侧？",
            "Which side of the aircraft is the building on?",
        )
    )
    a.p(
        t(
            f"“看到建筑物后右转飞行 140 米，再左转飞行 140 米。”第 {when:g} 秒，前视和下视相机同时看到了同一栋楼。把采用的像素落回三维空间，补偿飞机自身的移动，再换回此刻的机体坐标，选中的点在前方 {f:.2f} m、右侧 {y:.2f} m、下方 {d:.2f} m。这里定位的是看得见的一个表面点。楼的中心可能还在墙后。",
            f"“When you see a building, turn right and fly 140 metres, then left for another 140.” At {when:g} s the forward and downward cameras both saw the same building. I lifted the selected pixels into 3D, compensated for the aircraft’s motion and expressed the result in its current body frame. The visible point was {f:.2f} m ahead, {y:.2f} m to the right and {d:.2f} m below. The centre of the building might still be behind a wall.",
        )
    )
    a.movie(
        "onboard",
        "onboard.jpg",
        t(
            "37 秒看六段定位。相机每秒曝光一次，右侧的观察视角绕预测高度图旋转。最后两段只改了一个名词。",
            "Six localizations in 37 seconds. Both cameras expose once per second. The observer orbits the estimated columns. Only the requested noun changes in the last two flights.",
        ),
    )
    a.links(
        (t("逐像素查坐标", "Inspect any camera pixel"), "web/rig.html?lang=" + a.lang),
        (t("看完整右转和左转", "Watch both turns"), "web/onboard/flight.html?lang=" + a.lang),
        (t("查两次在线运行的记录", "Compare the two live runs"), "reports/paired/live.json"),
    )
    a.p(
        t(
            "最早我在正射影像上试过词表，另一个实验用过可转动的检查相机和先飞一遍得来的地图。这些实验各有用处，但都回答不了这两个固定镜头能否独立定位。这里给 YOLO-World 的是飞机当前位置渲染的两张 480 × 480 RGB 图。检测器看不到地图、目标坐标、深度或标签。另一路网络才读取图像和稀疏测距，语义、高度与局部 BEV 用于判断哪部分像素可以相信。",
            "I initially tested the vocabulary on orthoimagery. A separate experiment used a steerable inspection camera and a previously acquired survey. To measure what the two fixed cameras can do on their own, I gave YOLO-World just two 480 × 480 RGB images rendered at the aircraft’s pose. The detector has no map, coordinates, depth or labels. A separate network reads image and sparse range measurements. Image semantics, heights and the local BEV help select reliable pixels.",
        )
    )
    a.p(
        t(
            "两个镜头都随机体俯仰和滚转。前视下倾 12°，下视下倾 90°，视场角各 100°。这里把两个光心放在一起，22° 的重叠区域只能交叉核对，无法靠视差测距。每个镜头有 12 × 12 个模拟测距锚点，另有带噪声的可见柱高读数。完整深度只用于生成监督和事后核验。这个假设在水面、玻璃、细线等难以稳定测距的场合尤其需要重新验证。",
            "Both cameras follow the aircraft’s pitch and roll. The front lens tilts 12° down, the lower lens 90°. Each has a 100° field of view. Their optical centres coincide, so the 22° overlap supplies a consistency check without a stereo baseline. Each camera gets a simulated 12 × 12 grid of range anchors. Noisy visible-column heights come from a separate simulated measurement. Dense depth supplies supervision and post-flight audit only. The ranging assumptions need particular scrutiny over water, glass and thin wires.",
        )
    )
    a.p(
        t(
            "我不把检测框中心当目标。每个框可能同时包住墙面、屋顶和背景。对框内每个合适的采样点，用焦距和主点把像素还原成相机射线。z 是沿光轴的深度，射线长度一般更大。相机外参给出前、右、下，带时间戳的机体位姿再给出东、北、天。",
            "A box can cover the wall, roof and background together. I sample plausible pixels inside it. Focal length and principal point define a camera ray for each pixel. Optical depth z is usually shorter than the along-ray distance. Camera extrinsics give forward, right and down. Timestamped attitude and position then give east, north and up.",
        )
    )
    a.code(
        "p_camera = z × [(u − 239.5)/f, (v − 239.5)/f, 1]\np_body   = R_body←camera × p_camera + t_body←camera\np_world  = R_world←body(t) × p_body + position(t)"
    )
    a.p(
        t(
            "5 米格先筛出候选，再在三维里核对每条射线。五秒内至少要有三个相距不小于 3 m 的机位支持同一候选，每次观测都要落在当前提议点的 2.5 m 内。两台相机同一时刻合计最多一票。融合后的坐标回到触发时刻的机体系。右转指令用的是进入该动作时的航向，确认目标不会指挥飞机直接撞向这栋楼。",
            "A 5 m column nominates a candidate. A 3D check requires at least three poses separated by 3 m within five seconds. Each accepted observation must fall within 2.5 m of the current proposal. The two cameras jointly cast at most one vote per shutter. I transform the fused point back into the body frame at the trigger. The turn is relative to the heading on entry. The building is a visual cue, never a waypoint inside the wall.",
        )
    )
    a.p(
        t(
            f"这条示例分别在线运行了两次，YOLO-World 用 Apple GPU 和 CPU，各次都重新渲染并独立检测。两次的定位差 {r['coordinate_difference_m']:.2g} m，10 Hz 飞行状态逐字节一致。这个数衡量两种运行方式的一致性，不能解读为定位精度。大批量试验先记录未触发前的搜索曝光，按机位、时间和 RGB 摘要校验缓存。触发后由闭环仿真按实际轨迹继续渲染，每个分支单独执行。",
            f"I ran this example twice online, once with YOLO-World on Apple GPU and once on CPU. Each run rendered and detected afresh. The estimated points differed by {r['coordinate_difference_m']:.2g} m. The 10 Hz flight tables were byte-identical. This measures implementation agreement, not absolute localization accuracy. For the larger comparisons I recorded the neutral search exposures and checked pose, time and RGB hashes before reusing any detection. Each controller continued its own closed loop and rendered fresh views after triggering.",
        )
    )
    a.links(
        (t("两镜头采集接口", "Sensor boundary"), "src/bevflight/paired.py"),
        (t("机体坐标变换", "Body transforms"), "src/bevflight/vision/rig_pair.py"),
        (t("投票与融合", "Ray consensus"), "src/bevflight/vision/consensus3d.py"),
    )


def development_rows(t):
    titles = t(
        [
            "图像分支",
            "测距和柱高",
            "加入门控注意力",
            "高分辨率学生",
            "同尺寸蒸馏学生",
            "Small 教师头 †",
        ],
        [
            "Image branch",
            "Range and height",
            "Gated attention",
            "High-resolution student",
            "Distilled student",
            "Small teacher head †",
        ],
    )
    names = [
        "train-image",
        "train-range",
        "train-attention",
        "square/native",
        "square/pupil",
        "square/small",
    ]
    rows = []
    for title, k in zip(titles, names, strict=True):
        data = load("paired/" + k)
        m = data["model"]
        e = data["history"][m["chosen"] - 1]
        stats = e.get("scores", e.get("stats"))
        v = stats["all"]
        if (
            len(m["fit"]) != 16
            or len(m["development"]) != 3
            or v["n"] != 6223861
            or e["score"] != max(q["score"] for q in data["history"])
        ):
            raise ValueError("unexpected development protocol")
        rows.append(
            [
                title,
                f"{m.get('parameters', m.get('trainable_parameters')):,}",
                f"{v['miou']:.2%}",
                f"{v['absrel']:.4f}",
                f"{stats['clean']['miou']:.2%}",
                f"{stats['perturbed']['miou']:.2%}",
                f"{m['export']['bytes'] / 1e6:.3f}",
            ]
        )
    return rows


def perception(a: Article):
    t = a.t
    a.h3(t("先把同一批像素算对", "Start with the same pixels"))
    a.p(
        t(
            "前视像素的深度稍有偏差，落到地面上就可能差一条路。我让小网络在原始深度、两种稀疏测距插值和历史柱高图的第一交点之间学习权重，再留一个连续修正量给坡面和墙面。训练时还要估计这条射线落进 5 m 误差范围的概率。置信度只改变候选排序，没有修改障碍高度或放宽避碰。",
            "A small error in an oblique depth estimate can move a point across the street. A small network learns to weight an initial depth estimate, two sparse range interpolants and the first intersection with recent height columns. A continuous residual handles slopes and walls. A second output estimates the chance that a reconstructed point is within 5 m. That confidence affects candidate ranking. It cannot lower an obstacle or relax collision checks.",
        )
    )
    a.table(
        t(
            "相同三个开发街区，六类前视与下视语义，深度排除测距锚点",
            "Three common development tiles. Six image classes across both cameras. Depth excludes anchors.",
        ),
        t(
            ["修正头", "训练参数", "mIoU", "AbsRel", "常规", "扰动", "ONNX MB"],
            ["Head", "Trainable", "mIoU", "AbsRel", "Clean", "Perturbed", "ONNX MB"],
        ),
        development_rows(t),
    )
    a.p(
        t(
            "† 只列修正头。Small 还要外接 Depth Anything V2 的冻结视觉主干。学生只在训练时读取教师输出。表中未计入共用的相机与柱高网络，也未计入可选的开放词汇检测器。图像分支用于屏蔽修正头里的 BEV 通道，仍收到共用的原始估计。常规和扰动列来自不同片段，不能把差值当作向同一张图加噪的因果效果。",
            "† Each row covers the correction head alone. Small also needs a frozen Depth Anything V2 visual backbone. The distilled student uses the teacher only during training. The common sensor networks and optional open-vocabulary detector are excluded. The image control masks BEV channels in the residual head while retaining shared initial estimates. Clean and perturbed columns cover different clips, so their difference cannot isolate the effect of noise on an identical image.",
        )
    )
    a.p(
        t(
            "我保留了没有带来净收益的结构。第一轮加入门控注意力后，深度误差略降，分割也略降。换成更细的图像输入后，蒸馏学生在分割上略胜从头训练的同尺寸模型，深度则稍差。选型规则固定为六类 mIoU 减去两倍 AbsRel。后面再看实际任务，避免用任务的成败倒推该选哪一个权重。",
            "I kept architectural changes that produced mixed results. In the first comparison, gated attention slightly reduced depth error and segmentation accuracy. At higher resolution the distilled student segmented slightly better than the equally sized model trained from scratch, with slightly worse depth. Selection used six-class mIoU minus twice AbsRel before comparing downstream flights.",
        )
    )
    a.links(
        (t("轻量模型", "Compact head"), "reports/paired/train-range.json"),
        (t("教师预测", "Teacher head"), "reports/paired/square/small.json"),
        (t("蒸馏学生", "Student"), "reports/paired/square/pupil.json"),
    )


def words_table(t):
    sources = [load("paired/water/" + panel + "-vocabulary") for panel in ("first", "next")]
    modes = ("twelve", "three", "separate")
    captions = t(["12 个词", "3 个水体词", "单独查询"], ["12 words", "3 labels", "Single noun"])
    rows = []
    for noun, label in zip(
        ["river", "lake", "swimming pool"],
        t(["河道", "湖泊", "泳池"], ["River", "Lake", "Swimming pool"]),
        strict=True,
    ):
        for mode, text in zip(modes, captions, strict=True):
            records = [data["totals"][mode][noun] for data in sources]

            def total(k, records=records):
                return sum(r[k] for r in records)

            if total("images") != 1920:
                raise ValueError("changed paired frames")
            rows.append(
                [
                    label,
                    text,
                    f"{total('hit')} / {total('positive')}",
                    f"{total('false_box')} / {total('absent')}",
                    total("boxes"),
                ]
            )
    return rows


def vocabulary(a: Article):
    t = a.t
    a.h3(t("一个框足以触发错误的动作", "How one detection can trigger the wrong manoeuvre"))
    a.p(
        t(
            "同一条航线，第一次要求看到湖面左转，第二次只把湖面换成水池。前 18 秒两架飞机的位置和图像一致。第一次在第 18 秒得到湖泊框，七条射线全落在湖上。第二次又飞了五秒，下视相机给出一个几乎覆盖全图的 swimming pool 框，分数只有 0.017。九条射线投回去依然是湖。位置相互吻合，认错的却是名字。",
            "I flew the same approach twice. On one flight I asked for a left turn at a lake. I changed only the noun to pool for the other. Positions and images matched through second 18. The first flight got a lake box, with all seven rays on the lake. Five seconds later the second flight got a swimming pool box covering almost the entire downward image at a score of 0.017. All nine rays still landed on the lake. Geometry agreed while the noun was wrong.",
        )
    )
    a.links(
        (t("切换两次搜索", "Switch between requests"), "web/lake.html?lang=" + a.lang),
        (t("核对词表试验 A", "Vocabulary check A"), "reports/paired/water/first-vocabulary.json"),
        (t("核对词表试验 B", "Vocabulary check B"), "reports/paired/water/next-vocabulary.json"),
    )
    a.p(
        t(
            "问题出在证据怎么数。这组对照要求多机位都确认水体，但其中只要一个机位给出同名框就够了。检测阈值为 0.015，适合收集候选，却让一帧的弱类别借用了六个机位的位置证据。我把这个模式保留下来，另外让小网络判断每个候选像素的水体类别。类别也要得到多机位支持。",
            "The control required multiple poses to confirm water, but only one matching box for the noun. A low proposal cutoff of 0.015 let the weak name borrow location evidence from six poses. I retained this control and added a compact classifier for the water type at each candidate pixel. That version requires support for the name at multiple poses too.",
        )
    )
    a.p(
        t(
            "我还想知道，把河道、湖泊、泳池放在一起查询，词之间会不会互相干扰。从两组各 72 条航线中，每五次曝光取一次，同一时刻的前视和下视都保留。对 1,920 张完全相同的图重复查询。每张图都问到所有类别，模型不会因为任务名称提前得到正确答案。",
            "Could the words compete with each other? I sampled every fifth shutter in two panels of 72 launches, retaining both cameras. I repeated the queries on the same 1,920 images. Every noun was tested on every image, regardless of the request.",
        )
    )
    a.table(
        t("YOLO-World 在相同机载画面上的响应", "YOLO-World responses on identical airborne views"),
        t(
            ["目标词", "词表", "命中图 / 有目标", "误报图 / 无目标", "框数"],
            [
                "Query",
                "Vocabulary",
                "Hits / positive views",
                "False alarms / absent views",
                "Boxes",
            ],
        ),
        words_table(t),
    )
    a.p(
        t(
            "这里用渲染首个可见面和联邦矢量图层交叉核对。96 × 96 采样网格中至少有 16 个目标点才算有目标，框覆盖其中 4 个点才算命中。一个都没有才算无目标。1 到 15 点的模糊画面排除在两项比率之外。图层的 pool 含义比 swimming pool 更宽。画面接近切片边界时还会出现渲染截断。这张表只用来诊断词表响应，不能替代标准检测 AP 或飞行成功率。",
            "I intersected the first rendered surface with Swiss federal vector labels. An image needs 16 target samples on the 96 × 96 grid to count as positive. A hit covers at least four. Zero target samples define absence. Views with 1–15 samples enter neither denominator. The map label pool covers more than swimming pools, and some images include cutoffs at tile edges. These counts characterize vocabulary response. Detection AP and completed flights answer different questions.",
        )
    )
    a.p(
        t(
            "只查河道，669 张正例里也只命中 7 张。单独查泳池时，多命中 11 张正例，同时无目标误报从 4 张增至 113 张。换词能改变输出，无法单靠提示词弥补这个视角和场景的差距。",
            "Even the single river query hit only 7 of 669 positive views. Asking only for swimming pool added 11 positive hits while increasing false alarms from 4 to 113. Wording affects the response. This viewing angle and domain need more than a prompt change.",
        )
    )


def shore(a: Article):
    t = a.t
    summary = load("coverage/shore/pairs/comparison")
    rows = []
    captions = t(
        [
            "巡测与地表联合",
            "地表分类分支",
            "水体专用头",
            "专用头，无邻格扩散",
            "外部航片和地表先验",
        ],
        [
            "Survey and land cover",
            "Land-cover branch",
            "Water specialist",
            "Without spreading",
            "External aerial and cover",
        ],
    )
    for mode, label in zip(
        ("joint", "canton", "specialist", "unspread", "ensemble"), captions, strict=True
    ):
        c = summary["combined"][mode]
        q = c["overall"]
        if q["n"] != 144 or c["safe"] != 288 or c["contacts"]:
            raise ValueError("shore audit changed")
        rows.append(
            [
                label,
                *(c["by_scene"][k]["both"] for k in ("river", "lake", "pool")),
                q["asked"]["pass"],
                q["foil"]["pass"],
                f"{q['both']} / {q['n']}",
            ]
        )
    a.h3(t("一次先行巡测能帮多少忙", "What a prior survey contributes"))
    a.p(
        t(
            "我让检查相机转向候选位置，在同样的两组航线上比较五种先验。这是有先验的云台实验。五种都必须拿到当前画面的三次确认。每个起点先飞一条指定水体的指令，再单改一个名词作为反例。要在真目标处按要求转弯，也要在错误目标前拒绝转弯并停住，才拿到这一分。",
            "In a separate experiment I let an inspection camera steer toward a candidate. Five priors competed over the same two panels. All five still needed three live optical confirmations. Each launch has a positive command and a foil made by changing one noun. A point requires the correct turn on the positive flight and a safe stop without a turn on the foil.",
        )
    )
    a.table(
        t(
            "144 对指令，三类水体各 48 对，均使用可转动的相机",
            "144 request pairs, 48 per water type, with a steerable camera",
        ),
        t(
            ["先验", "河", "湖", "水池", "正例", "反例", "两次都对"],
            ["Prior", "River", "Lake", "Pool", "Positive", "Foil", "Both"],
        ),
        rows,
    )
    a.p(
        t(
            "合计最高的是外部航片和地表先验。它的水池只有 42/48，仍未超过单类 90% 的目标。巡测专用头能通过全部河道对照，水池却容易漏。允许 5 m 邻域支持本来是为了容纳配准误差，有时相邻的不同水体会相互干扰。关掉这项扩散后净增三对。以上数字不能用来代表无外部地图的固定双相机。",
            "The external prior has the strongest total, yet its 42/48 pool score falls short of the per-class 90% target. The specialist passed every river pair but missed pools. A 5 m neighbourhood compensates for registration error and can let nearby types interfere. Disabling that spread gained three pairs on balance. These scores belong to the assisted inspection experiment.",
        )
    )
    a.links(
        (
            t("核对变好与变差的每一对", "Inspect gained and lost pairs"),
            "reports/coverage/shore/pairs/comparison.json",
        ),
        (t("看先验概率图", "Explore the priors"), "web/columns.html?lang=" + a.lang),
    )
