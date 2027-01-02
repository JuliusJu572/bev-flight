# BEV Flight · 2.5D 空中导航与规控

[English](README.md) · [交互博客](https://juliusju572.github.io/bev-flight/) · [中文报告](REPORT.zh-CN.md) · [图文 PDF](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/BEV-Flight-zh.pdf) · [69 条航线](https://juliusju572.github.io/bev-flight/routes.html?lang=zh) · [下载 v0.2.0](https://github.com/JuliusJu572/bev-flight/releases/tag/v0.2.0)

给一架飞机起点、终点和“尽量沿河飞”的规则，让它边看边决定在哪里拐弯。点击下方动画，可以从飞机背后看预测的立体 BEV，也可以切到前视和下视，逐次回放 A* 为什么改道。

[![苏黎世三维仿真中的飞行、感知与重规划。地图与航片 ©swisstopo](docs/media/preview.gif)](https://juliusju572.github.io/bev-flight/?demo=bend#lab)

> 这是我根据个人回忆重新做的仿真项目。按我的记忆，当时在小鹏汇天参与的内部版本使用了国内多个地区的高精地图和配套三维 Mesh，在那批数据上的复杂任务成功率超过 80%。这个数字缺少可在此复核的完整日志和评测口径，仅交代背景，不代表公司披露。公开版重新实现了代码、训练和评测，没有使用公司的代码、地图、模型权重或飞行日志。苏黎世结果与当时的内部结果不能直接比较。

**用一分钟看完一趟飞行**　[48 秒闭环仿真剪辑](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/Zurich-3D-1080p.mp4) · [27 秒三维城市漫游](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/Zurich-City-Tour-1080p.mp4)

第一段来自规划和跟踪日志，第二段用虚拟相机展示三维场景。交互回放里可以切换实测地形、预测、代价图和风险带。原始画面来自仿真相机。

## 检测器从哪里看到这栋楼

[37 秒看两台相机](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/Zurich-Onboard-37s.mp4) · [逐像素推导与重飞](ONBOARD.zh-CN.md) · [建筑原始 RGB](https://juliusju572.github.io/bev-flight/onboard/rgb-building.html?lang=zh) · [水面原始 RGB](https://juliusju572.github.io/bev-flight/onboard/rgb-pond.html?lang=zh)

[停在第 5 秒的建筑案例](https://juliusju572.github.io/bev-flight/onboard/adaptive.html?paused&view=seen&at=5&lang=zh)里，YOLO-Worldv2 看的是机载前视和下视 RGB。程序用深度、机身姿态和 5 m 的局部地图，把四个机位的五条射线对齐。此刻墙面在机头前方 20.20 m、右侧 4.99 m、下方 18.49 m。这个点触发右转。[第 10 秒的小水面案例](https://juliusju572.github.io/bev-flight/onboard/lake.html?paused&view=seen&at=10&lang=zh)则只用到了前视语义和测距。两个相机共用光心，测距来自仿真传感器。

用 Python 3.10 或更新版本复算这两次定位，读取随仓库附带的日志即可。

~~~sh
python3 tools/check_landmark.py examples/onboard/building --pixels
python3 tools/check_landmark.py examples/onboard/pond --pixels
python3 tools/check_decisions.py
~~~

在[七组双相机对照](https://juliusju572.github.io/bev-flight/decisions/?case=new_absent-01&lang=zh)中，可以换识别方案、隐藏检测框、点击像素，再核对机体系的坐标。有一次三条射线都落得准，模型却把运动场认成了游泳池。最早的正射影像词表测试单列。只有明确标注的地图辅助实验才把巡测或公开地类用于后续决策，检测器始终只接收图像和候选词。

## 把同一套方法带到新街区

[逐趟对照 648 条任务](https://juliusju572.github.io/bev-flight/missions/?panel=transfer&case=road-18&lang=zh) · [下载新区原始轨迹](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/bev-flight-transfer-traces.zip) · [复核三个分母](tools/check_panel.py)

在训练和选型之外的三个苏黎世片区，分别测试能否完成航线、看懂地标、分清相似的名词。360 条航线分 15 类，720 个起终点相距至少 25 m。每类各有 8、12、20 m/s 三种巡航目标，分别跑 8 条。

| 实验 | 本版实测 | 如何解释 |
| --- | --- | --- |
| [有终点航线](reports/missions/transfer.json) | 局部 **326/360**，巡测辅助 **354/360** | 两种方案都使用机载复核。辅助版额外使用旧巡测高程，走廊任务还能参考结合州地类的预测。含拒飞和连续航迹复核。两组均无碰撞和禁区侵入。 |
| [无终点的双相机指令](reports/transfer24/onboard/columns/comparison.csv) | **143/168** 完成，**138/168** 通过严格定位复核 | 不使用巡测图。116 条严格正例中，68 条有框支持，48 条仅靠稠密感知，另有 22 条正确停车的负例。关框后严格总数相同，有两得两失。 |
| [同一起点换水体名词](reports/transfer24/water/transfer-temporal.json) | **24/72 对** | 同时要求识别指定水体、换成缺席的水体时不误转。河、湖、池的细分类仍是主要弱点。 |

在共同到达的 355 条航线上，巡测辅助将每公里偏航反转（≥10°）从 4.27 次降到 2.95 次，改线从 8.20 次降到 7.94 次。换线处参考位置、速度和加速度连续。沿路任务 [road-18](https://juliusju572.github.io/bev-flight/missions/?panel=transfer&case=road-18&lang=zh) 飞到了终点，但只有 77.86% 的路程在走廊内，因此未通过。仅预定主方案和完成的对照计算整组结果。[复测区 288 条](reports/missions/review.json)用于开发，单列。

## 先选一个问题

| 想看什么 | 打开后可以做什么 |
| --- | --- |
| [道路断开时怎样选路线](https://juliusju572.github.io/bev-flight/courses/road.html?lang=zh&at=24&view=seen&paused) | 比较两条都到达终点的航迹。10 m 偏好带内概率连续计价，20 m 的验收标准保持不变。 |
| [为什么越飞越远](https://juliusju572.github.io/bev-flight/courses/barrier.html?lang=zh&at=45&view=seen&paused) | 两架飞机从第 45.8 秒开始分开。比较树冠两侧的直线距离和[绕行距离](reports/extended/control/barrier.json)。 |
| [换个模型看同一条街](https://juliusju572.github.io/bev-flight/forecast/?lang=zh) | 在 24 个街区切换 13 种预测与三种曝光，拖动分界线，点开 5 m 格子里的概率。 |
| [像素怎样触发转弯](https://juliusju572.github.io/bev-flight/decisions/?lang=zh) | 七组双相机实测对照。按机位核对框、像素和三维位置，下载当次选择的原始数据。 |
| [弯道前为什么只减速一次](https://juliusju572.github.io/bev-flight/courses/sight.html?lang=zh&at=46.8&view=seen&paused) | 在同一视角切换两种策略，对照一次调速和 19 次规划更新的飞行。 |
| [沿河看 91 次，改线几次](https://juliusju572.github.io/bev-flight/courses/bend.html?lang=zh&at=24&view=seen&paused) | 逐秒分辨蓝色放行段和红色停车备选段。查看速度、航向和路线长度。 |
| [定高飞行怎样绕过树冠](https://juliusju572.github.io/bev-flight/courses/recovery.html?lang=zh&at=28&view=seen&paused) | 切换同一起点的两次到达，再看[包括超时的 8 次记录](reports/extended/control/recovery.json)。 |
| [前面有楼，能否低空绕过去](https://juliusju572.github.io/bev-flight/?demo=grove#lab) | 锁定高度，切到风险带，查看飞机怎样从树冠和楼群之间穿过。 |
| [沿河为什么走了回头路](https://juliusju572.github.io/bev-flight/#results) | 对照同一起点的两条实测航迹，检查进度修正的触发时刻。 |
| [目标坐标未知怎么办](https://juliusju572.github.io/bev-flight/?demo=stadium#lab) | 看下视相机如何发现跑道、连续确认位置并改飞目标上方。 |
| [说出目标名称能飞过去吗](https://juliusju572.github.io/bev-flight/targets.html?lang=zh) | 在同一组 100 张下视图上对照 CLIP 和 YOLO-World。另有[七次文本搜索](reports/grounding-check.json)，包括只换目标词的反例。 |
| [换线时会不会突然加速](https://juliusju572.github.io/bev-flight/?demo=crossing#lab) | 在相同任务上切换拼接方案，逐段检查速度、加速度与加加速度。 |
| [同样飞六趟，怎样补齐少数类](https://juliusju572.github.io/bev-flight/sorties.html?lang=zh) | 并排看 6 对自动采集航线，核对相机输入、运动场标签和跨街区训练结果。 |
| [照片里的屋顶是哪一个格子](https://juliusju572.github.io/bev-flight/collect.html?lang=zh) | 切换五路相机，点选像素，读出深度、弱语义标签和反投影坐标。 |
| [看到楼就右转，再左转](https://juliusju572.github.io/bev-flight/changes.html?case=roof&lang=zh) | 从同一起点出发，比较没有确认目标时的停车位置和连续三次确认后的转弯位置。 |
| [哪一条路才是指令中的路](https://juliusju572.github.io/bev-flight/cues.html?case=north-road-08&lang=zh) | 在航片上切换四种先验与核对方法，查看实际误认的岔路、逐次投票和位置误差。 |
| [同一段弯河飞快些会怎样](https://juliusju572.github.io/bev-flight/speeds.html?case=bend&lang=zh&v=20) | 对齐 8、12、20 m/s 的三次试飞，读轨迹、速度和偏航变化。[机体约束的依据](AIRFRAME.md) |
| [看到地标的那一刻发生了什么](https://juliusju572.github.io/bev-flight/districts.html?trial=t-water-04&lang=zh) | 在 408 次飞行中按任务、速度、结果筛选，打开任一时刻的三维回放。 |
| [换个轻量模型会改道吗](https://juliusju572.github.io/bev-flight/trials.html?case=relief-05&lang=zh) | 逐条检查另 96 对航线。拖动时间轴，查看两架虚拟飞机在同一秒飞到了哪里。 |
| [推理和 A* 各要多少时间](https://juliusju572.github.io/bev-flight/runtime.html?lang=zh) | 按运行设备、数值格式和相机配置比较，区分权重体积、运行时内存和真实执行精度。 |
| [想换一个终点](https://juliusju572.github.io/bev-flight/plan.html?lang=zh&case=grove) | 在地图上拖动起终点，添加巡检点、禁飞区或代价规则，导出 JSON 在本机重飞。 |

[三维自由漫游](https://juliusju572.github.io/bev-flight/city.html?lang=zh)覆盖 53 km²。[六个仿真数据包](DATA.md)合计 98 块各 1 km² 的地图，其中 51 块也在网页漫游区。实测建筑提供墙体和屋顶，地形、航片和树冠估计补齐街区。五个核心区可显示 10 cm 航片。训练和感知用 50 cm 航片。侧墙材质和树木细节是程序生成的。另外预留 8 个带人工水池的街区，仅验证采集。[比较画质](https://juliusju572.github.io/bev-flight/media/compare.html?lang=zh) · [数据来源与变换](DATA.md)

## 本机跑一趟

下载[本地运行包](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/bev-flight-0.2.0-local.zip)，解压后进入 `bev-flight-0.2.0`。它包含源码、五个演示街区、任务文件与便携模型。只想看回放时可以下载[离线图集](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/bev-flight-0.2.0-viewer.zip)，按其中的 `START.txt` 启动。

在 macOS 或 Linux 上使用 Python 3.10 及以上版本和支持 OpenGL 3.3 的环境。已用 Python 3.12 实测。

~~~sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[city]'
bevflight zurich --scene grove --profile portable --lang zh --out runs/grove
~~~

打开 `runs/grove/replay.html` 就能离线查看。目录内还有任务、指标、逐次重规划事件和三轴平顺性曲线。编译器可用时，`python -m pip install ./accelerators/rays` 可加速几何和搜索。

~~~sh
bevflight zurich --scene bend --compare corridor --lang zh --out runs/river
bevflight zurich --mission examples/missions/stadium.json --lang zh --out runs/stadium
~~~

### 用前视和下视找目标

`rig` 使用固定的机载前视和下视。下面这组命令用随附的像素模型和仿真测距，不需要外部检测器。需要 YOLO-Worldv2 检测框时，按[双相机复现说明](ONBOARD.zh-CN.md)切换到 `--mode pair` 并提供权重。

~~~sh
bevflight rig --mode dense --columns adaptive --lang zh --out runs/local-rig
bevflight rig-water --temporal --lang zh --out runs/local-water
python3 tools/check_landmark.py runs/local-water --pixels
~~~

### 重飞有终点的航线

这五条航线都能从源码包重飞。后四条使用另附的四块三维地图。模拟器用三维场景生成观测，规划器可参考之前自动巡测得到的带噪高度记录。对照版超时也会留下完整的回放和日志。

这里使用与评测一致的原生纹理统计扩展，需要 C 编译器。

~~~sh
python -m pip install ./accelerators/rays
bevflight course --perturb --method repair --compare local --lang zh --out runs/bend
bevflight course --case transfer/low-16 --map-root examples/transfer \
  --method elastic --compare repair --lang zh --out runs/gap
bevflight course --case transfer/low_gate-03 --map-root examples/transfer \
  --method sightline --compare elastic --lang zh --out runs/blind
bevflight course --case review/road-24 --map-root examples/east \
  --method link --compare passage --lang zh --out runs/road
bevflight course --case review/low-18 --map-root examples/valley \
  --method connected --compare elastic --lang zh --out runs/trees
~~~

### 对照有地图辅助的搜索

下面是另一组实验。`survey` 使用可转动的检查相机和航拍先验。第二条命令让飞机发现建筑后右转飞 140 m，再左转飞 140 m。可以从[示例](examples/zurich/survey.json)复制一条请求，修改搜索航向、范围和短句，再用 `--request` 传入。

~~~sh
bevflight survey --list --lang zh
bevflight survey --case building-01 --lang zh --out runs/roof
bevflight survey --case water-01 --cover examples/zurich/survey-map \
  --registration examples/zurich/registration/registration.onnx --topology --out runs/water
bevflight zurich --scene bend --speed-cap 9 --compare speed-cap --lang zh --out runs/pace
~~~

默认便携版加载四个 ONNX 文件，合计约 2.02 MiB，默认在 CPU 上运行。五路相机共享同一个图像网络。带测距融合头的前向计算实际用到 **437,889 个训练参数**。这个数不包括地图、渲染器和运行库。另一个选项把四向平均换成单次推理和门控融合，使用 **545,560 个训练参数**。下列配置的四个 ONNX 文件合计 **700,949 字节**。FP8 用来存放部分权重，运算会解码到较高精度。下面两项加速使用复用的投影和原生纹理统计。

~~~sh
python -m pip install ./accelerators/rays
bevflight zurich --scene grove --profile portable \
  --deploy examples/zurich/deploy/portable-fp8fit-r1 \
  --fusion examples/zurich/fusion/fp8fit.onnx \
  --reuse-scan --fast-texture --lang zh --out runs/compact
~~~

要在 Apple 芯片上跑 Large 版，另装 PyTorch 并获取外部编码器。

~~~sh
python -m pip install -e '.[vision]'
python tools/fetch_encoder.py --size large
bevflight zurich --scene grove --profile large --device mps --memory-gib 3 --lang zh --out runs/large
~~~

这里的 3 GiB 限制的是 PyTorch 的 MPS 分配器。整机统一内存还包括模型加载、CPU 数组、渲染器和浏览器。Small、Base、Large 的可选编码器需要分别下载。[权重来源与使用条件](THIRD_PARTY.md) · [训练、复测与资源用量](EXPERIMENTS.md)

## 为什么用一张会更新的地图

这套方案假设一架飞机在以静态障碍为主的场景里飞行。建筑和岸线在相邻几帧里通常保持原位。把多次观测对齐到同一个 5 m 方格，可以利用飞过不同位置后补充的证据。训练只需要带几何和标签的相机片段，不依赖飞手的操作示范。改变任务偏好时可以单独改规划规则。

1. [感知](src/bevflight/vision/urban.py)先估计像素语义和深度，再结合相机位姿、稀疏深度及带噪测高预测地面、顶高和六类概率。局部观测按机头方向向前 200 m、向后 100 m、两侧各 100 m，遮挡处仍然未知。
2. [地图](src/bevflight/memory.py)融合最近五次观测，记录类别分布、顶高均值、离散程度和测高区间。近处保留 5 m 栅格，远处合成 20 m 块。
3. [规划](src/bevflight/planner.py)在高度层、航向和进入速度类型上做加权 A*，比较多个已知边界点。未知段只用于估价。接触和明确禁飞属于硬约束。障碍外扩 **5 m 是可穿越的风险带**。沿河和建筑退让使用概率代价。
4. [平滑拼接](src/bevflight/stitch.py)在旧轨迹与新轨迹之间检查五次多项式过渡。[巡航与舒适度](src/bevflight/comfort.py)分别考虑前向、侧向、垂向运动。跟踪器在 10 Hz 的质点仿真里执行，感知以 1 Hz 更新。

## 怎样读成绩

- [主评测](reports/urban-results.json)在五块苏黎世开发地图上运行。Large 完成 **96/96**，8 类各 12/12。另有 **15/15** 次负例符合预期，合计未检出碰撞。40 次进入风险带的任务均完成，带内里程占 6.36%。目标巡航 8 m/s，按标准机体限速运行时有 10 次超出旧评测额外规定的 9 m/s，峰值 9.57 m/s。原表保留了这 10 个标记。每条路线重复三次，结果存在相关性。
- 原七类中有一条完全封闭的路线。保留这三次起飞并计作未到达，得到 **81/84**。修订版将它们作为无路测试，并补一条连通路线。[图集](reports/demo-catalog.json)、12 次关闭沿河偏好的对照和[跨街区飞行](reports/transfer-flights.json)均单列。
- [八块留出区的感知检查](reports/urban-reserve.json)按相同可见格比较。在干净图像上，Large 的五帧 BEV mIoU 为 **61.57%**，顶高平均绝对误差从单帧的 **0.2809 m** 降至 **0.1895 m**。各街区差异较大，运动场一类仍弱。
- [16 个额外街区的五帧评测](reports/fusion/transfer.json)包含 192 段、1,344 个机位。相同扰动下，五帧 BEV mIoU 由 Lite 的 **53.83%** 到单方向 FP8 fit 的 **64.73%**，Large 为 **63.38%**，四向平均的 Portable 为 **64.94%**。这里同时改变了相机数量和模型结构。FP8 fit 在[八类主任务](reports/fusion/flights/fp8fit.json)完成 **95/96**。唯一漏项到达终点，但只有 40.15% 的航程贴近水体，未达到 80%。
- [120 条街区任务](reports/districts/view.json)有 240 个不同的起终点。机载基础版通过 **107/120**。仅给其中 24 条沿路、沿河任务加上从航片预测的连通性先验后，整组通过 **120/120**。[扩展组](reports/expansion/tasks.json)另有 192 个不同的起终点。使用相同的先验条件，Lite 和 FP8 fit 各通过 **96/96**。先验不提供可飞高度。
- [早期 21 次未到达逐例分析](FAILURES.zh-CN.md)保留原失败与反事实探针。旧版可达场景从 69/90 恢复到 90/90。它是独立回归测试。
- [自动采集](reports/collection.json)从 19 个训练街区获得 285 个时刻、1,425 张图，包含一次超时。该批数据在选型后采集，供读者复用。

**适用边界**

这套仿真给定相机标定、位姿和有界测距。楼被误认成树时，几何障碍仍可能被绕开。持续低估整片障碍时，软代价不保证避碰。主任务的搜索器只支持红土网球场和跑道体育场。当年未实现语言层，本版用中英文限定句式表达条件和相对转弯。开放词汇检测另做验证，不能据此声称能理解任意语言任务。没有飞控硬件接口、风场或适航验证，演示航线不能用于实飞。

## 许可与署名

自 v0.2.0 起，原创部分按[自定义非商业源码可用许可](LICENSES/zh-CN.md)发布。禁止军事用途和[为 Claude 训练](DECLAUDE.md)。分发或对外提供网络服务时，须按相同许可提供该版本对应源码。条款未经律师审核。v0.1.0 已授出的 [MIT 权利](LICENSES/MIT-v0.1.0.txt)继续有效。地图与航片 **©swisstopo**。部分地表覆盖来自 **GIS-ZH, Kanton Zürich, Amtliche Vermessung**。外部模型、数据和依赖保留各自条款。
