# BEV Flight

**从一段下视画面找到足球场，再把正在执行的航线平滑地接到新目标上。** 这个项目把双相机感知、2.5D 语义高度图、带高度和航向的 A*、轨迹规划与跟踪放进同一个可回放的仿真器。

[English](README.md) · [中文互动博客](https://juliusju572.github.io/bev-flight/) · [English article](https://juliusju572.github.io/bev-flight/en.html) · [27 秒演示](https://juliusju572.github.io/bev-flight/media/flight.mp4) · [实验与复现](EXPERIMENTS.md)

[![苏黎世搜索、目标切换与沿河规控的闭环仿真。影像 ©swisstopo](docs/media/preview.gif)](https://juliusju572.github.io/bev-flight/)

这些想法源自我在小鹏汇天从事感知、规划与控制时的个人积累。本项目依靠回忆、公开地理数据和程序生成场景独立编写，与汇天内部仓库中的实际代码不同。没有使用公司的源码、实验数据、模型权重或内部评测数字。所有结果来自本次个人仿真，观点仅代表我自己。

## 先看飞行

回放可直接在网页上观看，也可以从 [docs/demos](docs/demos) 下载任意 HTML，断网打开。主视图支持拖动旋转、缩放和俯视切换。右侧同步显示前视和下视。点时间轴上的刻度可跳到重规划时刻，页面下方有速度、加速度、加加速度和舒适度曲线。

| 任务 | 建议观察的位置 |
| --- | --- |
| [苏黎世寻找足球场](https://juliusju572.github.io/bev-flight/demos/zurich.html?lang=zh&at=53&feed=rgb&speed=1) | 在 54–56 秒看三次识别、反投影和切换目标。「已观测」显示规划器拿到的地图，「全图真值」显示仿真场景。 |
| [沿河避楼](https://juliusju572.github.io/bev-flight/demos/canal.html?lang=zh&at=12) | 三帧网络先出深度与语义，再由第二段网络修正 BEV。关闭任务规则，对比抄近路和贴河飞行。 |
| [超低空绕障](https://juliusju572.github.io/bev-flight/demos/grove.html?lang=zh&at=13) | 高度锁在 10 米。树木和建筑更高，飞行器只能横向绕过。 |
| [重规划拼接](https://juliusju572.github.io/bev-flight/demos/crossing.html?lang=zh&at=11) · [稳速巡航](https://juliusju572.github.io/bev-flight/demos/comfort.html?lang=zh) | 比较直接切换与 C² 拼接，再看稳速规划怎样减少反复加减速。 |
| [沿河偏好](https://juliusju572.github.io/bev-flight/demos/river.html) · [建筑禁飞](https://juliusju572.github.io/bev-flight/demos/campus.html?view=cost) · [河口长航线](https://juliusju572.github.io/bev-flight/demos/estuary.html) · [越楼](https://juliusju572.github.io/bev-flight/demos/skyline.html) | 比较软代价、硬约束、远场地图记忆和高度选择。 |

## 本地运行

进入仓库根目录，使用 Python 3.10 或更新版本。几何仿真只依赖 NumPy。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
bevflight list
bevflight run --scene river --compare mission --lang zh --out runs/river
```

打开 `runs/river/replay.html`。同目录的 CSV 和 JSON 记录任务设置、逐步状态、控制指令、平滑前后的参考轨迹和每次重规划。对照组有单独的子目录。

```bash
python -m pip install -e '.[city]'
bevflight run --scene canal --mode two-stage --compare mission --lang zh --out runs/canal
bevflight run --scene grove --mode two-stage --compare sensor --lang zh --out runs/grove
python tools/search_city.py --query '找到足球场' --out runs/zurich
python tools/search_city.py --query '寻找林地' --region 282.5 912.5 302.5 302.5 --out runs/wood
```

城市搜索只给扫描范围与短目标词。球场中心和参考掩码没有进入检测器。演示采用独立训练的城市语义模型、仿真测距和中圈标线核验。也可以接入 [YOLO-World](DATA.md#optional-open-vocabulary-detector)。学校仅提供词汇入口，尚未验证识别成功。完整句子的语言理解与多目标组合留作后续工作。

### 在 Mac 上用 GPU 跑一次

```bash
python -m pip install -e '.[vision]'
bevflight run --scene canal --mode torch-bev --device auto --memory-gib 3 --lang zh --out runs/accelerated
```

`torch-bev` 用 PyTorch 跑双阶段感知。自动选择设备时，Apple 芯片优先用 MPS，也可以指定 `--device mps`。规划和几何运算仍在 CPU 上。默认 3 GiB 仅限制当前进程的 MPS 分配。在一台 M4 上，[运河任务实测](reports/devices.json)两段推理的中位耗时由双线程 PyTorch CPU 的 17.80 ms 降到 MPS 的 9.03 ms。整条仿真从 1.44 s 缩至 1.04 s，未计入载入模型和生成回放。

若只想试训练，运行 `python -m bevflight.vision.train_range --quick --device auto --noisy --lr-factor 0.1`。默认用 32 个训练片段做 16 次更新，结束自动删除临时样本。输出在 `runs/quick`，不会覆盖演示权重。[完整实验说明](EXPERIMENTS.md#quick-gpu-check)

## 设计取舍

- **感知**　前视与下视各取三帧。共享四尺度视觉编码器，用门控注意力、位姿对齐和门控差分记忆融合历史，预测语义与光轴深度。第二段网络只读取反投影后的预测证据。两个合成场景 ONNX 图合计 913,660 字节。
- **地图**　世界坐标采用东、北、上。每个 5 米格记录地面、顶高、类别概率和可见性。长航线按机头向前 200 米、向后 100 米、左右各 100 米观测。历史地图在远处按 20 或 30 米块压缩。
- **搜索**　A* 的状态包含平面坐标、高度层、航向和上一段运动类型。斜爬的时间取水平和垂直耗时的较大者。多个可达边界参与比较，未知段只作估价。任务可叠加沿河偏好、建筑指数代价、建筑禁飞和几何禁区。
- **跟踪**　轨迹删点、圆角和平滑后，根据曲率和导数约束定时。重规划时寻找可行的五次曲线桥接，匹配位置、速度和加速度。普通巡航目标为 7 m/s，低空示例为 4 m/s。
- **采集**　[自动采集器](src/bevflight/vision/collect.py) 在 160 张新地图自主飞行，生成 2,718 个双视角片段。采集覆盖转弯、重规划、低净空与制动。测试按整张地图隔离。

## 结果与局限

在 20 张固定地图上，分层启发式和原平面启发式在 18 张可达图上获得相同路径代价，另 2 张均无解。总扩展数降低 88.6%。18 条可达航线的巡航带内时间均值从 17.9% 提至 82.9%。稳速规划本身贡献最大。

在 512 张合成留出目标图上，三帧版干净图 mIoU 为 95.99%，加曝光和噪声后为 86.40%，未达到 90% 的扰动目标。90 个可达闭环任务里，局部理想观测完成 90 个，三帧网络完成 75 个，增加 BEV 网络后完成 69 个。后一种方法改善了逐格指标，也更容易因保守估高停住。详见[逐次实验记录](reports)和[复现命令](EXPERIMENTS.md)。

**仅供仿真研究。** 静态柱体无法表达桥下通行或立体悬挑。已知位姿、简化动力学和合成渲染与实际环境有差距。没有接入实机飞控，没有验证实际空域安全和载人舒适性。

代码使用 [MIT 许可](LICENSE)。苏黎世影像、地形、地表和地图派生数据来自 **©swisstopo**，适用[单独的数据使用条款](DATA.md)。转发演示时请保留署名。
