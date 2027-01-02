# 从一个像素到机体坐标

[English](ONBOARD.md) · [返回项目](README.zh-CN.md) · [37 秒动画](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/Zurich-Onboard-37s.mp4) · [点一个像素](https://juliusju572.github.io/bev-flight/rig.html?lang=zh) · [建筑原始 RGB](https://juliusju572.github.io/bev-flight/onboard/rgb-building.html?lang=zh) · [水面原始 RGB](https://juliusju572.github.io/bev-flight/onboard/rgb-pond.html?lang=zh)

我的指令是“看到建筑物后右转飞行 140 米，再左转飞行 140 米”。它没有给出楼的位置。第 5 秒有两个像素分别来自前视和下视。把它们与先前三个机位对齐，得到一个在机头前方 20.20 m、右侧 4.99 m、下方 18.49 m 的表面点。它触发转向，飞机不会飞进这栋楼。

| 在线仿真 | 机位 | 有框支持的射线 | 前 / 右 / 下 (m) | 事后平均间距 |
|---|---:|---:|---:|---:|
| [建筑，原始融合](https://juliusju572.github.io/bev-flight/onboard/flight.html?paused&view=seen&at=5&lang=zh) | 4 | 5 / 5 | 20.35 / 6.75 / 19.42 | 1.23 m |
| [建筑，自适应融合](https://juliusju572.github.io/bev-flight/onboard/adaptive.html?paused&view=seen&at=5&lang=zh) | 4 | 5 / 5 | 20.20 / 4.99 / 18.49 | 0.55 m |
| [小水面，检测器开启](https://juliusju572.github.io/bev-flight/onboard/lake.html?paused&view=seen&at=10&lang=zh) | 3 | 0 / 3 | 104.14 / −30.26 / 70.48 | 1.20 m |
| 同一小水面，检测器关闭 | 3 | 0 / 3 | 104.14 / −30.26 / 70.48 | 1.20 m |

四行只有两条不同指令。最后一列量的是融合点到每条已选射线在渲染场景中第一个交点的三维距离，再取均值。更换模型后，可能会选同一面墙上的另一个位置。这个量既不能替代固定地标的绝对误差，也不衡量飞行安全。

水面任务很能说明检测和决策的区别。模型在 11 对图上运行了检测，最后只用到第 8、9、10 秒的前视语义和测距。关闭检测器后，10 Hz 飞行日志逐字节一致。右向分量为负，表示目标在左侧。这里的 lake 是 swisstopo 图层中的类别。那片小水面在栅格化后占 77 个连通方格，约 1,925 m²。

## 只用标准库复算

[下载五个离线页面与十次在线记录](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/bev-flight-onboard.zip) · [逐条射线](reports/paired/reprojection.json) · [独立复算程序](tools/check_landmark.py)

使用 Python 3.10 或更高版本。从源码根目录运行前两条命令，无需额外下载。第三条命令检查包中的前五次记录，后五次带原图的记录用文末的 `check_ports.py` 检查。也可以解压后在 onboard 目录运行最后一条命令。第五次记录用 CPU 重跑了自适应建筑案例。

~~~sh
python3 tools/check_landmark.py examples/onboard/building --pixels
python3 tools/check_landmark.py examples/onboard/pond --pixels
python3 tools/check_landmark.py bev-flight-onboard.zip --pixels
python3 check_landmark.py . --pixels
~~~

程序只读 command.json、flight.csv 和 localization.json。它独立计算相机和机体旋转，核对时间、像素是否落在原框内、不同机位的距离、同一时刻的合票以及机体系坐标。运行时无需地图、PyTorch、NumPy 或模型权重。语义和遮挡由另一个[落地后检查程序](tools/live_reprojection.py)用地图复核。

## 有框就能转弯吗

打开[七组相机与轨迹对照](https://juliusju572.github.io/bev-flight/decisions/?lang=zh)。每个页面都可以比较 22 种配置。试着关闭框，放大选中的像素，再点下面的射线行。机体坐标随曝光更新。最右侧航迹从两份飞行日志绘制，没有给 YOLO 提供俯视地图。

- [一次误转](https://juliusju572.github.io/bev-flight/decisions/?case=new_absent-01&lang=zh)发生在第 16 秒。前视的 (357, 337) 落在运动场上，却被 swimming pool 框覆盖。基础版选中的三条射线到各自参考交点的误差都小于 1 米，但它们都认错了地类。自适应融合检查完 36 对图像后停住了。
- [一次漏检](https://juliusju572.github.io/bev-flight/decisions/?case=new_water-01&lang=zh)里，两路图像有水，检测器在整段搜索中没有返回相关框。自适应版也没有确认。使用先前巡测和州地类比例的实验分支在第 24 秒通过三个机位确认了目标。这个结果属于地图辅助。
- [一次确认后的四个动作](https://juliusju572.github.io/bev-flight/decisions/?case=new_four_turns-03&lang=zh)从第 5 秒开始。后续转弯由指令中的相对位移触发。

从源码根目录运行第一行能复算[全部七组对照](reports/paired/decisions.json)。第二行用页面底部下载的 JSON 复算你自己选择的两种配置。两种模式只用标准库。

~~~sh
python3 tools/check_decisions.py
python3 tools/check_decisions.py new_absent-01-comparison.json
~~~

程序复核原框与权重、相机光轴深度、机身姿态、地图格、跨帧合票和最终坐标。原始 RGB 的摘要与 WebP 展示图是两项不同的数据。离线复算依赖日志中的深度和地类，无法仅凭展示图独立验证模型或地图标签。753 条射线来自七次起飞条件下的 154 条配置记录，各版本共享图像，不能作为 154 个独立样本计算泛化率。

## 检测器到底收到什么

1. [仿真相机](src/bevflight/paired.py)从三维场景渲染两张 480 × 480 RGB。两个光心重合，前视下倾 12°，下视下倾 90°。水平和垂直视场各 100°，两路随机身俯仰、偏航与滚转。22° 的重叠视场能交叉核对，不能靠双目视差测距。
2. [独立进程](tools/rig_worker.py)每次读取恰好 1,382,400 字节，顺序是前视、下视。它只看 RGB 和固定的 12 个候选短语。YOLO-Worldv2 返回类别、置信度、框和两张原图的 SHA-256。0.015 是保留候选框的阈值，单个框不能直接触发飞行动作。
3. [图像与局部地图](src/bevflight/vision/rig_fusion.py)另接图像、已知位姿、每相机 12 × 12 稀疏深度锚点和带噪可见柱高。测距由模拟器提供。它是有量程辅助的感知方案。
4. [投影](src/bevflight/vision/rig_pair.py)先还原光轴深度。每个检测框内可以有墙面、屋顶和背景，所以保留单个像素及其来源。 [关联](src/bevflight/vision/consensus3d.py)把估计点配准到同一世界坐标，用 5 m 柱网格提候选，再核对三维距离。五秒内至少三个不同机位，机位间距至少 3 m。每条选中射线的估计点都在同一提议点 2.5 m 内。
5. [动作](src/bevflight/instructions.py)只按规则更新相对航向和位移，原有的重规划、平滑、禁飞区和碰撞检查继续生效。

像素中心坐标从零开始。设 θ 为相机相对机身的下倾角，z 为光轴深度。世界系轴为东、北、天。机体系轴为前、右、下。

~~~text
f = 240 / tan(50°)
x = (u − 239.5) / f
y = (v − 239.5) / f
p_body(t) = z · [cos θ − y sin θ, x, sin θ + y cos θ]
p_world(t) = position(t) + R_world←body(t) · p_body(t)
p_body(now) = R_world←body(now)ᵀ · (fused_world − position(now))
~~~

这组公式假设镜头中心与飞行状态的参考位置重合。一般安装还要加上相机相对机体的平移。原始下视词表测试、可转云台加先验的飞行、固定双相机在线实验有不同的信息边界，成绩分开报告。

## 在本机重飞

在仓库根目录按 [README](README.zh-CN.md) 安装 city 依赖。下面两条在随附街区运行，不启动外部检测器。

~~~sh
bevflight rig --mode dense --columns adaptive --lang zh --out runs/local-rig
bevflight rig-water --temporal --lang zh --out runs/local-water
python tools/check_landmark.py runs/local-water --pixels
~~~

要重跑带检测框的版本，先读[第三方许可说明](THIRD_PARTY.md)。在另一个 Python 环境安装相应包，按上游条款单独取得检测器和 CLIP 权重。下面的示例以 Apple GPU 运行为例。可以把 mps 换成 cpu。

~~~sh
python3 -m venv runs/text-env
runs/text-env/bin/python -m pip install 'ultralytics==8.4.271' \
  'https://codeload.github.com/openai/CLIP/zip/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6'
python tools/fetch_target.py --model world
bevflight rig --mode pair --columns adaptive --device mps --memory-gib 1.8 \
  --weights runs/targets/yolov8m-worldv2.pt --detector-interpreter runs/text-env/bin/python \
  --out runs/rig --lang zh
python tools/check_landmark.py runs/rig --pixels
bevflight rig-water --temporal --device mps --memory-gib 1.8 \
  --weights runs/targets/yolov8m-worldv2.pt --detector-interpreter runs/text-env/bin/python \
  --out runs/pond --lang zh
~~~

首次初始化候选词表时，CLIP 可能需要联网下载。内存参数只限制检测进程使用的 MPS 分配器，其他进程、ONNX、场景和浏览器额外占用内存。用 --tables-only 跳过网页导出。

pair 模式要求最终证据至少有一个框支持。repeat 要求每个用于确认的机位都有框支持。hybrid 允许语义与测距独立确认。dense 不启动检测器。front 和 down 只限制目标识别使用的相机，安全控制器仍保留前视和下视。最终决策看 localization.json 中 proof 的 observations，不要把所有候选框都计为成功。

这份演示只在苏黎世静态仿真中验证，不能用于实飞。地图和影像 ©swisstopo。
## 把输入也交给读者

- [楼前的两路原图](https://juliusju572.github.io/bev-flight/onboard/rgb-building.html?lang=zh)可以逐帧查看触发转弯前的六次曝光。第 5 秒的前视像素为 (282, 357)，下视为 (287, 22)。黄色框和十字线都可以单独关闭。
- [小水面的两路原图](https://juliusju572.github.io/bev-flight/onboard/rgb-pond.html?lang=zh)保留了十一次曝光。右侧列出的射线是事后回看最终决定时找出的证据。早期帧不会提前显示未来的融合点。

我用保存的相机姿态重新渲染这两个案例，逐帧比对了检测器收到的 RGB 摘要。[17 对原图](reports/paired/inputs.json)全部一致。页面每次打开一个时刻，都会将无损数据解压后重新计算两张原图和整对输入的 SHA-256。浏览器若不能独立计算，页面会明确提示。每个下载文件都是连续的 1,382,400 字节，先前视后下视。可以用 `np.fromfile(path, np.uint8).reshape(2,480,480,3)` 读取。

### 如果两个相机都看见了，必须都投票吗

一次同步曝光只算一个机位。视野重叠时两张图可以各贡献一条射线。下表是换用表面预测头后的[五次在线重飞](reports/paired/locate.json)，与开头是同样的两个起点。三条建筑记录只用了前视射线，后两条水面记录明确使用巡测和州地类辅助。五次都在拍摄时直接保存输入，并在飞行结束后重新渲染逐字节复核。

| 识别版本 | 触发 | 有效框支持 | 融合点的前 / 右 / 下 (m) | 平均三维间距 |
|---|---:|---:|---:|---:|
| Compact · dense | 5 s | 0 / 4 | +22.34 / +11.43 / +11.57 | 1.44 m |
| Compact · pair | 5 s | 4 / 4 | +22.33 / +11.45 / +11.57 | 1.44 m |
| Small · pair | 5 s | 4 / 4 | +21.91 / +10.87 / +11.43 | 1.13 m |
| Compact · hybrid · context | 6 s | 0 / 3 | +140.19 / −28.23 / +69.79 | 2.11 m |
| Compact · dense · context | 6 s | 0 / 3 | +140.19 / −28.22 / +69.82 | 2.09 m |

这里有一个容易混淆的细节。水面重飞第 3 秒的框按像素在框内的位置加权后为 0.01477，略低于 0.015，所以有效支持计数是零。连续权重仍然参与点融合。关掉检测器，结果移动了 3.8 厘米。开关前后，第 6 秒都触发右转，后续飞行状态文件完全相同。开头第 10 秒的案例用的是另一版模型，两个案例的差别不能单独归因于巡测先验。

### 保存自己这次的前视与下视

按上面的步骤装好依赖。第二、第三条飞行命令需要检测器，第三条还需要在主环境安装 `.[vision]`。选择 Small 会额外加载冻结的图像主干。紧凑版默认用整帧重新估计的归一化统计量，Small 版保留训练时的裁剪统计量，均按开发集同一目标选择。可用 `--frames` 和 `--crops` 对调。每个使用 MPS 的进程各自限制显存分配，两个进程共享的物理内存还要容纳场景、运行库与其他程序。

~~~sh
bevflight locate --mode dense --save-rgb --tables-only --out runs/rgb-only
python tools/check_landmark.py runs/rgb-only --pixels

bevflight locate --mode pair --device mps --memory-gib 1.6 --save-rgb \
  --weights runs/targets/yolov8m-worldv2.pt --detector-interpreter runs/text-env/bin/python \
  --out runs/rgb-boxes

python tools/fetch_encoder.py --size small
bevflight locate --mode pair --device mps --memory-gib 1.6 --save-rgb \
  --small runs/base/small.safetensors --weights runs/targets/yolov8m-worldv2.pt \
  --detector-interpreter runs/text-env/bin/python --out runs/rgb-small

bevflight locate --named --prior context --mode dense --save-rgb --out runs/rgb-assisted
python3 tools/check_ports.py bev-flight-onboard.zip
~~~

打开输出目录下的 `cameras.html`。原始文件在 `rgb/`，检测器输出、输入摘要、模型来源和最终证据在 `localization.json`。不指定 `--prior` 时不加载旧巡测。`--prior patrol` 使用巡测预测，`--prior context` 额外使用州地表覆盖。先验只对已经观测到的候选作筛选和调权，不能填补缺失机位，也不能授予飞行许可。末行命令只需 Python 标准库和[离线核验包](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/bev-flight-onboard.zip)。

### 让下视接住刚才前视看到的岸线

这两个命令都使用首阶段图像深度和语义，再投影到世界系的 5 m 格。第一条只看本次飞行，使用过去五次曝光的语义概率。第二条请求一个水体细类，明确启用旧巡测和州地表图辅助。它们都没有启动检测器。换用 `--mode hybrid` 时需按上文补充权重和解释器参数。

~~~sh
bevflight locate --registration temporal --mode dense --save-rgb --out runs/eyes-five
bevflight locate --reader level --named --registration temporal --prior context \
  --mode dense --save-rgb --out runs/eyes-bank
~~~

`--registration geometry`、`current`、`temporal` 分别关闭新增光学分支、只投当帧、最多投五帧，基础几何都保留五帧。默认定位器使用表面预测。`level` 另用局部测距估算水面，把识别层和碰撞层分开。树下能看见水时，树冠仍是障碍。[实现](src/bevflight/vision/water_level.py) · [开发集对照](reports/paired/registration/temporal.json) · [新区结果](reports/transfer24/onboard/columns/comparison.json)

比较不同模式时，请同时核对 `external_prior`、输入摘要、`proof`、实际是否转向与安全退出。新区的固定双相机主对照不接先验。目标缺席时正确停下是成功的负例，不能记作成功识别。
