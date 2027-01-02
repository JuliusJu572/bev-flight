# Reproducing BEV Flight in Zürich · 复现实验

[English report](REPORT.md) · [中文实验报告](REPORT.zh-CN.md) · [Data and attribution / 数据来源](DATA.md) · [Release files / 发布包](https://github.com/JuliusJu572/bev-flight/releases/tag/v0.2.0)

These instructions cover the public simulation reconstructed from memory. The original XPENG AEROHT data, software and evaluation are unavailable here. All measurements below use the released reconstruction. The earlier [v0.1.0 recipe](https://github.com/JuliusJu572/bev-flight/blob/v0.1.0/EXPERIMENTS.md) belongs to a separate regression suite.

这里复现的是根据回忆独立编写的公开仿真。原内部系统的地图、代码和评测均未引入。下列实验数字只对应本仓库。先看 [README](README.zh-CN.md) 跑一个案例，再选择需要的章节。检查日志、跑演示、训练模型彼此独立。

| Goal / 目标 | Inputs / 准备 | Start / 入口 |
| --- | --- | --- |
| Check the published figures / 复核数字 | Local source bundle / 本地运行包 | [Audit](#audit) |
| Fly a new mission / 重飞航线 | Same bundle, OpenGL 3.3 / 运行包和图形环境 | [Challenge](#challenge) |
| Compare the camera stacks / 比较感知 | Five built-in tiles or 42-tile archive / 内置地图或处理包 | [Perception](#perception) |
| Train on simulated flights / 自动采集与小步微调 | 19-sortie sample or 42 tiles / 自动采集样本和地图 | [Collection](#collection) |
| Rebuild checkpoints / 重训 | 42 tiles and selected encoders / 处理包及所选编码器 | [Training](#training) |
| Search by name / 按名称搜索 | Separate optional models / 单独获取模型 | [Search](#search) |
| Rebuild the site / 重建网页 | Full checkout / 完整仓库 | [Publication](#publication) |

## Setup

Use Python 3.10 or newer. The recorded runs used Python 3.12.13 on Apple M4 with 24 GB shared memory, NumPy 2.6.0, ModernGL 5.13.0, Pillow 13.0.0, ONNX Runtime 1.32.0 and PyTorch 2.16.0. These identify the recorded environment. Version ranges for installation are in [pyproject.toml](pyproject.toml). The examples below use a POSIX shell at the project root.

~~~sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[city,dev]'
python -m pip install ./accelerators/rays
mkdir -p runs
~~~

The C extension is optional. A Linux server needs OpenGL with an EGL implementation. CI uses Mesa with `libegl1` and `libgl1-mesa-dri`. For neural training or external encoders, add `python -m pip install -e '.[vision]'`. Only exporting new ONNX files needs `.[export]`. Download optional weights only after checking [their terms](THIRD_PARTY.md).

Apple 芯片使用 `--device mps --memory-gib 3`。本次所有训练和 Large 主评测每次只开一个 MPS 进程。3 GiB 限制 PyTorch 分配器，CPU、渲染器、驱动和浏览器也用统一内存。训练批量为 2 或 3，按需读取样本。内存紧张时先将训练批量减到 1，并单独记录为不同配置。CUDA 和 CPU 可用 `--device cuda`、`--device cpu`，此处的 MPS 限额对它们不生效。运行时和驱动差异可能改变图像、权重和闭环轨迹。

The 3 GiB budget limits the MPS allocator only. Run one MPS process at a time. Host arrays, the renderer, driver and browser also occupy shared memory. Smaller batches change the experiment. CUDA and CPU are alternative PyTorch devices with separate memory management. Expect numerical variation between renderers and backends.

## Audit

These checks use stored evidence without retraining or flying. They verify the selection record, task identities, candidate denominators, paired controls, motion bounds and confusion matrices. A failed check exits with an error. Run `python -m pytest -q` for the installed capabilities. The full test matrix includes optional vision and geodata dependencies.

以下命令直接复算已发布的实验数字。请保留原始 `reports/`，把自己的输出写到 `runs/`。单元测试根据安装的可选依赖跳过缺失模块。

~~~sh
python tools/check_selection.py
python tools/check_panel.py
python tools/check_landmark.py examples/onboard/building --pixels
python tools/check_landmark.py examples/onboard/pond --pixels
python tools/check_decisions.py
python tools/city_scores.py --governor reports/governor/large --out runs/checked.json
python tools/compare_profiles.py --out runs/compared.json
python tools/audit_stress.py --out runs/fault-check.json
python tools/verify_regression.py --out runs/early-regression.json
python -m pytest -q
~~~

The selector verifies all 26 original digests. Five source files changed during later experiments. [Their archived versions](reports/selection-source/src/bevflight) match the original selection record byte for byte. The check runs the original selector in a temporary tree. The separate 24 km² transfer protocol verifies 360 files directly in the current checkout. The historical ungoverned flights include ten flags under a 9 m/s comparison limit. The command above retains those flags and checks the matched run that actually enforced this additional limit.

早期选型的 26 份输入里有 5 份源码在后续实验中发生了变化，选型检查会读取当时留存的原件并核对全部摘要。新区实验使用独立记录，直接校验发布版的 360 份输入。原始飞行在附加的 9 m/s 限制下有 10 个超速标记。上面的命令同时检查原始结果与实际启用限速器的配对结果。

The [early 21 failures](FAILURES.md) are replayed from a fixed historical matrix with a different simulator. Their error attribution comes from one-at-a-time substitutions at the failed decision. The recovery retains the old constraints. The early hard-offset trial in [the archive](reports/ablations/risk-band/hard-offset.csv) is also historical. Its scorer `check_zurich.py` is frozen for that archive.

[早期 21 次失败](FAILURES.zh-CN.md)有独立清单和原判据。高度证据、语义证据和误报警分别检查。当前苏黎世版本用 `verify_flights.py`，5 m 只影响代价，不能用旧版检查器给新版判分。

## Challenge

The main [manifest](reports/urban-tasks.json) contains seven positive families of four paths and three launches each, twelve empty surveys and three disconnected launches. A separate [bend manifest](reports/urban-bends.json) adds four harder corridors, three launches and a matched no-follow comparison for each. There are **96 positive trials, 15 negative controls and 12 policy comparisons** per profile. Repeated launches are correlated. The 69 gallery routes are illustrations drawn from the same development geography. Do not pool them with trials.

正向任务共八类。每类四个任务，各有平飞、静止带偏航、偏航加图像扰动三种起步。要求每类和总体都超过 90%，所以每类至少通过 11/12。主评测同时检查 15 个负例、碰撞、越界和动力学限制。初版清单中一条屋顶禁飞任务的起点被禁区围住，保留三次拒飞测试，正向组补一条可达路线。按原七类清单计算的结果也保留在 `original_including_disconnected`。开发地图参与过调参，闭环分数不能解释成跨城市成功率。

- Arrival requires a one-second hold inside 1.75 m at a speed of at most 0.65 m/s. The budget is 210 s, except for the declared 260 s fourth search. Fixed-altitude tolerance is 0.1 m. Relief tasks change height by at least 50 m.
- A water corridor needs at least 80% of flown distance within 20 m of water. Bends have a straight-chord share below 70%. Removing the water preference retains the building cost.
- Roof bans and boxes are explicit all-altitude exclusions. Each direct chord in these families intersects the fence. Contacts are disallowed. The 5 m proximity band is traversable.
- Patrols complete every waypoint. Searches require a lock and a horizontal error of at most 10 m to an independent landmark. A vacant survey ends without a lock. A disconnected mission must report `no_path` after moving less than 12 m.

The following commands run the entire five-camera Portable version. For a fast check, add `--include fixed-1-level` to the first command and skip the full-matrix checks. The browser player can also show an individual flight through `bevflight zurich --scene grove --profile portable --out runs/grove`.

~~~sh
python tools/score_zurich.py --models examples/zurich/compact --refine examples/zurich/mesh --surround --context --device onnx --out runs/portable/urban-flights.csv
python tools/score_bends.py --profile portable --out runs/portable/urban-curves.csv
python tools/verify_flights.py runs/portable/urban-flights.csv --out runs/portable/checked.json
~~~

For Lite, remove `--refine examples/zurich/mesh --surround --context` and use `--profile lite` with a different output directory. Lite processes front and nadir only. Portable uses five cameras, the range modules and four rotated BEV passes. Both use the same compact image weights. Large uses the adapted transformer with the same range stack.

五路便携版和两路 Lite 都使用 ONNX。Lite 还省去了测距融合头与四次旋转，因此这组对照不能把所有差异归结为相机数量。Large 主评测按以下命令重跑。对比小模型时，任务清单、阈值和地形保持相同。

~~~sh
python -m pip install -e '.[vision]'
python tools/fetch_encoder.py --size large
python tools/score_zurich.py --models examples/zurich/large --encoder runs/base/large.safetensors --refine examples/zurich/mesh --surround --context --device mps --memory-gib 3 --out runs/large/urban-flights.csv
python tools/score_bends.py --profile large --device mps --memory-gib 3 --out runs/large/urban-curves.csv
python tools/verify_flights.py runs/large/urban-flights.csv --perception reports/urban-city-large.json --out runs/large/checked.json
python tools/stress_map.py --profile large --device mps --memory-gib 3 --out runs/large/faults.csv
python tools/audit_stress.py --csv runs/large/faults.csv --out runs/large/faults.json
~~~

The [fault study](tools/stress_map.py) applies eight interventions to each of eight missions after temporal fusion. It varies probabilities, height estimates and the soft distance term. The physical simulation, geofences and contact scorer remain unchanged. These runs test failure mechanisms. The [bend trace](tools/trace_route.py) records why a progress check breaks a loop. Both studies are separate from the challenge.

[故障实验](reports/map-stress.csv)在五帧融合之后修改观测，独立的接触检测仍用原场景。请把改均值与连带改动高度区间分开看。只有后者破坏了有界测距假设。关闭沿河偏好、关闭进度修正、注入错误和演示回放均单列。

## Perception

Fetch each optional encoder once. This project ships its own image and BEV heads and unmerged low-rank parameters. It neither downloads a model when opening a replay nor needs any external weights to fly Portable and Lite. The published small, base and large models use the adapted image network at token grid 8 × 12. The separate pyramid experiment is an ablation.

~~~sh
python tools/fetch_encoder.py --size small
python tools/fetch_encoder.py --size base
python tools/fetch_encoder.py --size large
python tools/evaluate_context.py --mesh --models examples/zurich/compact --refine examples/zurich/mesh --device mps --memory-gib 3 --out runs/compact.json
for size in small base large
do
  folder="$size"
  if [ "$size" = small ]; then folder=adapted; fi
  python tools/evaluate_context.py --mesh --models "examples/zurich/$folder" --encoder "runs/base/$size.safetensors" --refine examples/zurich/mesh --device mps --memory-gib 3 --out "runs/$size.json"
done
~~~

Use the five development tiles for model choices. Read the [frozen selection](reports/mesh-protocol.json) before evaluating the eight reserve tiles. The command below requires the [42-tile package](DATA.md). Only the selected model was evaluated on this second geographic check. The earlier [five-tile result](reports/urban-blind-large.json) is reported separately.

~~~sh
python tools/evaluate_context.py --root runs/urban --mesh --reserve --models examples/zurich/large --encoder runs/base/large.safetensors --refine examples/zurich/mesh --device mps --memory-gib 3 --out runs/reserve.json
~~~

Each condition uses 16 clips per tile, five poses per clip and five views per pose. The image metrics use the first two views. The camera ablation multiplies intensity by a uniform factor from 0.75 to 1.25, then adds Gaussian noise with SD 6 on the 0–255 scale. The networks ingest only the specified image and geometric observations. The scorer reads labels separately. The system includes depth anchors and simulated range with a bounded error model. See [information boundaries](DATA.md#what-the-model-receives--信息边界).

每个街区 16 段，每段 5 个时刻，每个时刻 5 个视角。图像端只统计前视、下视，回投前后分开列。像素和鸟瞰分数都先累计混淆矩阵，再算六类平均 IoU。深度按有效像素统计绝对相对误差。单帧与五帧在同一批当前可见格上比较，另提供重复观测子集。格子更新数包含重复观测。不同街区的类别组成差异很大，不能将逐格合并与逐区平均混用。

The four configurations all passed both development conditions. The worst-condition five-frame BEV mIoU was 60.22% for Compact, 60.85% for Small, 61.01% for Base and 61.79% for Large. Large won the declared selection rule. All share the same range heads, which were last trained with the adapted Large encoder. That shared training history matters when interpreting the comparison. Both the image stack and range heads are used for reported closed-loop runs except in the two-camera Lite configuration.

四个版本都通过了开发门槛，按干净和扰动条件中较低的五帧分数选择 Large。测距融合头最后一次训练时接的是 Large 图像特征，其他配置复用这一组融合头。便携版部署时不加载任何外部 ViT。请区分部署依赖、训练依赖和激活的参数量。

### Timing

The timing records measure one complete sensor update, including simulated rendering, projection and rolling fusion. The inner timer captures the network inference call and projection. Neither includes planning or control. Use a new process for each row. There are five warm-up updates per tile and 75 measured poses per profile. The comparator enforces identical pose sequences. Report driver samples separately from process peak RSS because their allocations overlap.

~~~sh
python tools/profile_sensor.py --profile lite --device onnx
python tools/profile_sensor.py --profile portable --device onnx
for size in portable small base large
do
  python tools/profile_sensor.py --profile "$size" --device mps --memory-gib 3
done
~~~

[原始测时记录](reports/profiles)按相同姿态和传感器更新次数统计中位数、P95、进程驻留峰值和驱动采样值。每个进程单独启动。统计不含首次加载、A* 和控制器。采样间隔可能错过显存峰值。驱动分配量与常驻集有重叠，不能相加。不同机器请以自己的测试为准。

## Collection

To reuse an actual set of closed-loop training clips, unpack the [19-flight archive](DATA.md#extra-training-records--补充材料) alongside the 42-tile map archive. It is small enough for a smoke run. The following example starts from the compact checkpoint. It writes new weights and leaves the released model intact. The dataset was collected **after** evaluation. Its logs include one timeout.

~~~sh
python tools/tune_urban.py --root runs/urban --clips runs/auto-clips --init examples/zurich/compact --out runs/auto-test-heads --seed 1582 --view-steps 25 --column-steps 25 --batch 2 --device mps --memory-gib 3
~~~

Or collect new data by flying the simulated aircraft. The default run uses five training tiles. `--all-train` includes all 19. `--passes` controls how many missions to generate per tile. New filenames and metadata are created under the output directory.

~~~sh
python tools/collect_zurich.py --map-root runs/urban --profile portable --all-train --out runs/new-clips --report runs/new-collection.json
~~~

[浏览自动采集样本](https://juliusju572.github.io/bev-flight/collect.html?lang=zh)。上例只跑 25 + 25 步，目的是把采集和训练接通。主模型的训练记录在下一节。没有将补采数据计入已发布模型的训练量，负例与超时片段也未删去。

## Training

First obtain the [42-tile package](DATA.md), verify it and reconstruct the separate training surface. This restores the exact inputs used before the roof-edge correction. The geographic checks, flight suites, fault tests and automatic collector always use the clipped geometry. Use an empty destination for each render. The commands below leave checkpoints under `runs/fit/` and leave published examples unchanged.

~~~sh
python tools/verify_tiles.py --root runs/urban
python tools/training_surface.py --root runs/urban --out runs/training
for stage in initial range surround mesh
do
  python tools/training_inputs.py "$stage" --render
done
~~~

[训练输入校验](reports/training-inputs.json)按街区分别记录位姿、RGB、深度、类别、格子坐标、测高返回值和索引的 SHA-256。已经生成的样本可用 `python tools/training_inputs.py mesh` 复查。跨渲染器的图像哈希可能不同。可加 `--out runs/my-inputs.json` 保存本机记录，逐项检查差异。下表按生成时刻统计，多个模型重复使用同一组数据不能重复计数。

| Pass / 阶段 | Tiles / 块 | Clips per tile / 每块段数 | Timestamps / 时刻 | Views / 图像 | Seed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial paired views / 初始双视角 | 5 | 56 | 1,109 | 2,218 | 173 |
| Range warm start / 测距预热 | 9 | 55 | 1,973 | 3,946 | 18105 |
| Surround / 环视 | 11 | 54 | 2,385 | 11,925 | 2714 |
| Survey mesh / 实测建筑 | 19 | 32 | 3,043 | 15,215 | 39208 |

The first three passes use Zürich surface models. The fourth uses surveyed buildings with camera-dependent occlusion. The last two target road, sports and water regions alongside unconditioned samples. The mesh pass includes a higher-altitude distribution every fifth clip. Training applies independent gain, per-channel colour variation and signal noise inside the loop. [View and column training](tools/train_urban.py) handles imbalance using class statistics. [Tuning](tools/tune_urban.py) adds balanced sampling and loss weighting. [Range training](tools/train_scan.py) uses frozen upstream features to supervise the scan modules. Seeds fix sampling, while exact gradients may vary across devices.

初始双视角和测距阶段使用苏黎世表面模型，后两轮加入稀有类别定向抽样。最后一轮有建筑三角网、五路视角、3 至 7 帧长短片和更高的机位。曝光、通道增益与噪声在训练时加入。脚本以更新步数控制训练，类别抽样使其不等同于遍历全部数据的轮次。开发集与两次留出集都不会进入训练。要快速验证可以直接从仓库里已训练的头开始。

### Image and column heads · 图像和柱网格预测

~~~sh
python tools/train_urban.py --root runs/training --clips runs/clips/initial --out runs/fit/initial --device mps --memory-gib 3 --seed 4501 --batch 3 --view-steps 1000 --column-steps 1350
python tools/tune_urban.py --root runs/training --clips runs/clips/initial --init runs/fit/initial --out runs/fit/balanced --device mps --memory-gib 3 --seed 5807 --batch 2 --view-steps 650 --column-steps 800
for size in small base large
do
  python tools/tune_urban.py --root runs/training --clips runs/clips/initial --init runs/fit/initial --out "runs/fit/$size" --encoder "runs/base/$size.safetensors" --device mps --memory-gib 3 --seed 5807 --batch 2 --view-steps 650 --column-steps 800
done
python tools/tune_urban.py --root runs/training --clips runs/clips/mesh --init runs/fit/balanced --out runs/fit/compact --device mps --memory-gib 3 --seed 6017 --batch 2 --view-steps 1550 --column-steps 1650
~~~

### Range path and export · 测距融合与导出

~~~sh
python tools/train_scan.py --root runs/training --clips runs/clips/range --models runs/fit/small --encoder runs/base/small.safetensors --cache runs/cache/range --out runs/fit/range --device mps --memory-gib 3 --seed 3207 --batch 3 --view-steps 1250 --column-steps 1800
python tools/train_scan.py --root runs/training --clips runs/clips/surround --models runs/fit/small --encoder runs/base/small.safetensors --init runs/fit/range --cache runs/cache/surround --out runs/fit/surround --device mps --memory-gib 3 --seed 4101 --batch 2 --view-steps 1150 --column-steps 2200
python tools/train_scan.py --root runs/training --clips runs/clips/mesh --models runs/fit/large --encoder runs/base/large.safetensors --init runs/fit/surround --cache runs/cache/mesh --out runs/fit/mesh --device mps --memory-gib 3 --seed 4913 --batch 2 --view-steps 1650 --column-steps 2400
python -m pip install -e '.[export]'
python tools/export_urban.py --root runs/fit/compact
python tools/export_urban.py --root runs/fit/mesh --scan
python tools/evaluate_context.py --models runs/fit/compact --refine runs/fit/mesh --mesh --device onnx --out runs/refit-check.json
~~~

For a shorter experiment, use the included `examples/zurich/scan` for `--init` and `examples/zurich/large` for `--models` on the final range step. The compact image pass accepts `examples/zurich/balanced` as its initial weights. Use a separate cache directory for every combination. The range-head cache can be removed after a completed run.

要缩短训练流程，可只生成最后一批 `mesh`，从仓库中的 `balanced`、`large` 和 `scan` 权重继续。导出会比较 PyTorch 与 ONNX 输出。上游 ViT 不会打进 ONNX 小模型。历史数据的门控注意力和 Gated Delta 对照留在 [早期实验记录](reports/ablations)，这些结果没有参与本次苏黎世选型。

## Search

The primary benchmark uses two shape detectors on a 384 × 256 nadir image. The extra text experiments use an optional CLIP image ranking step or a separately installed YOLO-World box adapter. A request chooses *what* to find. The mission must supply *where* to look as a survey leg or sequence of legs. None of the adapters sees geographic target coordinates or the class buffer. The pose and sparse range are given.

正式任务不依赖文本模型。下列实验使用单独的虚拟环境。请先查看[第三方说明](THIRD_PARTY.md)。只接受肯定式短语，CLIP 分支目前只支持红土网球场、跑道体育场及其少量中英文同义词。它取中心裁剪，比较 11 组候选描述，要求目标排第一且分数达到 0.35。几何检测器定位后还要跨位置确认三次。YOLO-World 分支接受单个视觉概念，不解析否定、条件或飞行规则。

~~~sh
python3 -m venv runs/text-env
. runs/text-env/bin/activate
python -m pip install -e '.[city,vision]' ./accelerators/rays
python -m pip install torchvision 'https://codeload.github.com/openai/CLIP/zip/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6'
python tools/fetch_target.py --model clip
python tools/ground_search.py --scene zurich --profile portable --query '飞到红土网球场' --lang zh --method clip --checkpoint runs/targets/ViT-B-32.pt --out runs/text-courts
python tools/ground_search.py --scene zurich --profile portable --query 'find a running track stadium' --method clip --checkpoint runs/targets/ViT-B-32.pt --out runs/text-control
python tools/evaluate_grounding.py --profile portable --checkpoint runs/targets/ViT-B-32.pt --out runs/text-results.json
python tools/probe_targets.py --method clip --checkpoint runs/targets/ViT-B-32.pt
~~~

Open `replay.html` and inspect `grounding.json` and `search.json` in either output folder. Two matched examples stopped 0.38 m and 1.15 m from the benchmark references. Five absence checks, including the swapped requests, finished without locking a target. [All seven trial records](reports/grounding-check.json) are exploratory examples on development areas. No general-purpose language planner was trained.

下列开放词汇对照使用了 Ultralytics 8.4.271 和 YOLOv8m-Worldv2。权重都需单独取得。只有在希望复核此项时才安装。激活独立环境可避免更改主环境的 OpenCV 和 PyTorch 依赖。

~~~sh
python -m pip install 'ultralytics==8.4.271'
python tools/fetch_target.py --model world
python tools/probe_targets.py --method world --checkpoint runs/targets/yolov8m-worldv2.pt
python tools/probe_targets.py --method pack --docs runs/probe
python tools/ground_search.py --scene zurich --query 'tennis court' --method world --checkpoint runs/targets/yolov8m-worldv2.pt --out runs/box-survey
deactivate
. .venv/bin/activate
~~~

The [100-view comparison](https://juliusju572.github.io/bev-flight/targets.html?lang=en) uses paired RGB digests, 12 YOLO prompts and a 0.02 box threshold. The last shell command instead uses one search concept with aliases in a closed loop, at a default threshold of 0.12. The fixed-pose probe found no court or track boxes. Lowering a threshold does not supply localization evidence. The 100 poses have no per-frame ground-truth boxes. These counts cannot establish detection precision or recall.

[逐帧检查](https://juliusju572.github.io/bev-flight/targets.html?lang=zh)里的机位是预先等距选择的，飞行记录则随规划结果改变。两者的数据与阈值不能混报。训练标签中的运动场是一个宽泛类别，搜索器使用几何外形区分目标。

## Publication

The complete checkout includes the atlas and player assets. The small source bundle omits most of the website. [DATA.md](DATA.md) describes how to rebuild static display data from public sources. The scripts below refresh the gallery and articles in a working copy after the experiment logs are in place. They replace local generated files under `docs/` and `reports/`. Start a fresh gallery cache whenever code, policies or weights change.

~~~sh
python tools/build_gallery.py --atlas --cache runs/final-cache --out docs/demos --report reports/gallery.json --profile large --device mps --memory-gib 3 --lang zh
python tools/build_catalog.py
python tools/build_records.py
python tools/build_article.py
python -m http.server 8080 --bind 127.0.0.1 --directory docs
~~~

[打开本机中文博客](http://127.0.0.1:8080/) · [Open the English article](http://127.0.0.1:8080/en.html). To rebuild the short silent flight film, install Playwright, Chrome and FFmpeg and run `python tools/capture_film.py`. The HTML animation sources use the logged frames in the 3D player. The full-resolution city film is independent of scoring.

源码包侧重运行模型，离线图集侧重浏览。带齐 69 条回放的网站从完整仓库生成。静态页面不接收个人数据，任务编辑器在浏览器端导出 JSON，本机仿真命令重新求解。自 v0.2.0 起原创部分遵循[自定义非商业源码可用许可](LICENSE)，涉及的地图和航片均须注明 **©swisstopo**。
## Closed-loop transfer supplement · 跨街区飞行补充试验

The [24-task manifest](reports/transfer-tasks.json) was generated before the additional flights and after examining the geographic perception results. Its SHA-256 is `e657f7f398308678465184ba90da53b0d80d846ca6221232ad7c83b165d38a1d`. This is a separate check on the selected Large profile. The 96 development missions keep their original denominator. Do not use these outcomes for model selection.

Each of the eight RESERVE tiles gets a 360 m fixed-height chord, a 480 m chord with a 55 m change in height and a 510 m chord with two rectangular exclusions. Lengths are nominal before grid snapping. Each tile uses the three launch conditions once. The generator uses the reference surface for endpoint placement and to require a connected component at the upper allowed altitude. It sends no path to the aircraft. Fixed-height draws prefer a chord crossing at least three occupied cells within 128 draws. The open lake uses its first connected pair. The [recorded outcomes](reports/transfer-flights.csv) include time, distance, contacts, flight limits, band exposure and any direct observation of the [two exceptional surface columns](reports/surface-audit.json).

在八区感知检查之后、补充飞行开始之前，用固定种子生成任务并冻结起终点。每个街区的定高、落差和双禁区任务各跑一次。地图只用于生成连通的任务、模拟相机观测与事后判碰，飞机不接收参考路径。七个街区的定高直线会穿过障碍格，开阔湖面按首次连通的起终点保留。三类补充试验单列，不用于调整模型或规划策略，也不能代表其他城市。保留失败和超时记录。

~~~sh
python tools/reserve_flights.py --plan runs/transfer-tasks.json
cmp runs/transfer-tasks.json reports/transfer-tasks.json
python tools/reserve_flights.py --device mps --memory-gib 3 --encoder runs/base/large.safetensors --out runs/transfer-flights.csv
python tools/reserve_flights.py --check --out reports/transfer-flights.csv
~~~


## The new geographic test · 新区复核

The [design](reports/transfer24/protocol.json) was recorded before capture in the three new blocks. Its clock is local. It has no external registration timestamp. The primary policies are `survey`, `adaptive-hybrid` and `temporal`. The first uses earlier patrol heights and context on corridor missions. The second sees the current fixed forward and downward cameras without a prior. The third checks a pair of water words on identical search imagery. The sensor supplies sparse ranges and pose. A confirmed point is a visible surface associated across poses. Correct stops in absence trials count separately from successful positive recognitions.

The publication includes the complete primary panels, local route control, rigid camera comparisons and selected optical and reobservation studies. Data collection ended before some secondary route, steerable-camera and water-type alternatives finished. No partial denominator is used to estimate a completed arm. The previous 288 requests informed controller design. They do not count toward the 360 new route requests.

在 24 个新街区单独比较 360 条航线、168 条无终点坐标指令和 72 对换词任务。航线有 15 类，各含 8、12、20 m/s 三种目标速度，每档 8 条，其中每类有一半采用光照与噪声扰动。换词任务要正例执行且反例正确停车才算一对通过。扩展策略中，长航段、云台和部分水体识别对照只完成了探索，没有把局部结果当成完整评测。

[逐条飞行对照](https://juliusju572.github.io/bev-flight/missions/?panel=transfer&lang=zh) · [Individual route records](https://juliusju572.github.io/bev-flight/missions/?panel=transfer&lang=en) · [Flight logs, sensor fingerprints and survey mosaic](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/bev-flight-transfer-traces.zip)

~~~sh
python3 tools/check_panel.py
python3 tools/panel_archive.py --zip bev-flight-transfer-traces.zip
~~~

Both checks above use the standard library. The first verifies the published requests, refusals, motion criteria, and pose-level first-hit evidence. The second compares unmodified trajectory files with the hashes in the report rows. The archive includes every primary trace and the completed controls, camera indices, detector proposals and earlier survey data. It omits the full benchmark's RGB tensors. [The onboard audit](ONBOARD.md) provides exact image bytes for selected cases. No frozen detector weights are redistributed.

Extract the transfer traces into `runs/` to obtain `runs/transfer/survey` and the archived trajectories. To re-run a complete route arm from scratch instead, keep the survey and point `--storage` to a clean tree with those survey files. Use a separate checkout because the reflight writes reports. The following example rebuilds the route scores from the preserved survey and packaged forecasts. The final command regenerates the summary only. Building the full interactive ledger also needs review trajectories and all map packs.

~~~sh
python tools/fetch_zurich.py --areas transfer24
python tools/transfer_lock.py --maps runs/transfer24
python tools/transfer_survey.py --maps runs/transfer24 --storage runs/transfer --check --verify
python tools/transfer_flights.py --storage runs --maps runs/transfer24 --admit --check
for mode in local survey
do
  python tools/transfer_flights.py --storage runs --maps runs/transfer24 --arm "$mode"
  python tools/transfer_flights.py --storage runs --maps runs/transfer24 --arm "$mode" --check --verify
done
python tools/route_index.py --registered --storage runs --maps runs/transfer24 --summary
~~~

前两条标准库命令直接复核已发布的结果和飞行轨迹。重飞时用独立副本，避免覆盖已发布报告。飞行包保留巡测拼图、测距、轨迹、检测框和输入摘要，全量曝光张量没有随包分发。双相机原图和单步复算见[机载定位说明](ONBOARD.zh-CN.md)。

## Additional optical evidence · 额外图像语义

The [registered readout](reports/paired/registration/temporal.json) uses the same 5,120 training pairs and 960 development pairs in all three variants. Its five-frame baseline geometry and camera head are common. The controlled variable is the additional semantic posterior branch. The 351,582 parameters cover this readout alone. The preserved weights, graphs and development scores can be checked with the training dependencies installed. Retraining also requires regenerating the intermediate arrays in `column_dataset.py` and `project_surfaces.py`.

~~~sh
for mode in geometry current temporal
do
  python tools/train_registered.py --mode "$mode" --check
done
bevflight locate --mode dense --registration temporal --save-rgb --out runs/eyes-five
python tools/check_landmark.py runs/eyes-five --pixels
~~~

The extra basin pack was reserved after inspecting the concentration of weak pool labels. It supplies no result in the tables. To test acquisition separately, install the city and geography dependencies and use the following commands. The smoke pass renders a short synchronized sequence in each tile and leaves the published model unchanged.

~~~sh
python tools/fetch_zurich.py --areas basins8
python tools/basin_area.py --root runs/basins8 --stage check
python tools/basin_shards.py --storage runs --smoke
~~~

新增八块地图只作数据补充。池类可能包含工业水池。采集自检没有训练新模型。首阶段语义、测距、几何投影与安全控制的依赖各自独立，不能用单个读出头的参数量代表整套系统。
