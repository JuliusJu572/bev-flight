# Zürich inputs, labels and rights · 苏黎世数据与署名

**©swisstopo · Federal Office of Topography swisstopo**. The Swiss Federal Office of Topography provides the imagery, terrain, surface, city models and vector base map. Keep this credit with data copies, derived maps, screenshots, video and replays. The [swisstopo terms](https://www.swisstopo.admin.ch/en/terms-of-use-free-geodata-and-geoservices) govern the geodata. [Project terms](LICENSE) apply separately to our covered work. See [upstream model notices](THIRD_PARTY.md).

本项目依据公开地理数据重建苏黎世局部场景。图像、标签、飞行状态和任务均用于仿真。转发数据、视频、截图或地图时，请保留 **©swisstopo** 署名。公开地理数据保留其原有许可。没有使用前雇主的地图、采集日志、模型、原始代码或内部实验结果。

## Get the reproducible inputs · 获取数据

Five one-kilometre development tiles are in [examples/zurich](examples/zurich). These suffice for all **69 gallery routes** and the main 96-mission simulation. The geographic experiments use **98 different 1 km² tiles**. They are patches within one metropolitan area, with gaps. Flight loops use local files and never request a map tile over the network.

内置 5 个街区即可重跑 69 条演示航线和 96 个主评测任务。需要复现训练或地域测试时，按下表选区。前六个分区合计 98 平方公里，分布在同一座城市及周边，并非连续矩形。六个压缩包合计约 510.7 MiB，解压后的文件约 553.1 MiB。飞行时从本地读地图。

| Area · 区域 | Tiles · 图块 | ZIP | Role · 用途 |
| --- | ---: | ---: | --- |
| [urban](reports/urban-tiles.json) | 42 | [225.4 MiB](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/bev-flight-zurich-42.zip) | Model development, training and 120 district missions · 训练、开发和跨区任务 |
| [field](reports/field-tiles.json) | 8 | [41.2 MiB](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/bev-flight-zurich-8.zip) | Additional flights and cue checks · 扩展飞行和地标测试 |
| [outer](reports/outer-tiles.json) | 8 | [46.5 MiB](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/bev-flight-zurich-outer.zip) | Together with field, 96 more routes and 192 clips · 与 field 合计 96 条路线和 192 段序列 |
| [valley](reports/valley-tiles.json) | 8 | [33.7 MiB](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/bev-flight-zurich-valley.zip) | Limmat valley, 144 requests · 河谷 144 条指令 |
| [east](reports/east-tiles.json) | 8 | [35.4 MiB](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/bev-flight-zurich-east.zip) | Eight eastern tiles, 144 requests · 东区 144 条指令 |
| [transfer24](reports/transfer24-tiles.json) | 24 | [128.6 MiB](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/bev-flight-zurich-transfer24.zip) | Three new 4 × 2 km blocks · 西、南、东南三个新增区域 |
| [basins8](reports/basins8-tiles.json) | 8 | [32.7 MiB](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/bev-flight-zurich-basins8.zip) | Additional training material only · 预留的多水池训练素材 |

The seventh package adds eight disjoint square kilometres selected for engineered basins. Its 83 indexed inputs include the 3D buildings, imagery and weak water labels. The release tests image acquisition on these tiles. **No reported model or flight score uses them.** Basin tags can include industrial facilities. They do not imply a recreational swimming pool. Fetch this training supplement alone with `python tools/fetch_zurich.py --areas basins8`. The seven downloads together occupy 543.3 MiB compressed and 588.3 MiB unpacked.

第七包补充了 8 个带人工水池的街区，和前 98 块均不重合。共 83 份清单文件，包含实测建筑几何、航片与弱标签。本版只核验了数据读取和双相机采集，所有已发布成绩均未使用这 8 块。地理数据中的池类可能包含工业水池。下载并解压七包合计约占 588.3 MiB。

The [fetcher](tools/fetch_zurich.py) uses only the Python standard library. It checks [ZIP digests and sizes](reports/archives.json), extracts one panel at a time into temporary storage, verifies every indexed file and keeps just the processed panel. Existing directories are checked in place. To stay offline, add `--archives /path/to/zips` with the original filenames. Choose the areas you need.

在仓库根目录执行。下面的第一条只列出大小。第二条仅获取两个扩展区。第三条离线验证这两个目录。最后一条是需要全部 106 块地图时的可选命令，已验证的目录会复用。手工下载时保留文件名，用 `--archives` 指向压缩包所在目录即可。

~~~sh
python tools/fetch_zurich.py --areas all --list
python tools/fetch_zurich.py --areas field outer
python tools/fetch_zurich.py --areas field outer --check
python tools/fetch_zurich.py --areas transfer24
python tools/fetch_zurich.py --areas all
~~~

The [new panel](reports/transfer24/protocol.json) consists of three 4 × 2 km blocks. Its inputs were excluded from model fitting and selection. The scene, terrain and semantic references were used to design the task distribution and to score each run after landing. An assisted arm can use a previous patrol's predicted probabilities. Raw truth labels, reference distances and test outcomes are not detector inputs. River routes are concentrated in the southern block. A large number of starts in one region does not imply an equally large number of independent watersheds.

新区域的[360 条航线](reports/transfer24/tasks.json)分 15 类，每类 24 条。另有 [168 条无目标坐标指令](reports/transfer24/requests.json)和 [72 对仅替换水体词的指令](reports/transfer24/pairs.json)。每对复用同一起点以隔离名词的影响。仿真器需要地形、模型和纹理来生成视角，任务设计与事后评分需要参考标签。固定镜头检测进程接收机载 RGB。巡测先验、云台和固定双镜头的成绩要分别阅读。[相机边界与复算](ONBOARD.zh-CN.md)

### What stays separate · 分区与用途

Split by tile **before** choosing crops or poses. The 42-tile archive uses these roles in the original perception experiments.

| Partition | Tiles | Original use |
| --- | ---: | --- |
| TRAIN + MORE | 11 | Five initial training areas and six additions for range and surround learning |
| EXPANSION | 8 | Additional training geography |
| HELD | 5 | Development, settings and main replays |
| BLIND | 5 | First geographic perception check, later informed the expansion |
| RESERVE | 8 | Second check plus a separately reported set of 24 flights |
| EXTENT | 5 | Initially for display, later also used in district and cue experiments |

The 120-route study uses 33 of those 42 tiles, including 10 from the training inventory. Its 24 road and water missions are on non-training tiles. All 16 tiles of the 96 additional routes are outside that inventory. Choosing requests using static geometry can favour traversable areas. A repeated route, a clip and each frame of that clip are different units. The project reports them separately. Later designs used results from earlier panels. The [final transfer design](reports/east/requests.json) reserved eight additional tiles for four preselected policies.

先按 1 平方公里图块划分，再生成图像。19 块是训练和选模范围。两轮留出检查各为 5 和 8 块，第一轮的观察结果推动了第二轮设计。120 条任务用到 33 块，其中 10 块来自训练范围。这组的沿路、沿河任务和另 96 条扩展路线均在训练范围之外。相邻图块可能共享街道与拍摄季节。测试覆盖的是苏黎世，不能推断其他城市的表现。

The [browser atlas](reports/atlas-codec.json) has **53 one-kilometre tiles**. It shares 35 with urban and 16 with field and outer. Two more close gaps at the city edge. Four other [original display additions](reports/display-tiles.json) later became simulation tiles, so the areas must not be summed. The valley and east command studies use their own meshes for rendering and flight. Their confirmation frames appear in the landmark audit. A separate lower-detail skyline does not count toward the atlas.

网页三维漫游覆盖 53 块，与仿真图块重叠 51 块。河谷和东区另有仿真网格和地标确认画面。远景地形不计入面积。只有 5 个核心区按需加载 10 厘米航片，不能把整个城市说成同一精度。

### Cantonal survey and predicted maps · 地籍覆盖图与航片概率

The optional second map comes from Kanton Zürich, GIS-ZH, [AV MOpublic, Bodenbedeckung 401.1](https://geolion.zh.ch/geodatensatz/1485), via the [OGD WFS](https://geolion.zh.ch/geodatenservice/2030). See the [cantonal open geodata information](https://www.zh.ch/de/planen-bauen/geoinformation.html). We retain seven surface coverage percentages per 5 m cell, source requests and hashes. The seven channels distinguish road, flowing water, standing water, basin, path, woodland and roof. The source uses different class boundaries and can share upstream observations with the federal data. It is not independent ground truth.

The [converter](tools/cadastral.py) prepares area fractions for the survey-guided flights. Its original note on training concerns the vision model. A [separate alignment experiment](tools/train_registration.py) fitted a 9,771-parameter model on `training-cover` with 16 fit and 3 validation tiles. The command-time cover directories are disjoint from those 19 tiles. Cover probabilities affect preferences and landmark evidence. They never supply obstacle heights or scoring labels.

另一份可选输入来自苏黎世州测绘数据。每格只保留七类地物的面积百分比，不使用门牌、产权或建筑编号。训练区 19 块独立保存，其中 16 块训练、3 块验证覆盖图对齐模型。余下 55 块仅用于推理和测试。不同图源可能来自相同的测绘材料。不能把二者相符当作独立证据。覆盖率和航片的预测概率都不用于判碰。

| Area | Offline RGB prediction | Survey fractions |
| --- | --- | --- |
| urban | [charts](examples/zurich/charts/tiles.json) | [survey-map](examples/zurich/survey-map/tiles.json) for 23, [training-cover](examples/zurich/training-cover/tiles.json) for 19 |
| field / outer | [field](examples/zurich/field/tiles.json) / [outer](examples/zurich/outer/tiles.json) | [survey-map](examples/zurich/survey-map/tiles.json) |
| valley | [valley](examples/zurich/valley/tiles.json) | [valley-cover](examples/zurich/valley-cover/tiles.json) |
| east | [east](examples/zurich/east/tiles.json) | [east-cover](examples/zurich/east-cover/tiles.json) |

~~~sh
for folder in training-cover survey-map valley-cover east-cover
do
    python tools/cadastral.py --check --out "examples/zurich/$folder"
done
~~~


### Surface outliers · 表面高程异常

The [surface audit](reports/surface-audit.json) checks all 1,680,000 columns in the 42-tile archive. Two cells rise more than 200 m above ground, both at the western edge of 2683-1244, at (0,60) and (0,61) in zero-based (east,north) indices. The checksummed source GeoTIFF itself has 17 samples above 600 m elevation in those two 5 m cells. Max pooling preserves the peaks. Their validity is uncertain. The archive preserves them so that the published numbers remain reproducible. Neither cell appeared in the visible range samples at the 80 poses on this tile in the geographic perception check. That check alone says nothing about other camera poses. [Recompute the audit](tools/audit_surfaces.py) with the 42-tile archive and optionally the original rasters.

检查完整处理包后发现两个极端高程格，均在 2683-1244 的西侧边缘。已校验原始影像哈希，两个格子内共有 17 个原始表面采样点的高程超过 600 m，取最大值后保留了尖峰。无法据此判断真实物体的高度。发布的原始处理包保留这些值。感知检查在这块地图使用的 80 个机位都没有直接观测到这两个测高格。

~~~sh
python tools/audit_surfaces.py --root runs/urban
python tools/audit_surfaces.py --root runs/urban --raw runs/swiss/raw --out runs/surface-audit.json
~~~

## Sources and transforms · 来源与处理

The [asset inventory](examples/zurich/sources-urban.json) records 126 GeoTIFFs and 34 vector tiles with exact URLs and SHA-256 values. Protobuf hashes refer to decompressed payloads. The archive contains the compact derived layers. [prepare_city.py](tools/prepare_city.py) handles vector geometry and [prepare_zurich.py](tools/prepare_zurich.py) constructs each tile.

| Public layer | Processing |
| --- | --- |
| [swissBUILDINGS3D 3.0 Beta](https://www.swisstopo.admin.ch/en/landscape-model-swissbuildings3d-3-0-beta), 2025 | Triangulate measured LoD2 roofs, overhangs and walls in [11 CityGML archives](reports/zurich-buildings.json). Ignore duplicate solids. Deduplicate and quantise vertices in 1/32 m increments. Vertex storage precision does not measure survey accuracy. |
| [SWISSIMAGE](https://www.swisstopo.admin.ch/en/orthophotos-swissimage-10-cm), 2025 | Resample 10 cm RGB by area to 0.5 m. The 2,000 × 2,000 JPEG is north up. The high-detail viewer also crops native 10 cm foreground imagery before compression. Wall finishes are procedural. |
| [swissSURFACE3D Raster](https://www.swisstopo.admin.ch/en/height-model-swisssurface3d-raster), 2024 | Combine with the ground raster by maximum, then take the maximum of each 10 × 10 patch. Round upward to decimetres for the 5 m collision columns. |
| [swissALTI3D](https://www.swisstopo.admin.ch/en/height-model-swissalti3d), 2026 | Average 0.5 m ground samples in each 5 m square and round to decimetres. The portable terrain mesh uses a 4 m lattice. The desktop detail path additionally samples the 0.5 m terrain raster. |
| [National vector base map](https://vectortiles.geo.admin.ch/tiles/ch.swisstopo.base.vt/v1.0.0/14/8576/5735.pbf) | Decode zoom 14 geometry in Web Mercator, transform to Swiss LV95 and rasterise. See the inventory for all URLs. |

A tile identifier `x-y` denotes a lower-left corner at `(1000 x, 1000 y)` m in EPSG 2056. Local x is east, local y north. The first cell centre is (2.5, 2.5) m. Arrays in `surface.npz` and `reference.npz` use [north index, east index], increasing northward. The photo uses the opposite vertical order. Add `datum_m` from `tile.json` to a local z to restore the tile altitude. The original tile 2681-1245 uses 410 m. Other tiles use the minimum terrain height rounded down to a multiple of 5 m. Never stitch local z values without their offsets.

### How the city is rendered · 从测绘文件到镜头

The renderer projects each measured triangle into a calibrated perspective camera with a depth buffer, including real vertical surfaces. The same roof can occlude a street from one pose and reveal it from another. Aerial photos supply colour on terrain and roofs. Window grids, plaster, lighting, atmospheric haze and foliage are generated. Local height peaks above terrain outside the roof mask seed the trees. They represent canopy estimates, with no species or exact inventory claim. The images cannot supply photographic side façades, current traffic or up-to-date airspace information. Seasonal vegetation and shadows baked into the orthophoto can disagree with procedural trees.

- **Training and flight** use the compact mesh, 50 cm aerial texture, estimated crowns and a light material shader. In the player, RGB, semantic, depth and detection tabs come from the log. The RGB previews may be JPEG-compressed for delivery.
- **Interactive views** use a separate renderer after the flight. The web player streams up to four 200 m photographic patches at a time near the chase camera. It can also load nearby 3D blocks and a [12 × 12 km coarse visual background](docs/atlas/horizon.json). Standalone replay HTML contains the central block and a compact terrain backdrop. It can run without a network. The [free camera](https://juliusju572.github.io/bev-flight/city.html?lang=en) needs HTTP for its tile requests.
- **Offline stills** can read a 500 m window of the original 10 cm TIFF plus the 50 cm DTM. Supersampling and filtering affect appearance. The [interactive comparison](https://juliusju572.github.io/bev-flight/media/compare.html?lang=en) uses the same pose and shows several changes together.
- **Collision scoring** combines the 5 m survey maximum with the highest intersection of ground, tree and building triangles in each square. Heights round up to decimetres. Overhangs occupy the column below them. The planner cannot fly through an underpass. The older 1 m display raster in the NPZ archive is retained for historical comparisons.

相机有独立的位姿、内参和深度缓冲，能看到同一栋楼在不同位置产生的遮挡与视差。建筑的顶面、屋檐和墙面来自测绘三维模型。地面和屋顶取自正射影像，窗户、墙面材质、天空和光照由渲染程序生成，树冠由地表和地形高度差估计。航片里可能已有阴影和车辆，还会有植被季节错位。演示没有逐栋实拍立面，也没有实时交通。

导航使用局部 5 米格。仿真评分取地表测量与落入该格的三角面最高交点中的较高者，向上取整到分米。立交桥或挑檐下方的空间会被保守占用。格网采用 LV95 坐标，向东为 x，向北为 y。每个地块有独立的高度基准，拼接前必须恢复绝对高程。播放器读取的展示数据只在飞行结束后加入，无法影响决策。

## Semantic supervision · 六类弱标签

Raster coverage uses a 0.5 m sampling grid. Rules run in order, with later rules taking priority. These are reproducible weak labels for this demonstration. The boundaries, dates and categories contain errors.

1. Start with other terrain. Road centre lines use class-dependent buffers of 2.3–5.2 m. Mark road at ≥20% coverage.
2. Woodland polygons and tree points buffered by 2.8 m become tree where coverage exceeds 15%.
3. Water above 25% takes precedence. A pitch candidate is a union of sport polygons filtered by area, side lengths, aspect and fill. Mark sports field above 30% coverage.
4. Treat relief over 4 m with water coverage below 25% as possible canopy. This can mislabel bridges and missing buildings.
5. Building coverage of at least 6% takes final priority in the vector pass. Surveyed roofs also mark the corresponding columns as buildings. The triangle class at the camera hit distinguishes buildings and vegetation. Roof-exclusion tasks combine the vector and measured masks.

道路、树木、水体、运动场和建筑都来自可重复的几何规则，其余归为“其他”。对高度差超过 4 米且水面占比较小的格子补充树冠标签，可能误标桥梁和缺失的屋顶。建筑掩膜最终覆盖其他类别。红土网球场与田径场的搜索器使用下视颜色、形状、量测尺度和跨帧一致性。搜索类别与六类分割标签是两套任务。

## What the model receives · 信息边界

- Each pose supplies two or five calibrated 96 × 64 RGB views with one simulated axial depth sample per 8 × 8 block. The external image encoder is optional.
- A separate simulated scanner returns one metric height per **visible** 5 m column. Noise is uniform in [−0.75, 0.75] m. Range supervision makes the depth and surface results specific to this sensor model. These are RGB-plus-range results.
- World pose is supplied. The local scan footprint is 200 m ahead, 100 m behind and 100 m to each side. Image rays and the limited range scan have different coverage. Unknown cells cannot supply range evidence.
- Reference semantics and surfaces generate images, supervision and scores. They are excluded from the model inputs. Where a task explicitly prohibits roof overflight, its pre-supplied roof mask goes to the planner as a hard constraint, even before perception observes it.
- For visual search a separate 384 × 256 nadir camera provides RGB and an 8-pixel-stride range sample. One reference court centre was read manually on the orthophoto. It and the stadium reference are kept in the scorer. Search legs are supplied. No piloted trajectories, joystick actions or target coordinates serve as policy training labels.

模型看见标定位姿、相机画面、稀疏轴向深度和可见格子的模拟测高。测试中的公制深度、顶高和障碍距离依赖这些量测及其误差假设。建筑禁飞任务另行提供明确的屋顶围栏。搜索任务已给巡查区域、航段及目标类型。定位用下视图和稀疏距离，评测坐标不传给搜索器。无需手动飞行示范，仍需要地图、标定、任务规则和验证。

## Rebuild from the public services

The release archive is the stable reproduction path. Rebuilding from live sources uses several GB of scratch storage, including raw raster and CityGML archives. Keep the same order of the CityGML sheets for stable triangle ordering. Run these commands at the repository root. Use the resulting local manifest for a fresh build, since service files, compression libraries and driver versions may change.

~~~sh
python -m pip install -e '.[geo,city]'
python tools/prepare_zurich.py
python tools/prepare_buildings.py --sheets 1091-14 1091-32 1091-23 1091-41 1091-34 1091-43 1091-12 1091-21 1091-22 1091-24 1091-42
python tools/bake_city.py
python tools/package_zurich.py --out runs/rebuilt.zip --report runs/rebuilt.json
python tools/render_pose.py --root runs/urban --raw runs/swiss/raw --neighbors --depth
~~~

To rebuild the additional areas from raw rasters and CityGML, use the panel flags. These commands use the recorded sheet inventories. New live vector data may differ from the published snapshot. Store a new manifest alongside a rebuilt package. The release verification commands above compare against the original digests.

~~~sh
python tools/prepare_field.py
python tools/prepare_field.py --outer
python tools/prepare_field.py --valley
python tools/prepare_field.py --east
python tools/package_zurich.py --field --out runs/rebuilt-field.zip --report runs/rebuilt-field.json
~~~

For the three other 8-tile panels use `--outer`, `--valley` or `--east` instead of `--field` and give each ZIP and manifest its own name. The [valley CityGML inventory](reports/valley-buildings.json) includes additional western sheets.

An optional local website rebuild uses the high-resolution raw files. This step rewrites the display files under `docs/`. Building the skyline before the last six fine tiles preserves the regional sources used in the release. The training archive alone supports the camera model at compact resolution.

~~~sh
python tools/build_atlas.py
python tools/build_horizon.py
python tools/build_skyline.py
python tools/extend_atlas.py
python tools/web_geometry.py --field-root runs/field --outer-root runs/outer
python tools/build_explorer.py
python -m http.server 8080 --bind 127.0.0.1 --directory docs
~~~

打开 [本地自由相机](http://127.0.0.1:8080/city.html?lang=zh) 可看效果。日常演示只需要仓库内置的五个街区，复现实验只需处理包。需要从原始测绘数据重新制作网站时，才执行以上下载和重建命令。重建会覆盖本地展示数据，请使用干净副本。

The original v0.1.0 [data note](https://github.com/JuliusJu572/bev-flight/blob/v0.1.0/DATA.md) covers the older CityNet heatmap and procedural numerical fixtures. Those weights remain for regression testing. The published v0.2.0 animations and the urban model training use Zürich inputs exclusively.

## Extra training records · 补充材料

The [historical training surfaces](examples/training-upper/README.md) reproduce the original mesh sampler with its whole-triangle upper bound. Rebuild a **separate** training directory with `python tools/training_surface.py` after unpacking the 42 tiles. All released evaluation, search and collection scripts use the later clipped surface. The recovered training view contains 190 files across the 19 training tiles. Each was compared byte for byte to the originals.

原训练阶段用完整三角形顶高，后续正式评测先把三角形裁到每个格子里。仓库附带一份只含 19 个训练街区的历史高度层。解压地图包后，运行 `python tools/training_surface.py` 生成独立目录。重建后的 190 个输入文件与当时使用的文件逐字节一致。两个版本的建筑掩码相同。

The [automatic flight archive](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/bev-flight-autoflight-19.zip) is a separate **post-selection** example, [audited here](reports/collection-files.json). The portable controller visited all 19 training tiles. Logged windows have 3, 5 and 7 timestamps from takeoff, a middle turn and the end. Gaps between clips are intentional. Every stored view has RGB, metric optical depth and a weak class image. The supplementary archive contains no model weights. Its [index](reports/collection.json) records endpoints and closed-loop outcomes. All images and labels use Zürich surveys **©swisstopo**.

[自动飞行样本](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/bev-flight-autoflight-19.zip)包含 19 趟飞行的 285 个时刻，共 1,425 张五视角图像。主实验选型后才采集，保留一趟超时。五视角依次是前、下、左、后、右。深度指相机光轴方向的米数，0 表示没有返回。图像标签 0–5 对应其他、建筑、树冠、水体、道路和运动场，6 表示无返回。相机外参由位姿和 [rig](src/bevflight/vision/camera.py) 恢复。网页预览深度四舍五入到厘米，压缩包保留原浮点数组。不要把相邻片段拼成连续飞行。

~~~sh
curl -fL --retry 3 -o runs/auto.zip https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/bev-flight-autoflight-19.zip
python -m zipfile -e runs/auto.zip runs
~~~

`runs/auto-clips/train.json` indexes the 285 non-pickled NPZ files. The full web checkout supports `python tools/verify_collection.py --zip runs/auto.zip`. Readers of the local bundle can check the file against [its recorded digest](reports/collection-files.json) instead. [Explore the cameras](https://juliusju572.github.io/bev-flight/collect.html?lang=en) · [交互检查训练标签](https://juliusju572.github.io/bev-flight/collect.html?lang=zh)

