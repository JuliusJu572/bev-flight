# Data, weights and credits · 数据与署名

**©swisstopo · Federal Office of Topography swisstopo** supplies the Zürich imagery, surface, terrain and vector map used to derive urban labels and train the city head. The [swisstopo terms for free geodata and geoservices](https://www.swisstopo.admin.ch/en/terms-of-use-free-geodata-and-geoservices) permit processing and redistribution with attribution. Keep the attribution with the imagery, derived data, recordings and visualizations. The MIT license covers the original software. It does not replace these data terms.

苏黎世演示使用瑞士联邦地形局的公开正射影像、地表模型、地形模型与矢量地图。转发影像、派生数据、录像和回放时，请保留 **©swisstopo** 署名。代码的 MIT 许可与地理数据的使用条款分别适用。

## What is in the repository

| File | Content |
| --- | --- |
| [ortho.jpg](examples/zurich/ortho.jpg) | [SWISSIMAGE](https://www.swisstopo.admin.ch/en/orthophotos-swissimage-10-cm) tile 2681-1245, 2025, resampled from 0.1 m to 0.5 m. North-up, 2,000 × 2,000. ©swisstopo |
| [surface.npz](examples/zurich/surface.npz) | [swissSURFACE3D Raster](https://www.swisstopo.admin.ch/en/height-model-swisssurface3d-raster) from 2024 and [swissALTI3D](https://www.swisstopo.admin.ch/en/height-model-swissalti3d) from 2026, both at 0.5 m. The viewer uses 1 m samples and navigation uses 5 m columns. ©swisstopo |
| [sources.json](examples/zurich/sources.json) | Public download URLs and SHA-256 digests for six orthophotos, two height rasters and the vector tiles used in the experiment. The live vector endpoint can change. |
| [city.onnx](examples/zurich/city.onnx) and [city.safetensors](examples/zurich/city.safetensors) | Original CityNet, 380,479 parameters. RGB input, six classes and a sports-centre heatmap. Training data ©swisstopo. |
| [Synthetic assets](src/bevflight/assets) | Independently trained synthetic image encoder and BEV head, each in ONNX and safetensors. The procedural images and height fields are generated from code. |
| [Demos](docs/demos) and [media](docs/media) | Simulation outputs. The Zürich replay, video and GIF contain modified geodata ©swisstopo. Camera feeds are rendered, not recorded flights. |

The simulation uses a local east/north/up frame. The southwest corner in LV95 (EPSG:2056) is (2,681,000, 1,245,000) m. The first 5 m cell centre is (2.5, 2.5) m. Heights use a 410 m offset in the supplied Swiss height reference. The demo’s z = 90 m is relative to this local datum, not 90 m above ground. Array row zero faces south for heights and north for JPEG. The loader accounts for the difference.

The renderer replicates the top surface only. Orthophotos have no vertical texture. The footage can show stretched walls, rough trees and edges at the tile boundary. The data products have different acquisition years. This is an approximate benchmark scene.

## Map supervision

[prepare_city.py](tools/prepare_city.py) reads the [Light Base Map](https://www.swisstopo.admin.ch/en/web-maps-light-base-map) through the [federal vector tile service](https://docs.geo.admin.ch/visualize-data/vector-tiles.html). It transforms decoded tile coordinates to LV95, rasterizes buildings and water, buffers roads and tree points, and keeps woodland polygons. School areas are a separate mask. The six supervision IDs are other, buildings, trees, water, road and candidate pitch. A pitch is filtered by a rotated bounding rectangle of length 67–130 m and width 40–89 m, aspect ratio 1.23–2.2 and area fraction above 0.74. These heuristics can miss real fields and admit other sports.

Training tiles are 2677-1250, 2678-1250, 2679-1248, 2685-1252 and 2686-1251. The demo tile 2681-1245 was excluded from model fitting. The detector threshold and demo routes were inspected on this tile. Treat [these results](reports/city) as demonstrations. The 0.18 and 0.36 m figures measure agreement with centres of the local reference polygons on a shared coordinate grid. No physical localization accuracy follows from those figures.

Runtime loads the RGB orthophoto, a height surface and a learned model. The observer supplies simulated visible heights, including metric depth for grounding. It never receives school or pitch polygons. For the pitch detector the [IFAB centre circle](https://www.theifab.com/laws/latest/the-field-of-play/) provides an independent shape cue. A level nadir camera projects the 9.15 m radius into image pixels. The detector looks for a bright annulus in a region supported by CityNet. Three spatially consistent observations from distinct poses are required. Unmarked grass, oblique views, unknown scale and occlusion remain limitations.

## Optional open-vocabulary detector

The built-in city model accepts short pitch and woodland prompts. To try other words, supply your own trusted [YOLO-World](https://docs.ultralytics.com/models/yolo-world/) checkpoint and a compatible local environment. The [adapter](tools/world_boxes.py) can accept free-form English classes and maps several Chinese phrases to English prompts. It passes the centre patch of a detected box to calibrated unprojection. School recognition has not been validated.

The optional adapter imports third-party software only when requested. Neither Ultralytics nor CLIP weights are included. Check [Ultralytics licensing](https://www.ultralytics.com/license) and the terms of the checkpoint and text encoder you use. A first run may require downloading the text encoder. The default demo runs offline with no such dependency.

```bash
# In a separate environment containing Ultralytics and its CLIP dependency
python tools/search_city.py --detector world --query school --weights /path/to/yolov8m-worldv2.pt
python tools/search_city.py --detector hybrid --query 'soccer field' --weights /path/to/yolov8m-worldv2.pt --device mps
```

The initial [ten-crop probe](reports/yolo-probe.json) used YOLOv8m-Worldv2 with CLIP ViT-B/32 and prompts soccer field, football pitch, tennis court, running track, school, woodland and building. Input crops were 412 × 290 pixels centred at the listed local map coordinates. Detector image size was 512 at confidence 0.025. The [hybrid flight](reports/city/hybrid.json) used the two pitch prompts at 0.12. All twelve accepted observations came from the fallback. No YOLO fine-tuning is claimed.

## Rebuild the city experiment

```bash
python -m pip install -e '.[city,geo,export]'
python tools/prepare_city.py
python tools/train_city.py --device auto --steps 1200 --batch 5
python tools/export_city.py
```

The preparation tool streams each file to `runs/swiss/raw` and processes one tile at a time. Use a local cache and avoid repeated downloads. The default demo files can be reconstructed from `runs/swiss/tiles/2681-1245/{ortho.jpg,surface.npz}` and `runs/swiss/city.onnx`. For a fine-tuning experiment, pass `--init examples/zurich/city.safetensors` to the trainer and choose a fresh output directory. Do not use the target tile for training and then report it as held out.
