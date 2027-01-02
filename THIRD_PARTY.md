# External material and permissions · 第三方材料

The [project license](LICENSE) governs our own covered work. Separately licensed material retains its original terms. Project restrictions do not alter anyone's rights in third-party material, public data or code already licensed under the [MIT grant for v0.1.0](LICENSES/MIT-v0.1.0.txt). Keep these credits with redistributions.

## Maps and imagery

**©swisstopo** · Federal Office of Topography swisstopo. Zürich displays and training targets combine SWISSIMAGE orthophotography, swissSURFACE3D Raster, swissALTI3D, [swissBUILDINGS3D 3.0 Beta](https://www.swisstopo.admin.ch/en/landscape-model-swissbuildings3d-3-0-beta) and the public base vector map. See [data preparation and changes](DATA.md), [asset inventory](examples/zurich/sources-urban.json), [CityGML sheets](reports/zurich-buildings.json) and [swisstopo terms](https://www.swisstopo.admin.ch/en/terms-of-use-free-geodata-and-geoservices). The data provider requires attribution. Its terms allow commercial use of the underlying geodata separately.

**Kanton Zürich, GIS-ZH** · [AV MOpublic, Bodenbedeckung 401.1](https://geolion.zh.ch/geodatensatz/1485). The [cantonal OGD WFS](https://geolion.zh.ch/geodatenservice/2030) provided land-cover polygons in LV95. The project clips and rasterises these features into seven category fractions per cell. The cantonal [geoinformation service](https://www.zh.ch/de/planen-bauen/geoinformation.html) describes access and reuse. Coverage tables are separate from the federal weak labels and the offline RGB predictions. See the [processing notes](DATA.md) for partitions, training uses and hashes.

## Frozen upstream vision encoders

[Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2#license) by Lihe Yang, Bingyi Kang, Zilong Huang, Xiaogang Xu, Jiashi Feng and Hengshuang Zhao. See [the paper](https://arxiv.org/abs/2406.09414). The optional integration reads the pinned Hugging Face checkpoints locally. The upstream tensors are frozen. This project takes intermediate ViT features, interpolates the positional grid, and trains new low-rank Q/V adapter matrices and task layers for synthetic Zürich views. Its metric depth estimates also use simulated range. The original depth decoder is unused.

| External checkpoint | License | Pinned upstream revision |
| --- | --- | --- |
| [Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) | [5426e4f](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/tree/5426e4f0f36572d16453bbda7a8389317b1bef99) |
| [Base](https://huggingface.co/depth-anything/Depth-Anything-V2-Base-hf) | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) | [b1958af](https://huggingface.co/depth-anything/Depth-Anything-V2-Base-hf/tree/b1958afc87fb45a9e3746cb387596094de553ed8) |
| [Large](https://huggingface.co/depth-anything/Depth-Anything-V2-Large-hf) | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) | [7581137](https://huggingface.co/depth-anything/Depth-Anything-V2-Large-hf/tree/7581137eff8d4e94f6e796d3baea0e9fa79b22d2) |

The project ships its own task layers and unmerged adapter parameters. Fetch the original weights independently with [the checksum-verifying tool](tools/fetch_encoder.py). Do not apply project restrictions to the upstream weights. For Base and Large, credit the upstream authors, link their license, indicate modifications and keep uses of the licensed material noncommercial. If sharing an adaptation or merged model, check [the full CC terms](https://creativecommons.org/licenses/by-nc/4.0/legalcode.en) before doing so. The release contains no merged model.

## Optional visual search

The extra experiments used [OpenAI CLIP](https://github.com/openai/CLIP) ViT-B/32 and [Ultralytics YOLO-World](https://docs.ultralytics.com/models/yolo-world/) M v2. The probe reports identify the [CLIP checkpoint](reports/probe-clip.json) and [YOLO checkpoint](reports/probe-world.json) by digest. The [downloader](tools/fetch_target.py) points to the upstream repositories, including [this YOLO release](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8m-worldv2.pt). Neither these model weights nor their upstream implementations are redistributed. The camera views and model outputs are experimental records. Obtain each optional dependency separately under its own terms. Check the [CLIP license](https://github.com/openai/CLIP/blob/main/LICENSE) and [Ultralytics licensing options](https://www.ultralytics.com/license) before use, integration or redistribution. The structured search examples in the main gallery need neither package.

## Other dependencies

Python libraries are installed separately. See [pyproject.toml](pyproject.toml) for the optional dependency groups. The historical interface for [Qwen](https://github.com/QwenLM) requires a separately sourced compatible environment and weights. Check the terms for each dependency and checkpoint. Neither engine is needed by the main Zürich routes. No upstream project, data provider or former employer endorses this demonstration.

## 中文摘要

[项目许可](LICENSES/zh-CN.md)仅约束权利人有权许可的自有材料。瑞士联邦测绘材料须保留 **©swisstopo** 署名。地籍覆盖图来自苏黎世州 Kanton Zürich, GIS-ZH 的 AV MOpublic 401.1，本项目将多边形裁切并转换成每格七类面积占比。预训练编码器由使用者独立获取，Small 适用 Apache 2.0，Base 和 Large 适用 CC BY-NC 4.0。我们保留原始权重，另行训练低秩增量和任务头。发布物没有合并上游权重。可选的 CLIP 与 YOLO-World 实验只发布对照输入、输出和接入代码，模型与依赖须单独获取并遵循各自条款。第三方材料和 v0.1.0 的既有 MIT 授权不受新增用途限制的追溯影响。
