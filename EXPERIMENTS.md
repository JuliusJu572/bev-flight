# Experiments and reproducibility · 复现实验

The shipped weights and self-contained replays are the shortest path to a working demo. Every number below is from this reconstruction. No employer data or hardware results were used.

## Closed loop

Run from a clone after `python -m pip install -e '.[dev,city]'`. The scripts default to local output under `runs/`. Each simulation spends one observation per second and integrates the plant at 0.1 s. A 5 m grid represents each terrain/obstacle column in metres. The long maps crop to +200/−100 m longitudinal and ±100 m lateral. The 20 scenes have five starts each. `basin` and `sealed` are negative controls.

```bash
python -m pytest -q
for mode in visible camera onnx two-stage; do
  python tools/benchmark.py --mode "$mode" --workers 1 --output "runs/$mode.csv"
done
python tools/search_report.py --repeats 1
python tools/build_gallery.py
```

| Input | Reachable arrivals | No path or sensor hold on reachable starts | 10 blocked starts |
| --- | ---: | ---: | --- |
| [Visible columns](reports/visible.csv) | 90/90 | 0 / 0 | 8 no path, 2 timeouts |
| [Ideal camera pixels](reports/camera.csv) | 90/90 | 0 / 0 | 8 no path, 2 timeouts |
| [Three frames → geometric BEV](reports/onnx.csv) | 75/90 | 9 / 6 | 2 no path, 8 holds |
| [Three frames → learned BEV](reports/two-stage.csv) | 69/90 | 16 / 5 | 2 no path, 7 holds, 1 timeout |

No recorded collision, geofence entry or successful negative control occurred in these 400 simulations. A hold, timeout or no-path on a reachable flight counts as a miss. The two learned modes miss the 95% completion target. For example, on `greenway` the close façade guard can interrupt the flight. On `foothills` estimated height or clearance at an anchor can prevent planning. Inspect these cases with `bevflight run --scene greenway --mode onnx --allow-incomplete`. A close obstacle can be overestimated. Choosing conservative estimates trades progress for clearance.

`visible` has direct line-of-sight columns. `camera` still has to project ideal synthetic pixel depths and classes. `onnx` reads rendered RGB and poses. `two-stage` adds the second ONNX graph. `single` and `temporal` are optional Torch backends. `global` exposes the full map for diagnostic comparisons. The viewer gets complete scene data after the simulation. Its textured and preview cameras do not feed the planner.

### Search and timing

[The paired search run](reports/search.csv) freezes each full map, keeping motion, costs and start identical. Planar reverse Dijkstra and layered altitude/turn relaxation agreed on the printed costs of all 18 paths and both blocked outcomes. Total popped search states were 4,205,866 and 478,428 respectively, an 88.6% reduction against a 30% goal. The map timings are single-run observations under concurrent load. Compare counts first. Omit `--repeats 1` to take per-map medians across three runs.

```bash
for mode in off route speed full; do
  python tools/benchmark.py --starts nominal --comfort "$mode" --output "runs/comfort-$mode.csv"
done
python tools/benchmark.py --starts nominal --raw-handoff --output runs/raw.csv
```

| Mean over 18 reachable nominal starts | Duration s | Cruise SD m/s | In band | Reversals | Comfort RMS ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Original timing, no comfort cost](reports/comfort-off.csv) | 64.42 | 1.644 | 17.9% | 11.33 | 0.689 |
| [A* comfort only](reports/comfort-route.csv) | 62.70 | 1.742 | 17.5% | 10.00 | 0.696 |
| [Timing only](reports/comfort-speed.csv) | 62.75 | 0.684 | 84.4% | 3.39 | 0.510 |
| [Timing and A* comfort](reports/comfort-full.csv) | 62.16 | 0.711 | 82.9% | 4.50 | 0.519 |

Trim 4 s from each end for horizontal speed statistics. The band is ±0.75 m/s around 7 m/s or 4 m/s on the low maps. Count reversals with 0.6 m/s hysteresis. The comfort metric projects world-frame derivatives onto forward/left/up, normalizes each direction separately and mixes squared velocity error, acceleration and jerk with weights 0.18/0.46/0.36. These are tunable engineering weights. A cubic velocity blend with a 3.2 s window approximates the transition cost in A*. The actual track is scored after the flight. Timing produced the largest gain. Route comfort did not independently improve the measured index here.

[Direct switching](reports/raw.csv) vs [C² bridging](reports/comfort-full.csv) changes mean per-flight peak command step at a replan from 3.756 to 0.196 m/s and mean tracking RMSE from 0.602 to 0.017 m. Reported reference derivative matching is distinct from finite command changes in the lagged plant. The [paired mission scores](reports/gallery.json) evaluate both runs against the same original rules. For example, the estuary river distance falls from 20.8 m to 3.2 m with rules active.

## Learned perception

The 24-view [early pilot](reports/ablations/pilot.json) used a smaller model and a separate validation set. Its single/three-frame mIoU was 63.1/69.2%, AbsRel 0.149/0.146. The [final held-out set](reports/test.json) has 256 independent clips, with two target views per clip. The clean targets are mIoU ≥85%, AbsRel ≤0.09 and δ₁ ≥90%. The shifted targets are mIoU ≥90% and AbsRel ≤0.09. Apply `clip(0.94 * RGB + 0.025 + N(0,0.012²), 0, 1)` with identical last-frame noise for both settings.

| Split | Views | Input | mIoU | AbsRel | δ₁ |
| --- | ---: | --- | ---: | ---: | ---: |
| Standard | 512 | 1 frame | 96.15% | 0.0231 | 99.63% |
| Standard | 512 | 3 frames | 95.99% | 0.0242 | 99.63% |
| Shifted | 512 | 1 frame | 86.41% | 0.0568 | 96.87% |
| Shifted | 512 | 3 frames | 86.40% | 0.0568 | 96.81% |
| Near | 256 | 3 frames | 94.43% | 0.0480 | 99.37% |
| Routes | 1,024 | 3 frames | 93.45% | 0.3910 | 91.39% |
| Routes shifted | 1,024 | 3 frames | 89.32% | 0.5529 | 86.84% |

mIoU averages non-sky classes with nonempty union in the global confusion matrix. AbsRel is the mean absolute relative error on positive optical depths. δ₁ measures prediction/target ratios within a factor of 1.25. The [distance breakdown](reports/depth.json) explains why the route metric is large. Sub-metre samples contribute 82% of the relative error. Reporting only depths ≥1 m gives 0.072 and hides this problem. At 150–250 m the absolute error is also high. The fixed palette and haze are strong shortcuts, so no real monocular depth performance is claimed.

The [stage-two report](reports/bev.json) compares 24,910 observed cells from 140 independent clips on 20 test flights. Training used 620 clips. Inputs are projected first-stage predictions for the most recent view pair with a three-frame image history. The simulator's ground, top and class maps only provide targets. In closed loop, the projector also aggregates recent observations.

| BEV result | mIoU | Ground MAE m | Top MAE m | Top underestimated by >2 m |
| --- | ---: | ---: | ---: | ---: |
| Geometry | 58.51% | 2.33 | 4.53 | 3.54% |
| Raw correction | 63.75% | 1.25 | 2.33 | 13.91% |
| Guarded, used for planning | 63.75% | 1.23 | 4.51 | 2.18% |

The [export check](reports/export.json) tested one, two and three frames over 12 clips each. Missing frames use zero projection matrices. No class mismatches occurred on the sample. Median CPU time for one complete image-model call on this host with a single ONNX Runtime thread was 31.2 ms. This excludes rendering, BEV projection, planning and control. The 149,311-parameter image graph is 800,116 bytes, and the 27,156-parameter BEV graph is 113,544 bytes. The separate urban detector is larger and uses a different domain.

## Quick GPU check

Use the bundled weights to fly first. For a small training check, the quick preset generates only the first 16 clips of each training source and 8 clips of each of three development splits in a temporary folder. It fine-tunes the supplied temporal model for one epoch, skipping pretraining. At batch size two this is 16 optimizer updates. The scratch folder is removed on normal exit, including when Python raises an exception. Outputs go to `runs/quick` by default. These checks do not replace the published evaluation.

```bash
python -m pip install -e '.[vision,onnx]'
bevflight run --scene canal --mode torch-bev --device auto --memory-gib 3
python tools/benchmark_devices.py --device auto --repeats 3
python -m bevflight.vision.train_range --quick --device auto --memory-gib 3 --batch 2 --threads 2 --lr-factor 0.1 --noisy
```

The [M4 measurements](reports/devices.json) cover two cameras, up to three frames, and the two trained networks on the same canal mission. One warm-up flight per backend was discarded. The order rotates over three measured flights. Each reached the goal at simulated time 49.4 s with 50 updates and 10 replans. The table gives medians across flights of the within-flight percentiles. Inference includes tensor transfers, host readback and the BEV correction guard. Wall time includes rendering the input, inverse projection, planning, the simulated plant and memory sampling. It excludes imports, checkpoint loading and writing the replay.

| Backend | Inference p50 | Inference p95 | Wall time | Largest MPS sample |
| --- | ---: | ---: | ---: | ---: |
| ONNX Runtime, one CPU thread | 31.24 ms | 33.48 ms | 2.14 s | — |
| PyTorch, two CPU threads | 17.80 ms | 18.24 ms | 1.44 s | — |
| PyTorch, MPS | 9.03 ms | 18.58 ms | 1.04 s | 124 MiB |

Median PyTorch inference sped up by 1.97× on MPS. The 95th percentile was slightly higher. The sampled driver allocation is not a continuous high-water measurement or the total memory used by the machine. In the CLI, `single`, `temporal` and `torch-bev` use PyTorch. The last of these runs both networks. The traditional `two-stage` mode uses ONNX Runtime on CPU. With `--device auto` the PyTorch CLI prefers MPS, then CUDA, then CPU. Use `--device mps` to require the Apple GPU. CPU handles A*, the geometry and the flight dynamics in every mode.

## Rebuild the checkpoints

No training is required to use the demos. The full recipe uses roughly 16 GiB of disposable synthetic data. A small check may limit the number of training clips via `--limit`, which shortens optimization but does not shrink pre-generated splits. On Apple GPUs the trainer can use `--device mps --memory-gib 3 --batch 2 --frames 3`. That is a per-process allocator limit, not a cap on total system memory. The fixed three-frame settings avoided growth observed with changing sequence lengths. GPU runs may vary slightly by library version and hardware.

```bash
python -m pip install -e '.[dev,vision,export]'
python -m bevflight.vision.corpus --workers 2 --split wide routes dev near_dev routes_dev
python -m bevflight.vision.collect --flights 160 --quota 18 --workers 2
python -m bevflight.vision.collect --split rollouts_test --flights 20 --quota 7 --workers 1

python -m bevflight.vision.train_range --device cpu --batch 4 --threads 4 \
  --pre-epochs 4 --temporal-epochs 0 --out runs/long-gdn
python -m bevflight.vision.train_range --device auto --batch 2 --threads 2 --frames 3 \
  --init runs/long-gdn/pre-best.safetensors --pre-epochs 0 --temporal-epochs 1 \
  --limit 1024 --rollouts --out runs/demo-gdn
python -m bevflight.vision.train_range --device auto --batch 2 --threads 2 --frames 3 \
  --init runs/demo-gdn/temporal-best.safetensors --pre-epochs 0 --temporal-epochs 1 \
  --noisy --lr-factor 0.50 --limit 576 --rollouts --out runs/noisy-gdn
python -m bevflight.vision.export --checkpoint runs/noisy-gdn/temporal-best.safetensors --output runs/temporal.onnx
python tools/train_bev.py --model runs/temporal.onnx
```

The [pretraining curve](reports/long-gdn.json) selected epoch 3 of 4 by the four-way development score. Two short GPU passes used [1,536](reports/demo-gdn.json) and [864](reports/noisy-gdn.json) updates, reading prefixes of three sources, so the later pass overlaps the earlier one. The original variable-length GPU attempt hit its configured 3 GiB limit. The retained passes used fixed windows and batch two, with sampled driver allocations around 1.1 GiB. The city and BEV trainers also used MPS. The shipped stage-two model, like the other trained components, has its own weights. See [automatic collection](reports/collection.csv) and [training ranges](reports/training.json).

```bash
# Evaluate the included weights. To evaluate a new checkpoint, add --model to evaluate_vision.
python -m bevflight.vision.corpus --workers 2 --split dev test near_test routes_test
python tools/evaluate_vision.py
python tools/depth_buckets.py
python tools/inspect_export.py
```

### Earlier ablations

The [individual development records](reports/ablations) include the base, pyramid, gated, gated delta, reduced-data, augmentation, low-altitude and restoration runs. The unaugmented pyramid produced 97.5% clean and 54.4% shifted mIoU. A 2,600-step adaptation recovered shifted mIoU to 78.4%. The final range model instead perturbs images from the first pretraining batch. To reproduce the earlier optimizer budgets, use the following commands.

```bash
python -m bevflight.vision.corpus --split train dev near near_dev
python -m bevflight.vision.experiment --arch gated --output runs/gated.safetensors
python -m bevflight.vision.experiment --arch delta --pre 0 --init runs/gated.pre.safetensors --output runs/delta.safetensors
python -m bevflight.vision.experiment --arch pyramid --output runs/pyramid.safetensors
python -m bevflight.vision.experiment --arch pyramid --count 384 --output runs/small.safetensors
python -m bevflight.vision.experiment --arch baseline --output runs/base.safetensors
for arch in pyramid delta; do
  python -m bevflight.vision.experiment --arch "$arch" --pre 0 --temporal 2600 --augment --init "runs/$arch.safetensors" --output "runs/$arch-aug.safetensors"
  python -m bevflight.vision.experiment --arch "$arch" --pre 0 --temporal 2300 --refine --near-count 2048 --init "runs/$arch.safetensors" --output "runs/$arch-near.safetensors"
done
python -m bevflight.vision.restoration --init runs/pyramid-near.safetensors
```

The optional [Qwen3.5 tap and LoRA adapter](src/bevflight/vision/qwen.py) uses a local vision tower, selects valid layers from its actual depth, and has a random-config test. The aircraft demos were not trained with Qwen weights. Related reading includes [Simple-BEV](https://arxiv.org/abs/2206.07959), [Gated Delta Networks](https://arxiv.org/abs/2412.06464), [Gated Attention](https://arxiv.org/abs/2505.06708) and [LoRA](https://arxiv.org/abs/2106.09685). These compact implementations adapt ideas from the literature and do not claim model equivalence.

## Urban search

See [DATA.md](DATA.md) for training, map provenance, licensing and open-vocabulary limitations. All runs use an independent registration of public geodata ©swisstopo. Run these without access to the evaluator's reference polygons.

```bash
python tools/search_city.py --out runs/zurich
python tools/search_city.py --region 412.5 912.5 402.5 402.5 --out runs/second
python tools/search_city.py --region 412.5 812.5 742.5 742.5 --out runs/negative
python tools/search_city.py --query woodland --region 282.5 912.5 302.5 302.5 --out runs/wood
```

The [case records](reports/city) include pre-lock observations, acquisition time, post-flight reference checks and metrics. A search that runs out of survey legs reports `search_exhausted`. The final goal error for an exhausted run refers to the survey waypoint. A lock is required to declare a visual arrival.
