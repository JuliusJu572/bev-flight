# BEV Flight

**A small, inspectable simulator for aerial navigation with a 2.5D map, 3D A* and continuous replanning.** A separate Zürich demo searches for a football pitch without knowing its coordinates.

[中文说明](README.zh-CN.md) · [Interactive article](https://juliusju572.github.io/bev-flight/en.html) · [中文互动博客](https://juliusju572.github.io/bev-flight/) · [27-second film](https://juliusju572.github.io/bev-flight/media/flight.mp4) · [How to reproduce the runs](EXPERIMENTS.md)

[![A survey aircraft confirms a pitch, retargets, and follows a canal in simulation. Zürich imagery ©swisstopo.](docs/media/preview.gif)](https://juliusju572.github.io/bev-flight/en.html)

This personal project grew out of my work on aerial perception, planning and control at XPENG AEROHT. I rebuilt these ideas independently using memory, procedural scenes and public geodata. This implementation differs from the internal repository. It contains no company source, data, model weights or benchmarks. The results here are new simulations. There is no company endorsement or aircraft interface.

## Start with a flight

All nine [standalone replays](docs/demos) work offline. Download a file and open it in a modern browser. The main view follows the aircraft. Drag to orbit, use the 2D map to inspect cells, and click a timeline mark to visit a new plan. The right panel can show the front and nadir views, camera samples, labels or optical depth. The interactive player honours reduced-motion preferences.

| Replay | What to inspect |
| --- | --- |
| [Zürich search](https://juliusju572.github.io/bev-flight/demos/zurich.html?lang=en&at=53&feed=rgb&speed=1) | Watch 54–56 s. A three-sighting lock replaces the survey waypoint. Switch from Truth to Observed. |
| [Canal and rooftop bans](https://juliusju572.github.io/bev-flight/demos/canal.html?lang=en&at=12) | Compare the same two-stage network with mission rules on and off. |
| [Low slalom](https://juliusju572.github.io/bev-flight/demos/grove.html?lang=en&at=13) | Altitude is fixed at 10 m. There is no vertical escape. |
| [Handoff](https://juliusju572.github.io/bev-flight/demos/crossing.html?lang=en&at=11) · [Cruise](https://juliusju572.github.io/bev-flight/demos/comfort.html?lang=en) | Compare a raw switch with a C² bridge, and inspect longitudinal, lateral and vertical signals. |
| [River](https://juliusju572.github.io/bev-flight/demos/river.html?lang=en) · [Buildings](https://juliusju572.github.io/bev-flight/demos/campus.html?lang=en&view=cost) · [Estuary](https://juliusju572.github.io/bev-flight/demos/estuary.html?lang=en) · [Skyline](https://juliusju572.github.io/bev-flight/demos/skyline.html?lang=en) | Compare a preference, a hard exclusion, long-range memory and a climb. |

## Run it locally

Python 3.10+ and NumPy suffice for the geometric simulator. Start in a clone of the repository. On Windows, use the activation script under `.venv\Scripts`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
bevflight list
bevflight run --scene river --compare mission --out runs/river
```

Open `runs/river/replay.html`. The same directory contains the settings, metrics, a revision log, position and command samples, three-axis comfort traces and the piecewise reference trajectories. Alternative runs get their own subdirectory.

```bash
# Run both ONNX stages. No training step or model download is needed.
python -m pip install -e '.[onnx]'
bevflight run --scene canal --mode two-stage --compare mission --out runs/canal
bevflight run --scene grove --mode two-stage --compare sensor --out runs/grove

# Use the separate urban model with public imagery and simulated range.
python -m pip install -e '.[city]'
python tools/search_city.py --query 'soccer field' --lang en --out runs/zurich
```

The last command takes a search area and a phrase. The pitch coordinates and reference mask are absent from the detector inputs. The local model also accepts woodland. The optional [YOLO-World adapter](DATA.md#optional-open-vocabulary-detector) takes user-supplied weights. School prompts are experimental. The original natural-language mission layer remains future work.

### Accelerate both perception stages

```bash
python -m pip install -e '.[vision]'
bevflight run --scene canal --mode torch-bev --device auto --memory-gib 3 --out runs/accelerated
```

Auto selects MPS on Apple silicon, CUDA when available elsewhere, and CPU otherwise. The 3 GiB budget limits the MPS allocator in this process. Geometry and planning stay on CPU. In a [canal benchmark on an M4](reports/devices.json), median PyTorch inference time for the two networks fell from 17.80 ms on two CPU threads to 9.03 ms on MPS. The warmed simulation took 1.44 s and 1.04 s respectively, excluding model loading and HTML generation.

To try a short training pass, run `python -m bevflight.vision.train_range --quick --device auto --noisy --lr-factor 0.1`. This makes 16 updates from 32 training clips by default, writes separate checkpoints to `runs/quick` and removes the scratch dataset. [How the timing and training checks work](EXPERIMENTS.md#quick-gpu-check)

## How it fits together

1. **Observe.** The [camera rig](src/bevflight/vision/camera.py) renders two views. A shared [multiscale encoder](src/bevflight/vision/range_model.py) uses gated attention. [Pose-aware fusion](src/bevflight/vision/temporal.py) warps prior features with predicted depth. A gated delta update combines evidence.
2. **Build the map.** [Inverse projection](src/bevflight/vision/projection.py) checks world columns at multiple heights. The optional [second network](src/bevflight/vision/bev.py) consumes the projected depth and semantic evidence. A 5 m column records terrain, top height and classes. [Memory](src/bevflight/memory.py) compresses distant blocks to 20 or 30 m while retaining an observation mask.
3. **Plan.** [A*](src/bevflight/planner.py) expands position, altitude, heading and incoming motion type. [Mission costs](src/bevflight/mission.py) price proximity and enforce exclusions. Reverse Dijkstra guides the search. A virtual tail ranks reachable frontiers and never becomes an executable command.
4. **Fly.** [Trajectory timing](src/bevflight/trajectory.py) limits speed and derivatives. A [quintic bridge](src/bevflight/stitch.py) matches position, velocity and acceleration at a change of plan. The [plant](src/bevflight/tracking.py) tracks the reference with lag and slew limits. The [scorer](src/bevflight/simulation.py) checks the swept footprint against scene truth.
5. **Learn from failures.** [Automatic collection](src/bevflight/vision/collect.py) records turns, replans, low clearance and stops from simulator flights. The [city search](src/bevflight/city.py) uses an independent urban semantic model, a visual check for pitch markings and [multi-pose confirmation](src/bevflight/exploration.py).

## What the runs show

| Experiment | Result |
| --- | --- |
| [Frozen-map A*](reports/search.csv) | Same costs on 18 feasible maps, 2 impossible. Expanded states fell from 4,205,866 to 478,428. |
| [Cruise](reports/comfort-full.csv) vs [original timing](reports/comfort-off.csv) | Mean time in band rose from 17.9% to 82.9%. Timing alone scored 84.4%. |
| [Handoffs](reports/raw.csv) | Mean per-flight peak command change at a replan fell from 3.76 to 0.20 m/s. |
| [512 held-out synthetic views](reports/test.json) | Three-frame mIoU 95.99% clean and 86.40% shifted. The shifted segmentation target of 90% was missed. |
| [Closed loop](EXPERIMENTS.md#closed-loop) | On 90 reachable starts, visible columns and ideal camera pixels each completed 90, learned depth with geometry completed 75 and the second BEV stage completed 69. |
| [Model footprint](reports/export.json) | The two synthetic ONNX graphs total 913,660 bytes. The urban model is separate. |

**Simulation only.** This is a point-mass study with a swept radius, static height columns and known poses. It does not model overhangs, other aircraft, wind, actuator dynamics or real navigation uncertainty. The synthetic renderer has strong colour and haze cues. The Zürich demo uses measured map surfaces to simulate range. Neither mode establishes real-world safety.

## Attribution

Original source code is under the [MIT License](LICENSE). Zürich imagery, terrain, surface and derived map material are credited to **©swisstopo** and have [separate data terms](DATA.md). Preserve the credit when sharing the demo. No third-party detector or language-model weights are included.
