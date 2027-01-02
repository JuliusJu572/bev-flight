# BEV Flight

[中文](README.zh-CN.md) · [Interactive article](https://juliusju572.github.io/bev-flight/en.html) · [Report](REPORT.md) · [Illustrated PDF](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/BEV-Flight-en.pdf) · [69 routes](https://juliusju572.github.io/bev-flight/routes.html?lang=en) · [Download v0.2.0](https://github.com/JuliusJu572/bev-flight/releases/tag/v0.2.0)

Give an aircraft two endpoints and a preference for following a river. Can it work out where to turn as the river disappears behind the next building? Open the animation to follow the aircraft over a growing 2.5D map, see both cameras and step through each new A* plan.

[![Flying, sensing and replanning over a 3D survey of Zürich. Maps and imagery ©swisstopo](docs/media/preview.gif)](https://juliusju572.github.io/bev-flight/en.html?demo=bend#lab)

> **A personal reconstruction from memory.** At XPENG AEROHT I worked on an internal system using high-definition maps and matching 3D meshes from several regions in China. I recall a success rate above 80% on complex missions in those data. The original protocol and logs are unavailable for verification here. This recollection is independent of company disclosures. I rebuilt the public code, training pipeline and tests without company code, maps, model weights or flight logs. The new Zürich experiments use a different protocol and cannot be compared directly.

**Watch in 1080p**　[48 seconds of closed-loop simulation](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/Zurich-3D-1080p.mp4) · [27 seconds over the city mesh](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/Zurich-City-Tour-1080p.mp4)

The first film follows recorded planning and tracking decisions. The second uses a virtual camera to tour the city. The interactive replays let you switch between the surveyed surface, predictions, costs and the risk band. All flight cameras are simulated.

## Where did the aircraft see the building?

[Watch both cameras in 37 seconds](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/Zurich-Onboard-37s.mp4) · [Derive a fix and rerun the flights](ONBOARD.md) · [Building RGB](https://juliusju572.github.io/bev-flight/onboard/rgb-building.html?lang=en) · [Pond RGB](https://juliusju572.github.io/bev-flight/onboard/rgb-pond.html?lang=en)

[Pause the flight at second five](https://juliusju572.github.io/bev-flight/onboard/adaptive.html?paused&view=seen&at=5&lang=en). YOLO-Worldv2 receives the forward and downward RGB images. The system uses depth, attitude and a local 5 m map to align five rays across four poses. A wall 20.20 m forward, 4.99 m right and 18.49 m down triggers a right turn. [The pond at second ten](https://juliusju572.github.io/bev-flight/onboard/lake.html?paused&view=seen&at=10&lang=en) uses only forward semantic and range evidence for the final fix. Both cameras share an optical centre. Ranging comes from a simulated sensor.

Recompute both fixes with Python 3.10 or newer and the logs in this repository.

~~~sh
python3 tools/check_landmark.py examples/onboard/building --pixels
python3 tools/check_landmark.py examples/onboard/pond --pixels
python3 tools/check_decisions.py
~~~

In the [seven twin-camera comparisons](https://juliusju572.github.io/bev-flight/decisions/?case=new_absent-01&lang=en), switch policies, hide boxes and click a pixel to inspect body coordinates. In one case three rays landed accurately but a sports pitch was mistaken for a pool. The early vocabulary probe on orthoimagery is separate. Only the labelled map-assisted experiments use a survey or public land cover in later decisions. The detector itself receives RGB and candidate words.

## Three tests in new districts

[Inspect 648 route requests](https://juliusju572.github.io/bev-flight/missions/?panel=transfer&case=road-18&lang=en) · [Download transfer traces](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/bev-flight-transfer-traces.zip) · [Verify all three counts](tools/check_panel.py)

Three blocks outside training and selection test route completion, landmark grounding and sensitivity to similar nouns. The 360 routes use 720 endpoints separated by at least 25 m. Each of 15 families includes eight requests at each cruise target of 8, 12 and 20 m/s.

| Panel | Measured outcomes | Conditions |
| --- | --- | --- |
| [Known destinations](reports/missions/transfer.json) | Local **326/360**, survey-assisted **354/360** | Both check onboard observations. The latter uses prior survey heights and, for corridors, predicted probabilities informed by cantonal land cover. Counts include declines and continuous path audits. Neither arm recorded contacts or fence violations. |
| [Two cameras, no destination coordinates](reports/transfer24/onboard/columns/comparison.csv) | **143/168** mission passes, **138/168** after strict localization | No survey. Of 116 strict positives, 68 had box support and 48 relied on dense evidence. A further 22 absence controls stopped correctly. Disabling boxes left the strict total unchanged, with two gains and two losses. |
| [Water noun swaps](reports/transfer24/water/transfer-temporal.json) | **24/72 pairs** | The aircraft must respond to a present water subtype and ignore an absent alternative. Distinguishing a river, lake and pool remains difficult. |

Across 355 shared safe arrivals the earlier survey reduced yaw reversals of at least 10° from 4.27 to 2.95 per kilometre and replans from 8.20 to 7.94 per kilometre. References preserved position, velocity and acceleration at joins. On [road-18](https://juliusju572.github.io/bev-flight/missions/?panel=transfer&case=road-18&lang=en) the aircraft arrived but spent only 77.86% of its path in the corridor, so the request failed. Only complete arms have panel rates. The [288 review routes](reports/missions/review.json) informed development and are kept separate.

## Explore the flights

| Question | Try this |
| --- | --- |
| [What if the road breaks up?](https://juliusju572.github.io/bev-flight/courses/road.html?lang=en&at=24&view=seen&paused) | Compare two arrivals, the 10 m preference band and the unchanged 20 m evaluation. |
| [How can a detour take you farther away?](https://juliusju572.github.io/bev-flight/courses/barrier.html?lang=en&at=45&view=seen&paused) | The positions diverge at 45.8 s. Compare straight-line and [remaining distances](reports/extended/control/barrier.json) around a row of trees. |
| [Two estimates of the same street](https://juliusju572.github.io/bev-flight/forecast/?lang=en) | Compare 13 map predictions and three exposures on 24 tiles. Drag the divider and inspect probabilities in any 5 m cell. |
| [Which pixels triggered that turn?](https://juliusju572.github.io/bev-flight/decisions/?lang=en) | Compare seven paired camera examples. Inspect boxes, pixels and 3D locations by pose and download the selected records. |
| [Why slow down here?](https://juliusju572.github.io/bev-flight/courses/sight.html?lang=en&at=46.8&view=seen&paused) | Compare one clock change with 19 plan updates on the same launch. |
| [91 observations. How many replans?](https://juliusju572.github.io/bev-flight/courses/bend.html?lang=en&at=24&view=seen&paused) | Distinguish the blue release from the red braking option. Inspect speed, yaw and distance. |
| [How do you pass treetops at a fixed level?](https://juliusju572.github.io/bev-flight/courses/recovery.html?lang=en&at=28&view=seen&paused) | Switch between two arrivals from the same launch. See [all eight records](reports/extended/control/recovery.json), including timeouts. |
| [Can it fly through a gap at a fixed height?](https://juliusju572.github.io/bev-flight/en.html?demo=grove#lab) | Show the risk band and watch the route pass between buildings and trees. |
| [Why did it turn back?](https://juliusju572.github.io/bev-flight/en.html#results) | Compare two recorded flights from the same start and step through the progress check. |
| [How can it search without target coordinates?](https://juliusju572.github.io/bev-flight/en.html?demo=stadium#lab) | Watch the nadir camera detect an oval track. Repeated sightings set the new goal. |
| [Can it search by name?](https://juliusju572.github.io/bev-flight/targets.html?lang=en) | Compare CLIP and YOLO-World on 100 matched nadir views. [Seven text-guided tests](reports/grounding-check.json) include changing the prompt on the same survey. |
| [Does a replan cause a jolt?](https://juliusju572.github.io/bev-flight/en.html?demo=crossing#lab) | Switch between handoff methods and inspect velocity, acceleration and jerk. |
| [Six more flights. Which routes help?](https://juliusju572.github.io/bev-flight/sorties.html?lang=en) | Compare six pairs of autonomous collections, camera inputs, sports-field coverage and transfer scores. |
| [Which cell contains that roof?](https://juliusju572.github.io/bev-flight/collect.html?lang=en) | Select a pixel from five camera angles. Read the depth, weak label and 3D position. |
| [Turn right at a building, then left](https://juliusju572.github.io/bev-flight/changes.html?case=roof&lang=en) | Compare a stop after an unconfirmed search with a turn after three sightings, starting from the same launch. |
| [Which junction did it see?](https://juliusju572.github.io/bev-flight/cues.html?case=north-road-08&lang=en) | Inspect four ways of combining geographic evidence. Check the votes and the position error at a mistaken turn. |
| [Can it take a bend at speed?](https://juliusju572.github.io/bev-flight/speeds.html?case=bend&lang=en&v=20) | Align 8, 12 and 20 m/s flights. Compare speed, path and yaw against the [flight envelope](AIRFRAME.md). |
| [What happens as a landmark appears?](https://juliusju572.github.io/bev-flight/districts.html?trial=t-water-04&lang=en) | Filter 408 flights by speed, objective and outcome. Jump into a 3D replay at the chosen instant. |
| [Does a smaller model change the path?](https://juliusju572.github.io/bev-flight/trials.html?case=relief-05&lang=en) | Scrub through another 96 pairs of flights and inspect the aircraft positions at the same simulated time. |
| [How fast are inference and A*?](https://juliusju572.github.io/bev-flight/runtime.html?lang=en) | Compare devices, precision and sensor rigs. Inspect weight size, runtime memory and execution format separately. |
| [Can I change the destination?](https://juliusju572.github.io/bev-flight/plan.html?lang=en&case=grove) | Move the endpoints, add stops and exclusions, then export JSON for a new local simulation. |

[Explore 53 km² of Zürich in 3D](https://juliusju572.github.io/bev-flight/city.html?lang=en). The [six simulation packs](DATA.md) cover 98 separate 1 km² tiles, 51 of which also appear in the web atlas. Surveyed walls, roofs, terrain and aerial photography form the city. Five central tiles support 10 cm imagery for display. The sensor and training renderer use 50 cm imagery. Wall finishes and vegetation details are procedural. An extra eight tiles with engineered basins were reserved for future training and used only to check acquisition. [Compare both views](https://juliusju572.github.io/bev-flight/media/compare.html?lang=en) · [Data and processing](DATA.md)

## Fly locally

Extract the [local bundle](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/bev-flight-0.2.0-local.zip) and enter `bev-flight-0.2.0`. It contains the source, five demo tiles, missions and portable models. For playback only, get the separate [offline gallery](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/bev-flight-0.2.0-viewer.zip) and follow `START.txt`.

The commands below use macOS or Linux, Python 3.10+ and an OpenGL 3.3 context. The local experiments used Python 3.12.

~~~sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[city]'
bevflight zurich --scene grove --profile portable --lang en --out runs/grove
~~~

Open `runs/grove/replay.html` offline. The folder also contains the mission, metrics, replanning events and three-axis traces. With a C compiler, `python -m pip install ./accelerators/rays` speeds up geometry and search.

~~~sh
bevflight zurich --scene bend --compare corridor --out runs/river
bevflight zurich --mission examples/missions/stadium.json --out runs/stadium
~~~

### Find a cue with two onboard cameras

`rig` uses forward and downward cameras fixed to the body. This example uses the supplied pixel model with simulated range and runs without the external detector. For YOLO-Worldv2 boxes, follow the [camera instructions](ONBOARD.md) to supply the weights and switch to `--mode pair`.

~~~sh
bevflight rig --mode dense --columns adaptive --lang en --out runs/local-rig
bevflight rig-water --temporal --lang en --out runs/local-water
python3 tools/check_landmark.py runs/local-water --pixels
~~~

### Repeat a coordinate-guided route

All five examples run from the source bundle. The last four use the four extra mesh tiles. The simulator uses the mesh to generate observations. Survey-enabled planning can consult noisy heights acquired on an earlier autonomous flight. Timeouts in the comparison also have complete replays and logs.

These commands use the same native texture statistics extension as the evaluation. A C compiler is required.

~~~sh
python -m pip install ./accelerators/rays
bevflight course --perturb --method repair --compare local --lang en --out runs/bend
bevflight course --case transfer/low-16 --map-root examples/transfer \
  --method elastic --compare repair --lang en --out runs/gap
bevflight course --case transfer/low_gate-03 --map-root examples/transfer \
  --method sightline --compare elastic --lang en --out runs/blind
bevflight course --case review/road-24 --map-root examples/east \
  --method link --compare passage --lang en --out runs/road
bevflight course --case review/low-18 --map-root examples/valley \
  --method connected --compare elastic --out runs/trees
~~~

### Compare with map-assisted search

The separate `survey` experiment uses a steerable inspection camera and an aerial prior. The second command asks for a 140 m right turn leg at a building, followed by 140 m to the left. Copy an [example request](examples/zurich/survey.json) into a file, change the heading, scan budget or sentence and pass it with `--request`.

~~~sh
bevflight survey --list --lang en
bevflight survey --case building-01 --lang en --out runs/roof
bevflight survey --case water-01 --cover examples/zurich/survey-map \
  --registration examples/zurich/registration/registration.onnx --topology --lang en --out runs/water
bevflight zurich --scene bend --speed-cap 9 --compare speed-cap --lang en --out runs/pace
~~~

Portable loads four ONNX files totalling about **2.02 MiB** and defaults to CPU inference. All five cameras share one image network. The range-refined forward path uses **437,889 trained parameters** across three active networks. Maps, graphics and runtime allocations take additional memory. A second option replaces four-rotation averaging with one pass and gated fusion. It uses **545,560 trained parameters**. The four ONNX files below total **700,949 bytes**. Some weights use FP8 storage and decode to higher precision for computation. This example reuses projected samples and enables native texture statistics.

~~~sh
python -m pip install ./accelerators/rays
bevflight zurich --scene grove --profile portable \
  --deploy examples/zurich/deploy/portable-fp8fit-r1 \
  --fusion examples/zurich/fusion/fp8fit.onnx \
  --reuse-scan --fast-texture --lang en --out runs/compact
~~~

To run Large on Apple silicon, install PyTorch and download the optional encoder.

~~~sh
python -m pip install -e '.[vision]'
python tools/fetch_encoder.py --size large
bevflight zurich --scene grove --profile large --device mps --memory-gib 3 --out runs/large
~~~

The 3 GiB setting limits the PyTorch MPS allocator. Loading weights, CPU arrays, the renderer and browser also use unified memory. Small, Base and Large each require a separate upstream checkpoint. [Model credits and conditions](THIRD_PARTY.md) · [Training, evaluation and resource use](EXPERIMENTS.md)

## Why maintain a map?

One aircraft flies among mostly static obstacles. Moving a few metres can uncover a roof edge or a bank that was hidden in the previous frame. Combining those observations in a common world frame lets the policy use what it saw earlier. A simulated camera can generate many labelled sequences without expert pilot demonstrations. Changing a river preference only changes the planning rules.

1. [Perception](src/bevflight/vision/urban.py) predicts depth and semantics, then uses camera pose, sparse depth and noisy surface returns to estimate ground, top height and class probabilities. The nominal footprint extends 200 m forward, 100 m aft and 100 m to either side. Occlusions leave holes.
2. [Memory](src/bevflight/memory.py) integrates up to five observations. Each column carries a distribution over classes, height statistics and a range interval. Nearby cells span 5 m. Distant cells merge into 20 m blocks.
3. [Weighted A*](src/bevflight/planner.py) searches over altitude, heading and incoming motion at each horizontal location. Several reachable frontiers compete. Unknown continuations contribute estimates only. Contact and explicit exclusions block motion. **The 5 m band around obstacles is traversable** and adds cost. River and building preferences use probabilities.
4. [Trajectory stitching](src/bevflight/stitch.py) tests quintic joins from the current state to a new route. [Cruise and comfort](src/bevflight/comfort.py) account for forward, lateral and vertical motion. A 10 Hz point-mass simulator tracks the trajectory with 1 Hz sensing.

## Read the results

- The [primary benchmark](reports/urban-results.json) uses five development tiles. Large completed **96/96**, or 12/12 in each of eight families. **15/15** negative controls behaved as expected. There were no simulated contacts across these sets. All 40 flights that entered the band completed. It accounted for 6.36% of distance. With an 8 m/s target and standard airframe limits, 10 runs exceeded an additional historical speed budget of 9 m/s. Peak speed was 9.57 m/s. The original audit retains those flags. The three launches per route are correlated.
- One original route was disconnected. Counting its three launches as misses gives **81/84** on the original seven-family list. The revised set retains the three as no-path controls and adds a connected route. [Gallery runs](reports/demo-catalog.json), 12 paired river-off comparisons and [extra flights on eight more tiles](reports/transfer-flights.json) stay separate.
- The [eight-tile perception check](reports/urban-reserve.json) compares matched visible cells. On clean views Large achieved **61.57%** five-frame BEV mIoU. Top-height MAE fell from **0.2809 m** with one frame to **0.1895 m** with five. Scores vary by neighbourhood. Sports areas remain a weak class.
- The [five-frame study on 16 additional tiles](reports/fusion/transfer.json) has 192 clips and 1,344 poses. With matched image perturbations, BEV mIoU was **53.83%** for Lite, **63.38%** for Large, **64.94%** for four-pass Portable and **64.73%** for single-pass FP8 fit. The configurations change both model and camera count. FP8 fit passed **95/96** [main missions](reports/fusion/flights/fp8fit.json). Its only miss arrived but followed the water for 40.15% of the trip, short of the required 80%.
- The [district suite](reports/districts/view.json) includes 120 missions and 240 distinct endpoints. The basic onboard model passed **107/120**. Supplying a predicted aerial connectivity prior for the 24 road and river tasks brought the result to **120/120**. A [separate suite](reports/expansion/tasks.json) adds 192 distinct endpoints. With the same prior policy, Lite and FP8 fit each passed **96/96**. The prior supplies no flight heights.
- The [21 diagnoses](FAILURES.md) explain the original missed arrivals with one-change-at-a-time probes. That historical regression went from 69/90 to 90/90 reachable cases.
- The [automatic collector](reports/collection.json) recorded 285 timestamps and 1,425 views on 19 training tiles, including a timeout. These examples were collected after selection and are available for reuse.

The simulator assumes calibrated cameras, known pose and bounded range errors. A mislabelled building can still be avoided when the geometry survives. An entire surface shifted downward can defeat the proximity cost. The primary visual searches cover clay courts and running-track stadiums. The original language interface remained a proposal. The simulator accepts structured tasks and a bounded Chinese and English grammar for relative turns. The separate open-vocabulary experiments do not establish general language understanding. There is no hardware interface, wind model or flight certification. Do not use these routes for real flight.

## License and credit

From v0.2.0, original contributions use a [custom noncommercial source-available license](LICENSE). Military uses and [training Claude](DECLAUDE.md) are prohibited. Redistribution and network service require corresponding source for the version in use under the same license. These terms have not received legal review. Earlier [MIT grants](LICENSES/MIT-v0.1.0.txt) remain in place. Maps and imagery **©swisstopo**. Additional land cover from **GIS-ZH, Kanton Zürich, Amtliche Vermessung**. External models, geodata and dependencies retain their own terms.
