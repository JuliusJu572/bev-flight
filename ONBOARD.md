# From camera pixels to aircraft coordinates

[中文](ONBOARD.zh-CN.md) · [Project](README.md) · [37-second film](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/Zurich-Onboard-37s.mp4) · [Inspect a pixel](https://juliusju572.github.io/bev-flight/rig.html?lang=en) · [Building RGB](https://juliusju572.github.io/bev-flight/onboard/rgb-building.html?lang=en) · [Pond RGB](https://juliusju572.github.io/bev-flight/onboard/rgb-pond.html?lang=en)

The request was “When you see a building, turn right and fly 140 m, then turn left and fly 140 m.” No building coordinates were provided. At 5 s the forward and downward cameras each contributed one pixel. Combined with three earlier poses, the selected surface point was 20.20 m ahead, 4.99 m to the right and 18.49 m below the aircraft. It triggered a turn. The aircraft never aimed for a point inside the wall.

| Online simulation | Poses | Box-supported rays | Forward / right / down (m) | Mean separation |
|---|---:|---:|---:|---:|
| [Building, initial head](https://juliusju572.github.io/bev-flight/onboard/flight.html?paused&view=seen&at=5&lang=en) | 4 | 5 / 5 | 20.35 / 6.75 / 19.42 | 1.23 m |
| [Building, adaptive](https://juliusju572.github.io/bev-flight/onboard/adaptive.html?paused&view=seen&at=5&lang=en) | 4 | 5 / 5 | 20.20 / 4.99 / 18.49 | 0.55 m |
| [Pond, detector on](https://juliusju572.github.io/bev-flight/onboard/lake.html?paused&view=seen&at=10&lang=en) | 3 | 0 / 3 | 104.14 / −30.26 / 70.48 | 1.20 m |
| Same pond, detector off | 3 | 0 / 3 | 104.14 / −30.26 / 70.48 | 1.20 m |

These four rows represent two unique commands. The last column averages the 3-D distances from the fused point to the renderer’s first hit for each accepted ray. Different heads can select different points on the same building. This measures agreement for those rays. It cannot establish absolute accuracy relative to a fixed landmark or flight safety.

The water example illustrates why detector use and decision evidence need separate records. The detector ran on eleven image pairs. Only forward semantics and ranging at seconds 8, 9 and 10 contributed to the fix. Disabling the detector produced the same 10 Hz flight log byte for byte. A negative right component means left. The swisstopo layer calls this small pond a lake. The rasterized footprint occupies 77 connected cells, about 1,925 m².

## Recompute a fix with the standard library

[Download five offline viewers and ten logged runs](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/bev-flight-onboard.zip) · [Ray ledger](reports/paired/reprojection.json) · [Independent checker](tools/check_landmark.py)

Use Python 3.10 or newer. Run the first two commands in the source tree without any extra downloads. The third checks the first five records in the archive. Use `check_ports.py` at the end of this guide to check the additional five records with raw camera data. Alternatively, run the last command from the extracted onboard directory. The fifth record repeats the adaptive building run on CPU.

~~~sh
python3 tools/check_landmark.py examples/onboard/building --pixels
python3 tools/check_landmark.py examples/onboard/pond --pixels
python3 tools/check_landmark.py bev-flight-onboard.zip --pixels
python3 check_landmark.py . --pixels
~~~

The checker reads command.json, flight.csv and localization.json from each run. It reconstructs camera and body rotations, validates time, box inclusion, pose separation, joint votes and the final body-frame coordinates. This requires no maps, PyTorch, NumPy or weights. A separate [post-flight check](tools/live_reprojection.py) uses the scene to score occlusion and class correctness.

## Is a box enough to turn?

Open the [seven camera comparisons](https://juliusju572.github.io/bev-flight/decisions/?lang=en). Each lets you pair any two of 22 policies. Hide the boxes, magnify a point and click its row. Body coordinates change with the exposure. The path drawing comes from flight logs. The detector never receives that plot.

- [A false turn](https://juliusju572.github.io/bev-flight/decisions/?case=new_absent-01&lang=en) at 16 s started with forward pixel (357, 337) on a sports pitch. A swimming pool box covered it. All three selected lifts were within a metre of their own reference hits. All three had the wrong class. The adaptive policy stopped after 36 image pairs.
- [A missed cue](https://juliusju572.github.io/bev-flight/decisions/?case=new_water-01&lang=en) had visible water in both cameras but no water detections throughout the scan. The adaptive model made no fix. One map-assisted experiment confirmed from three poses at 24 s using a previous survey and cantonal land-cover fractions.
- [One recognition event and four turns](https://juliusju572.github.io/bev-flight/decisions/?case=new_four_turns-03&lang=en) begin at 5 s. Relative displacements in the instruction trigger the later turns.

Run the first command from the checkout to recompute [all seven comparisons](reports/paired/decisions.json). The second accepts the JSON export at the foot of the viewer. Both use the standard library.

~~~sh
python3 tools/check_decisions.py
python3 tools/check_decisions.py new_absent-01-comparison.json
~~~

The checker verifies box geometry and weight, optical depth, attitude, cell selection, time votes and the final coordinates. WebP previews and hashes of original RGB bytes serve different purposes. Recalculation uses the logged depth and labels. It cannot independently verify model outputs or land cover from preview images. The 753 rays come from 154 policy records sharing just seven launches.

## What the detector receives

1. The [simulator](src/bevflight/paired.py) renders synchronized 480 × 480 RGB views. The lenses are co-located, looking 12° and 90° below the body axis. Each has a 100° field in both directions. Both follow pitch, yaw and roll. Their 22° overlap gives corroboration without a stereo baseline.
2. The [isolated process](tools/rig_worker.py) reads exactly 1,382,400 bytes per shutter, forward first. It receives RGB and a fixed 12-phrase vocabulary. YOLO-Worldv2 returns words, scores, boxes and a SHA-256 of the two input images. The 0.015 threshold retains candidates. A single box cannot authorize a turn.
3. [Image and column heads](src/bevflight/vision/rig_fusion.py) also receive known pose, 12 × 12 sparse depth anchors per camera and noisy visible-column tops. The simulator supplies ranging. This is range-assisted perception.
4. The [projection module](src/bevflight/vision/rig_pair.py) lifts optical Z for individual pixels. A box may straddle wall, roof and background. [Association](src/bevflight/vision/consensus3d.py) aligns the estimated positions in the world frame, finds 5 m column candidates and checks 3-D support. At least three poses must be separated by at least 3 m within five seconds. Each accepted point must lie within 2.5 m of the proposal.
5. [The command state machine](src/bevflight/instructions.py) changes the requested heading and displacement. Planning, trajectory joins, exclusion rules and collision checks still apply.

Pixel centres are zero-based. θ denotes downward tilt relative to the fuselage and z is optical depth. World axes are east, north, up. Aircraft axes are forward, right, down.

~~~text
f = 240 / tan(50°)
x = (u − 239.5) / f
y = (v − 239.5) / f
p_body(t) = z · [cos θ − y sin θ, x, sin θ + y cos θ]
p_world(t) = position(t) + R_world←body(t) · p_body(t)
p_body(now) = R_world←body(now)ᵀ · (fused_world − position(now))
~~~

These equations assume a common optical centre at the aircraft reference point. A real lever arm adds a translation. Early vocabulary probes, prior-assisted steerable-camera flights and live rigid-camera runs have separate input boundaries and separate scores.

## Run a new simulation

Install the city dependencies as in the [README](README.md). These two examples use the packaged meshes and no external detector.

~~~sh
bevflight rig --mode dense --columns adaptive --lang en --out runs/local-rig
bevflight rig-water --temporal --lang en --out runs/local-water
python tools/check_landmark.py runs/local-water --pixels
~~~

For the detector study, review the [third-party terms](THIRD_PARTY.md) first. Use an independent Python environment and obtain the detector and CLIP weights under their separate terms. The example uses Apple GPU. Replace mps with cpu for CPU detection.

~~~sh
python3 -m venv runs/text-env
runs/text-env/bin/python -m pip install 'ultralytics==8.4.271' \
  'https://codeload.github.com/openai/CLIP/zip/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6'
python tools/fetch_target.py --model world
bevflight rig --mode pair --columns adaptive --device mps --memory-gib 1.8 \
  --weights runs/targets/yolov8m-worldv2.pt --detector-interpreter runs/text-env/bin/python \
  --out runs/rig --lang en
python tools/check_landmark.py runs/rig --pixels
bevflight rig-water --temporal --device mps --memory-gib 1.8 \
  --weights runs/targets/yolov8m-worldv2.pt --detector-interpreter runs/text-env/bin/python \
  --out runs/pond --lang en
~~~

Initializing the vocabulary may fetch CLIP features on first use. The memory option limits the detector’s MPS allocator. ONNX, the scene, the browser and other processes need additional memory. Pass --tables-only to omit the viewer.

The pair mode requires at least one supporting box. Repeat requires one per accepted pose. Hybrid permits independent semantic and range confirmation. Dense runs without a detector. Front and down restrict only the recognition path, leaving both cameras on the safety controller. Inspect proof → observations in localization.json to see which boxes actually voted.

Validated only in static Zürich simulation. Do not use these routes for real flight. Maps and imagery ©swisstopo.

## Inspect the original camera input

- [Approaching a building](https://juliusju572.github.io/bev-flight/onboard/rgb-building.html?lang=en) shows six synchronized exposures. At 5 s, look for (282, 357) in front and (287, 22) below. Switch off the boxes or the crosshairs independently.
- [Approaching a small pond](https://juliusju572.github.io/bev-flight/onboard/rgb-pond.html?lang=en) keeps eleven exposures. The evidence panel identifies rays selected at the end of the search. Earlier frames do not pre-display a future fix.

I rendered each pose again and compared the raw RGB digest against the detector log. [All 17 pairs matched](reports/paired/inputs.json). The viewer decompresses the lossless data for each exposure and checks the SHA-256 of each image and the pair. It flags browsers unable to run this check. Each download contains 1,382,400 bytes, forward then down. Read it with `np.fromfile(path, np.uint8).reshape(2,480,480,3)`.

### Do both cameras have to vote?

A synchronized exposure counts as one pose. The overlap can supply two distinct rays. In [five further flights](reports/paired/locate.json) from the same two starts I changed the surface prediction head. All the votes below came from the forward camera. The two pond flights opted into a survey and cantonal land cover. Each run recorded the raw input during flight. Rendering the poses again after landing reproduced every byte.

| Model and policy | Turn at | Supported rays | Forward / right / down (m) | Mean separation |
|---|---:|---:|---:|---:|
| Compact · dense | 5 s | 0 / 4 | +22.34 / +11.43 / +11.57 | 1.44 m |
| Compact · pair | 5 s | 4 / 4 | +22.33 / +11.45 / +11.57 | 1.44 m |
| Small · pair | 5 s | 4 / 4 | +21.91 / +10.87 / +11.43 | 1.13 m |
| Compact · hybrid · context | 6 s | 0 / 3 | +140.19 / −28.23 / +69.79 | 2.11 m |
| Compact · dense · context | 6 s | 0 / 3 | +140.19 / −28.22 / +69.82 | 2.09 m |

A pond box at second 3 had weight 0.01477 after accounting for the location of the pixel in its box. This was just below the 0.015 support threshold. Although the count was zero, the continuous weight still influenced the fix. Switching off the detector moved the fix by 3.8 cm. Both flights turned right at 6 s and logged identical motion thereafter. The 10 s example at the top uses a different model, so the change in timing cannot be attributed to the survey alone.

### Record both cameras on a new run

Install the dependencies above. The second and third flights need a detector. For the third, install `.[vision]` in the main environment as well. Small loads a separate frozen image encoder. The compact head defaults to normalization statistics recomputed on full frames. Small uses the original training crops. Both choices use the same development criterion. Use `--frames` or `--crops` to override them. Each MPS process gets its own allocation limit. Allow additional shared physical memory for the scene, other apps and runtime libraries.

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

Open `cameras.html` in the output folder. The original bytes are in `rgb/`. Inspect `localization.json` for the detector output, checksums, model provenance and supporting observations. Without `--prior` the command reads no earlier survey. `--prior patrol` uses survey predictions and `--prior context` also uses cantonal land cover. An optional prior can filter and reweight observed candidates. It cannot supply a missing pose or clear a flight path. The last command uses the Python standard library and the [offline audit archive](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/bev-flight-onboard.zip).

### Carry optical evidence from the forward view into the downward view

Both commands start with depth and semantics and project to world-aligned 5 m cells. The first uses this flight alone and up to five semantic observations. The second requests a water subtype with explicit support from a previous survey and cantonal cover. Neither starts a detector. To use `--mode hybrid`, include the weights and interpreter flags from the example above.

~~~sh
bevflight locate --registration temporal --mode dense --save-rgb --out runs/eyes-five
bevflight locate --reader level --named --registration temporal --prior context \
  --mode dense --save-rgb --out runs/eyes-bank
~~~

The `geometry`, `current` and `temporal` choices for `--registration` respectively disable the extra optical branch, supply only its current frame or add up to five frames. Base geometry always uses history. The default reader uses surface prediction. The experimental `level` reader fits local water heights to sparse ranges while preserving overhead trees in the collision map. [Implementation](src/bevflight/vision/water_level.py) · [Development study](reports/paired/registration/temporal.json) · [Geographic transfer](reports/transfer24/onboard/columns/comparison.json)

Check `external_prior`, input digests, `proof`, turns and stopping outcomes together. The primary fixed-camera arm in the new area has no prior chart. Stopping correctly in the absence of a requested landmark counts as a successful control, separate from positive recognition.
