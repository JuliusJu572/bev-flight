# Replaying all 21 incomplete flights

[中文](FAILURES.zh-CN.md) · [Original 100 runs](reports/two-stage.csv) · [Snapshot probes](reports/failures.json) · [Same-weight rerun](reports/two-stage-v2.csv) · [MPS cross-check](reports/torch-bev-v2.csv)

The original model completed 69 of 90 reachable runs. Keeping the weights, maps, launches, time limits, historical scenario constraints and arrival rules fixed, v0.2.0 completed 90 on CPU ONNX. It retained all 69 original arrivals and recovered all 21 misses. Apple MPS also reached 90/90, with [matching statuses and end times](reports/regression.json) across all 100 runs. This numerical regression keeps the v0.1.0 procedural fixtures to isolate code changes. The new city replays, training and mission reports use Zürich survey data separately.

## Isolating the failing input

Replay each v0.1.0 failure to its last planning decision. Hold the pose, reference history, observation mask, restrictions and alarm fixed. Replace only the observed heights, only the classes, or both, then request one offline decision. Unchanged controls reproduced all 21 failures. The simulator never sends reference corrections to the aircraft. A successful counterfactual explains the immediate blockage. It cannot establish that the whole remaining flight would have succeeded.

| Failure family | Cases | Same-tick evidence | Change |
|---|---:|---|---|
| Height perception or height memory | 11 | Only correcting heights was sufficient. Six were near a distant goal and five were at launch, under the aircraft or in the stopping corridor | Approach a checked observation point. Near the aircraft require interior agreement in four quadrants, ray support and a structural veto |
| Semantic memory and hard exclusions | 5 | Class correction alone was sufficient. Tiny nonzero softmax tails made every compressed cell look like a restricted roof | Store the union of winning fine-cell classes separately from probabilities. Minority roofs remain protected |
| Recovery after a facade alarm | 5 | Correcting both maps left the independent image alarm active | Brake only on a checked trajectory, rotate at rest, retain the alarm sector and require two clear observations |

These probes give no evidence of a priority queue or heuristic defect causing any of the 21 failures. Incorrect geometry can remove legal edges. The old planner also lacked an intermediate observation goal for a visible but disputed destination. Fixed-altitude planning now prices lateral maneuvering room near obstacles and at the observation frontier.

## Individual runs

The original tick is the time of the failing planning decision in seconds. The last column gives the new arrival time. Cell indices refer to 5 m squares and heights are in metres.

| Scene and launch | Original tick | Blocking evidence | New behavior | New arrival |
|---|---:|---|---|---|
| `district / oblique` | 21 | Upper strip 70.3% occluded, median facade depth 14.2 m | Brake and rescan | 99.4 s |
| `estuary / minus25` | 27 | Hard mask covered all 1762/1762 compressed subcells | Separate roof membership | 128.6 s |
| `estuary / nominal` | 29 | Hard mask covered all 1928/1928 compressed subcells | Separate roof membership | 135.3 s |
| `estuary / oblique` | 24 | Hard mask covered all 1445/1445 compressed subcells | Separate roof membership | 134.9 s |
| `estuary / plus25` | 27 | Hard mask covered all 1386/1386 compressed subcells | Separate roof membership | 136.2 s |
| `estuary / rest` | 29 | Hard mask covered all 1623/1623 compressed subcells | Separate roof membership | 143.0 s |
| `foothills / minus25` | 116 | Goal floor 14.4 m, isolated by neighbours despite 405 reachable frontiers | Approach and inspect | 145.2 s |
| `foothills / nominal` | 148 | Goal required 70.0 m vs reference 5.2 m at requested 35 m | 2 inspection plans | 179.8 s |
| `foothills / plus25` | 142 | Goal required 70.0 m vs reference 5.2 m at requested 35 m | 3 inspection plans | 168.2 s |
| `foothills / rest` | 96 | Braking corridor (131, 21) top 56.11 m vs 41.99 m | Nadir cross-check | 145.3 s |
| `greenway / minus25` | 26 | Upper strip 78.3% occluded, median facade depth 6.3 m | Earlier level detour | 161.4 s |
| `greenway / nominal` | 66 | Upper strip 70.8% occluded, median facade depth 6.3 m | Earlier level detour | 152.4 s |
| `greenway / oblique` | 109 | Goal required 12.5 m vs reference 2.5 m at requested 10 m | Earlier choice of an open fixed-height detour | 157.2 s |
| `greenway / plus25` | 25 | Upper strip 74.9% occluded, median facade depth 7.5 m | Three checked brakes and rescans | 176.2 s |
| `greenway / rest` | 46 | Upper strip 70.2% occluded, median facade depth 10.6 m | Earlier level detour | 158.5 s |
| `grove / oblique` | 19 | Underfoot (16, 14) top 7.74 m vs 0.00 m | Nadir cross-check | 64.4 s |
| `grove / plus25` | 19 | Underfoot (16, 14) top 8.06 m vs 0.00 m | Nadir cross-check | 64.4 s |
| `offset / rest` | 20 | Braking corridor (20, 20) top 23.74 m vs 0.00 m | Nadir cross-check | 61.8 s |
| `skyline / oblique` | 83 | Goal required 70.0 m vs reference 5.0 m at requested 25 m | 3 inspection plans | 112.3 s |
| `skyline / rest` | 76 | Goal required 70.0 m vs reference 5.0 m at requested 25 m | 2 inspection plans | 106.4 s |
| `terraces / plus25` | 0 | Launch (5, 6) top 21.66 m vs 0.32 m | Nadir cross-check | 41.8 s |

## Recovering the last flight

The [intermediate run with 89 arrivals](reports/ablations/legacy/two-stage-89.csv) avoided the old goal-cell error on greenway / oblique, then braked twice near walls. At 180 s it was still 69.1 m away. Pricing short visible prefixes, small occlusion holes and constrained turns in the single-layer policy reduced excursions into tight corners. The new trajectory took 157.2 s with no façade brakes. The policy uses flight limits and task constraints, independent of scene name. The trade-off is visible in greenway / plus25, which went from 142.7 s to 176.2 s.

The swept footprint was checked across every 0.1 s interval. All 100 runs were free of contacts, departures from the map and restricted-zone incursions and passed the original scene checks. Of ten blocked controls, five reported no path, two stopped on perception and three timed out. A timeout means the obstruction was not diagnosed in time. This historical matrix is separate from the traversable 5 m band in Zürich.

## Reproduction

~~~bash
python -m pip install -e '.[onnx,vision]'
mkdir -p runs/v1
git archive v0.1.0 src | tar -xf - -C runs/v1
PYTHONPATH="$PWD/runs/v1/src" python tools/audit_failures.py --out runs/failures.json
python tools/benchmark.py --mode two-stage --workers 2 --output runs/onnx-v2.csv
python tools/benchmark.py --mode torch-bev --device mps --memory-gib 3 --output runs/mps-v2.csv
~~~
