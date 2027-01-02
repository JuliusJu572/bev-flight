# Following a river with a 2.5D map

A personal reconstruction of aerial navigation in Zürich. Watch the aircraft discover the river, pass between buildings and join a new route without a jump in velocity.

[Interactive article](https://juliusju572.github.io/bev-flight/en.html) · [Illustrated PDF](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/BEV-Flight-en.pdf) · [Route atlas](https://juliusju572.github.io/bev-flight/routes.html?lang=en) · [中文](REPORT.zh-CN.md)

I wanted a single aircraft to follow a river through a city. A block of flats hides the next bend. I know where the flight should end. Can I let the aircraft decide where to turn, without drawing a string of waypoints around every bend?

> I reconstructed this project from memory. As I recall, the internal version I worked on at XPENG AEROHT used high-definition maps and corresponding 3D mesh models from several regions in China. I remember a success rate above 80% on complex missions on those data. The reconstruction lacks the full task list, scoring rules and original logs needed to verify that figure. It is a personal recollection, independent of any official company statement. The Zürich measurements below come from a separate simulation with a different protocol. A direct comparison would be misleading.

I wrote the implementation, training pipeline and experiments afresh. This repository differs from the internal one. It uses no company code, maps, model weights or flight logs.

## A map that gets better as you move

My starting point at XPENG AEROHT was an environment with one aircraft and mostly stationary obstacles. The building ahead will still be there at the next observation. A riverbank hidden by the canopy might appear after another ten metres. If I place each observation in the same world coordinates, the last few seconds of flight can help decide the next move.

What is the ground elevation? Will the aircraft clip that overhanging roof? How likely is the blue-grey strip on the left to be water? I keep a column for every 5 m × 5 m square, with ground and surface estimates, class probabilities and a history of observations. I expand those columns into altitude layers only for planning. That lets a 2.5D map support a search through three dimensions.

There is a practical reason to separate perception from flight decisions. Asking a pilot to repeat the same turn at different heights, speeds, headings and light levels is expensive. With aligned city geometry and imagery I can sample camera poses automatically, render short sequences and generate depth and approximate class labels. Perception training needs no recorded pilot commands. I can change a river preference without collecting a new set of expert trajectories.

After selecting the model, I let Portable fly once on each of 19 training tiles. Saving 3 frames at launch, 5 around a turn and 7 near the end produced 285 timestamps and 1,425 images. I checked both the forward and downward images and the simulated ranges against the live inputs. There were 18 arrivals and 1 timeouts. A timeout can still yield useful labels. This separate download was excluded from model fitting and mission scores.

[Project a pixel onto the map](https://juliusju572.github.io/bev-flight/collect.html?lang=en) · [19 collection flights](reports/collection.json) · [Collection code](tools/collect_zurich.py)

I still have to design costs and check the controller. The map labels and simulated sensors bring their own biases. The assumptions leave out other aircraft, thin cables, moving cranes and gusts. A filled column also loses the space under a bridge.

## What the aircraft sees around a corner

Aerial photography alone gives a poor impression of a street from low altitude. Here measured roof and wall triangles are projected into a camera that moves with the aircraft. When the view clears a corner, the building across the street comes into sight. Try lowering the free camera to street level or use the image comparison to inspect the track, road markings and roof edges.

[A 27-second tour. Six virtual camera moves show the map and rendering quality.](https://juliusju572.github.io/bev-flight/media/zurich.mp4) · ©swisstopo

[Download city tour · 1080p](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/Zurich-City-Tour-1080p.mp4) · [Explore in 3D](https://juliusju572.github.io/bev-flight/city.html?lang=en) · [Compare the two renders](https://juliusju572.github.io/bev-flight/media/compare.html?lang=en)

The Swiss Federal Office of Topography provides the terrain, surface, buildings and imagery. The base package has 42 one-square-kilometre tiles. Four further groups of eight and a final transfer set of 24 bring the total to 98 distinct tiles. They use 50 cm orthophotos, a 4 m terrain grid and surveyed LoD2 buildings. The browser displays 53 tiles covering routes and surrounding areas, with 10 cm photos on demand for five core tiles. These areas overlap. I generated the windows, wall materials, lighting and tree crowns. The street layout follows the survey. The individual windows may look quite different in person.

I switch between three views of the same flight. The front and downward views put me in the aircraft. The input tab shows the actual low-resolution camera data. The chase camera follows the aircraft through its estimated columns, flown track and current plan. The reference view reveals the larger city used for replay. Ordinary flights have only the sensors, the mission and published exclusions. I also evaluate a version with an explicit aerial photo prior.

> To build the collision geometry, I clip each roof triangle to each 5 m square, take the higher of the clipped geometry and surveyed surface, and round up to 0.1 m. Contacts use those filled columns and a square footprint with a 1 m half-width. Heights use a local tile datum. A constant local altitude can mean a changing height above ground.

[Data preparation](DATA.md) · [CityGML inventory](reports/zurich-buildings.json)

## Predict depth and classes, then combine observations by cell

The visual encoder I remember was a modified Qwen3.5 ViT. We fused features from several layers to predict semantics and depth. The exact feature taps, training recipe and weights are unavailable. For this reconstruction I compared a compact convolutional branch with Small, Base and Large encoders from Depth Anything V2.

The Large model taps blocks 5, 12, 18 and 24. I freeze the original weights, learn rank-eight query and value updates in the last two blocks, and train new task heads. A forward camera, a downward camera and three additional directions supply five images at 96 × 64. Stage one estimates class probabilities and metric depth at each pixel. Stage two combines pose, camera rays and depth to estimate ground, top and class in world cells. I rotate the scalar grid four ways and average the predictions after undoing the rotations. Where depth agrees, I read the map probabilities back into the image. The results separate the image scores before and after this feedback.

One sensor assumption matters a great deal. In addition to RGB and known pose, the estimator receives one depth sample per 8 × 8 pixel patch and a noisy simulated range return for visible columns. The latter has a bounded error of ±0.75 m. This bound feeds the geometry check directly. The experiment cannot establish how a monocular system would perform on its own.

### Five observations of one square

Five cameras describe one instant. A five-frame history spans different instants. The map updates once per second over an envelope 200 m ahead, 100 m behind and 100 m on either side. Occlusion leaves holes within it. I align observations of the same world cell over the last five timestamps, giving better-supported observations more weight in the semantic vote. Move the slider to inspect one cell through time.

Starting at the midpoint between start and goal, I take the nearest cell with five consecutive observations and a first-frame top class below 85%. Reference labels play no role in the selection. The replay log introduces slight quantisation.

2679-1250 · 452.5, 342.5 m

| Time (s) | Top class | Probability | Top (m) | σ (m) | Semantic cost |
| ---: | --- | ---: | ---: | ---: | ---: |
| 46.0 | Tree | 80.1% | 20.7 | 0.43 | 0.44 |
| 47.0 | Tree | 80.4% | 20.5 | 0.35 | 0.44 |
| 48.0 | Tree | 81.6% | 20.4 | 0.38 | 0.44 |
| 49.0 | Tree | 81.6% | 20.2 | 0.38 | 0.44 |
| 50.0 | Tree | 81.2% | 20.2 | 0.38 | 0.44 |

I keep a mean estimate for the most likely surface and a conservative upper bound for contact checks. Repeated ranges to the same fixed column can narrow that interval. A direct return from a distant top also tells me something about the columns the ray passed over. This inference relies on solid columns, exact poses and bounded range error in the simulator. A ray cannot supply a semantic class or cancel a contradictory direct measurement. Only direct returns can create another ray.

The nearby map keeps 5 m cells. Beyond 225 m I merge 4 × 4 cells into 20 m blocks. Each block retains high obstacles, a subcell visibility mask and the classes seen. New measurements restore detail on the return journey. Compression can temporarily hide narrow passages. A rolling window replaces the last estimate so overlapping histories do not count the same observations twice.

## How A* treats a 5 m risk band

Let d be the three-dimensional distance from the aircraft footprint to a solid obstacle. Contact rejects a move. Extending the obstacle by 5 m defines a possible collision region. Paths through that band stay in the search. At d = 4.9 m the distance term alone adds just 0.034% to the time cost. It can break a tie in favour of a wider path while still allowing a narrow passage when the detour is long.

Isolating the proximity term.

| Distance | Time surcharge |
| --- | ---: |
| 0 m | Contact, blocked |
| 1 m | 54.4% |
| 2.5 m | 21.25% |
| 4.9 m | 0.034% |
| ≥ 5 m | 0% |

The distance term is 0.85 × max(0, 1 − d / 5)². Height disagreement adds another 0.25 × σ / √n times the same kernel. I chose both coefficients for this reconstruction. The contact check covers the footprint swept along each motion segment. Checking just the endpoints could miss a roof corner halfway through a diagonal move.

### Preferences and restrictions

A nearby, high-confidence water cell makes a river route cheaper. Evidence for buildings raises an exponentially decaying cost near the footprint. Neighbouring cells often describe the same building, so I use the strongest influence rather than counting each one separately. The plot below normalises each weight to one to isolate the effects of probability and distance.

For one cell with probability p, length scale L and edge distance x, the building term is p × exp(−x/L) and the water term is 1 − p × exp(−(x/L)²). The plot uses the same settings for both curves to illustrate their shape. Influence is truncated beyond four scales.

I give roads and rivers a 10 m band so the aircraft has room to set up a bend. The water preference has weight 3.2 and decays over 14 m beyond the band. Buildings use 2.2 and 9 m. I also charge three seconds of the local corridor cost at a frontier to account for a possible wait there.

Suppose cells A and C look like water along the same line, with a tree covering B in between. I give B some credit, taking the weaker of the two readings and discounting it by their separation. A local elongated patch also suggests a direction to follow. These cues work for roads too. Inference stops after one pass. It changes the soft price without declaring any unknown space traversable.

Explicit roof bans and rectangular geofences remove their footprints from every flight level. Even a low building probability or a high flight level cannot lift a published restriction. This distinction explains why a vague label can be harmless on one mission and decisive on the next.

[Tight passage](https://juliusju572.github.io/bev-flight/en.html?demo=grove#lab) · [River comparison](https://juliusju572.github.io/bev-flight/en.html?demo=bend#lab) · [Avoid roofs](https://juliusju572.github.io/bev-flight/en.html?demo=campus#lab)

## From a local route to continuous velocity commands

The initial inputs are a start, a destination, velocity, attitude and any task-specific rules. A* tracks the horizontal cell, a 5 m altitude layer, one of eight headings and the incoming motion type. It compares level flight, diagonal climbs and descents, and vertical moves. A fixed-height task removes all vertical choices. An obstacle ahead must be passed horizontally.

A move takes the maximum of horizontal travel time, climb time and descent time. Climbing while advancing can save time. The vertical limits are 3.5 m/s up and 2.5 m/s down. Heading changes, vertical distance, comfort and mission preferences all enter the score. Weighted A* limits the search effort, so I make no claim of global optimality.

When the goal is out of view, the planner compares reachable frontiers. Each bid combines a checked prefix with an estimated continuation, charging for travel time and each unknown metre. A known barrier can add a detour estimate. Only the checked prefix reaches the controller.

I initially tied a new observation to a new choice of route. A tree appearing far along the bank could cause the aircraft to switch sides of the river. I now update the map once a second. The planner usually renews after about 200 m or when the remaining verified distance must be reserved for braking. A new risk on approach, a blocked path, a tracking error or a change of mission can trigger an earlier search.

### Match velocity and acceleration at every handoff

I simplify the polyline, round corners where space allows, then account for curvature, stopping distance and the aircraft envelope. I use targets of 8, 12 and 20 m/s. On long, fast, level legs I also compare a direct edge to a reachable frontier. This avoids some zigzags from the eight-heading lattice. Every edge pays for the cells along it and must pass a complete swept-body check. A shortcut on a corridor also needs supporting evidence along the way.

I measure speed error, acceleration and jerk along the forward, lateral and vertical axes. I take the derivative of acceleration in the world frame before projecting it onto the heading axes. That keeps coordinate rotation out of jerk. I weight the normalised squared terms by 0.18, 0.46 and 0.36. This is an engineering proxy with no passenger validation.

I want the first second of a new plan to feel like a continuation. A large early departure from the incoming heading costs extra. Where safe, the controller retains a short piece of the old trajectory and uses a quintic polynomial to match position, velocity and acceleration at both ends of the join. It checks the swept hull and derivatives before adoption. If the join fails, it can retain a still-valid reference or attempt a checked stop. C² continuity is a property of the reference. Actual changes in speed, tracking error and jerk need separate measurements.

**Cruise comparisons on three matched routes**

| Route & policy | Time (s) | Speed SD (m/s) | Reversals | Comfort RMS |
| --- | ---: | ---: | ---: | ---: |
| comfort · Cruise | 79.5 | 0.38 | 3 | 0.438 |
| comfort · Fast | 121.9 | 1.52 | 29 | 0.767 |
| pace · Cruise | 84.7 | 0.42 | 5 | 0.417 |
| pace · Fast | 99.2 | 2.93 | 14 | 0.772 |
| cruise · Cruise | 87.3 | 0.27 | 1 | 0.326 |
| cruise · Fast | 89.2 | 3.05 | 17 | 0.726 |

Fast turns off both the comfort cost and steady speed shaping while retaining dynamic limits. Speed SD excludes the first and last four seconds. Reversals require a speed excursion of 0.6 m/s. Lower comfort RMS is better. Duration, stops and the number of turns all affect these figures.

[Inspect a join](https://juliusju572.github.io/bev-flight/en.html?demo=crossing#lab) · [Compare cruise modes](https://juliusju572.github.io/bev-flight/en.html?demo=comfort#lab) · [Motion score](src/bevflight/comfort.py)

### A new map every second. How often should the route change?

I flew 32 matched pairs with Lite. Both policies check for obstacles, tracking errors, stopping distance and changing goals. While following a partial plan, the control can also refresh after at least four seconds if cells appear or change. I removed this extra trigger in the second run. A proposal and an adopted route are separate events.

**Same sensors and starts, means per flight**

| Trigger | Passed | Maps | Proposals | Replans | Speed reversals | Yaw | Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Also refresh on new cells | 32/32 | 92.47 | 17.50 | 16.38 | 4.84 | 215.6° | 92.00 s |
| Events only | 32/32 | 92.47 | 5.84 | 4.78 | 3.59 | 199.4° | 91.98 s |

The aircraft adopted 70.8% fewer revisions. Mean times differed by 0.02 seconds. Occasionally a shorter route appears while a still-valid reference stays in force.

### Why some turns rule out 20 m/s

I used the published DJI Air 3 specifications as a reference and chose targets of 8 m/s (28.8 km/h), 12 m/s and 20 m/s. My simulator limits total acceleration to 2.5 m/s², jerk to 3.5 m/s³, yaw rate to 18°/s and yaw acceleration to 24°/s². I chose those four limits. In a constant-speed level turn, radius must be at least speed squared divided by the lateral acceleration limit. At 20 m/s the lower bound is 160 m. At 8 m/s it is 25.6 m.

> The published 200 m forward detection range does not imply precise ranging that far away. The Air 3 disables visual avoidance in Sport mode. These high-speed tests assume a separate simulated sensor.

[DJI specifications](https://www.dji.com/air-3/specs) · [Flight modes, Chinese manual p. 44](https://dl.djicdn.com/downloads/DJI_Air_3/UM/20240627/DJI_Air_3_User_Manual_v1.6_zh-cn.pdf#page=44) · [Simulator limits](AIRFRAME.md)

**Four river, four road and four altitude-locked routes at each target**

| Target | Passed | Mean speed | Time | Near target | Replans | Comfort cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 m/s | 12/12 | 7.43 m/s | 80.1 s | 93.3% | 5.25 | 0.397 |
| 12 m/s | 12/12 | 10.33 m/s | 57.7 s | 83.9% | 5.00 | 0.501 |
| 20 m/s | 12/12 | 13.31 m/s | 44.5 s | 19.6% | 6.33 | 0.970 |

Time near target counts horizontal speed within ±0.75 m/s after trimming four seconds from each end. Total time includes acceleration, braking and settling at the goal. A higher target may even delay arrival on a tight route.

[Play all three speeds](https://juliusju572.github.io/bev-flight/speeds.html?case=bend&lang=en) · [Speed trials](reports/speed-study.csv) · [32 update-policy pairs](reports/ablations/event-policy/updates.csv)

### Same number of replans, nearly one turn less

The 12 m/s run starts near the stadium. Near its goal, a small patch is occluded. A ranging ray clears the air above it while leaving the flight altitude uncertain. The earlier planner selected a distant observation frontier, flew past the goal and doubled back. The revised planner can approach the near side of the occlusion and collect another view. The unobserved volume stays closed.

Both runs replan 6 times. Cumulative yaw falls from 469.0° to 127.0°, reversals above 10° from 5 to 1, and elapsed time from 85.9 to 57.9 s. RMS comfort cost falls from 0.682 to 0.516, but peak jerk rises from 3.11 to 3.50 m/s³. I chose this example to illustrate a failure mode. A count of replans alone would miss both the detour and the peak.

[Synchronise both approaches](https://juliusju572.github.io/bev-flight/changes.html?case=approach&lang=en) · [The river trade-off](https://juliusju572.github.io/bev-flight/changes.html?case=water&lang=en) · [Compare the road corridor](https://juliusju572.github.io/bev-flight/changes.html?case=road&lang=en)

### A bend with 91 observations. How many route changes?

An earlier automated survey and public land-cover fractions from the canton inform the long A* course. Every second the controller checks a short prefix and a complete braking manoeuvre from its end state. When the new observation supports the same course, the aircraft keeps following the same curve. Risk or drift can hand control to local 3-D search, which splices into the last released motion.

**Same launch, velocity, initial attitude and exposure perturbation at 8 m/s cruise**

| Method | Replans | Distance | Cruise SD | Peak jerk | Yaw reversals ≥10° | Comfort cost RMS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Local | 5 | 680.6 m | 0.296 m/s | 2.92 m/s³ | 3 | 0.367 |
| Survey, land cover + live checks | 0 | 685.6 m | 0.247 m/s | 2.71 m/s³ | 4 | 0.317 |

Both paths stayed within the river footprint and its 10 m band. The second run kept the course throughout. The initial search still popped 2,337 heading states and 23,188 entries on a relaxed graph. Of 91 checks, 79 supplied a fallback stop. The final 12 included the destination. Red traces are braking alternatives. The aircraft didn’t execute a stop on every observation.

Speed varied less, at the cost of 5.0 extra metres and one additional yaw reversal. Only the second run had an earlier survey, which has an acquisition cost of its own. Replan counts alone hide those trade-offs.

[See the released prefix and fallback stop](https://juliusju572.github.io/bev-flight/courses/bend.html?lang=en&view=seen&at=24&paused) · [Release ledger](reports/extended/control/bend/permissions.json) · [Continuous-path checks](reports/extended/control/renewals.json)

### Treetops in the way, with no room to climb

This failure turned up on the second set of districts. The requested height was fixed at 100 m in the local frame. The first 501 m suggestion crossed 5 measured high columns once the aircraft footprint was included. A check after flight found that all five were labelled as trees. Their measured height was useful even without a name. Local A* kept trying to rejoin this course. I went back to how the distant course was chosen.

I kept the original proximity cost. When a suggestion crossed a measured obstruction, I searched for a connected alternative, checking both neighbours of diagonal steps. This produced a 690 m polyline. Current observations still governed every motion. Bounding each knot on the free side of nearby columns let the curve bend without cutting as many corners.

**Eight development replays of one request. Distances stop at the time limit**

| Method | Result | Time | Distance | Replans | Total yaw | Cruise SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Local only | Timeout | 240.0 s | 1556 m | 26 | 1392° | 1.86 m/s |
| Survey hint | Timeout | 240.0 s | 1190 m | 29 | 1632° | 2.45 m/s |
| Continuous course | Timeout | 240.0 s | 1190 m | 29 | 1632° | 2.45 m/s |
| Repaired hint + A* | Arrived | 175.5 s | 912 m | 19 | 1061° | 2.57 m/s |
| Tighter fit | Timeout | 240.0 s | 1306 m | 16 | 1746° | 2.09 m/s |
| Reprice remaining route | Timeout | 240.0 s | 1467 m | 23 | 1559° | 2.15 m/s |
| Recheck distant risk | Arrived | 113.4 s | 671 m | 0 | 744° | 1.28 m/s |
| Constrain the bend | Arrived | 96.2 s | 651 m | 0 | 417° | 0.76 m/s |

Both the tighter fit and the change to the remaining-distance estimate timed out. At 28 s each handed control back to local search for a risk about 181 m ahead along the curve. In the next version I allowed up to three rechecks while the alert was distant and the entire short motion and fallback stop were clear. The alert cleared at 31 s. A persistent or approaching risk, or an unverified brake, ends that permission. The last row used a different bend and never raised this particular alert.

The final run kept its course through 97 permission checks. Across all eight runs, the audit checked 15,859 control samples and the segments between them. It found no collision or geofence crossing. This launch informed the design and counts as one development case.

[Replay two arrivals](https://juliusju572.github.io/bev-flight/courses/recovery.html?lang=en&view=seen&at=28&paused) · [Logs and audit](reports/extended/control/recovery.json) · [Recompute the checks](tools/detour_evidence.py)

### How much of the bend can I see?

This assignment fixes height at 110 m, excludes a rectangle and requests 20 m/s. The original smooth course handed off to local search at 14 s and timed out at 240 s. Retiming that route alone also failed. In the previous example the survey had seen the treetops. Here the earlier patrol had missed some cells. I first looked for a connected suggestion with measurements, then let the live cameras and range checks decide how far to go.

At 46 s the aircraft was moving at 4.67 m/s. The next unverified interval began about 11.18 m along the curve, within the 12.36 m trigger. The estimate allows travel for the next observation, a change in acceleration and braking. It only tells the controller when to try slowing down. A release still requires a swept check of the entire short motion and stopping alternative.

Over 2 s the reference clock dropped smoothly to 60% of its previous rate. After a brief hold, it eased back. The later plan shifted by 2.4 s. The same time change reconstructed the next 423 position, velocity and acceleration samples. The percentage describes progression along a reference whose speed already varies.

**Development replays from the same launch. Clock changes count as replans**

| Policy | Result | Distance | Time | Replans | Speed reversals | Peak jerk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier curve | Timeout | 1526 m | 240.0 s | 19 | 33 | 3.35 m/s³ |
| Retiming alone | Timeout | 1526 m | 240.0 s | 19 | 33 | 3.35 m/s³ |
| Seek measured course | Arrived | 1458 m | 218.0 s | 9 | 33 | 2.78 m/s³ |
| Price high neighbours | Arrived | 1045 m | 141.0 s | 4 | 19 | 3.04 m/s³ |
| Wait until blocked | Arrived | 1056 m | 141.1 s | 7 | 17 | 2.88 m/s³ |
| Two periods, try 40% | Arrived | 573 m | 101.3 s | 4 | 10 | 2.78 m/s³ |
| Two periods, try 60% | Arrived | 573 m | 94.6 s | 4 | 8 | 3.05 m/s³ |
| One period, try 60% | Arrived | 573 m | 86.7 s | 1 | 5 | 2.71 m/s³ |

This run peaked at 14.26 m/s and had a cruise speed SD of 4.18 m/s. It finished with one retiming and spent 0% of the evaluated cruise window in the target band. This illustrates how to preserve course at a blind bend. It provides no evidence of sustained 20 m/s cruising. The parameters were selected after seeing this failure. The broader repeats are reported separately.

[Watch the adjustment at 46 s](https://juliusju572.github.io/bev-flight/courses/sight.html?lang=en&view=seen&at=46.8&paused) · [Clock check and logs](reports/extended/control/occlusion.json) · [Repeat the prototypes](tools/repeat_courses.py)

### How can getting closer send a flight farther away?

Height is locked at 25 m in the local frame. The earlier smooth controller came closest at 73.6 s, just 42.6 m in a straight line. That line touches 8 treetop cells above flight height, reaching 30.6 m. A path between 5 m cell centres takes about 64.1 m. The earlier survey and the post-flight reference agree on the grid distance here. It ignores turns, braking and vehicle width. Execution needs separate checks.

On opposite sides of a bend, the aircraft can be near the old line in both places. Paying for progress by nearest point sometimes favours entering a dead end. After a level detour hands off to local search, I price the remaining distance from a reverse search starting at the goal. A move that increases the remaining distance costs more. This ran only at planning events. It returned a finite estimate 10 times in 11 queries. The original price handled the disconnected case. The two positions first differed at 45.8 s.

**One height, one row of trees**

| Method | Outcome | Distance | Time | Replans | Speed reversals |
| --- | ---: | ---: | ---: | ---: | ---: |
| Survey baseline | Arrived | 817 m | 121.8 s | 12 | 14 |
| Connected proposal | Arrived | 646 m | 102.8 s | 14 | 12 |
| Constrained curve | Timeout | 1432 m | 240.0 s | 36 | 30 |
| Enable lower-speed retiming | Arrived | 1132 m | 153.9 s | 13 | 17 |
| Retiming and reverse search | Arrived | 821 m | 135.1 s | 13 | 21 |
| Reverse search alone | Arrived | 680 m | 97.9 s | 10 | 12 |

The early detour had already finished this development flight. A smoother curve can leave the local planner in a worse position. Extending the speed adjustment to every level task lengthened this route, so I kept the earlier speed trigger. The log includes the winning prototype too. The formal repeat matched all of its states and counts once.

[Compare both runs at 45 s](https://juliusju572.github.io/bev-flight/courses/barrier.html?lang=en&at=45&view=seen&paused) · [Logs and tree heights](reports/extended/control/barrier.json) · [Independent distance check](tools/barrier_evidence.py)

### What if the road disappears from the map?

Both aircraft came to a stop at the destination in eastern Zürich. In the front view, tree crowns hide the pavement. Look straight down and the same street appears in pieces. A map of the winning class can turn a continuous street into islands. The same problem occurs on riverbanks.

The initial route can bridge short, aligned gaps. For a second option I also examine probabilities from a previous survey informed by cantonal land cover. I take the strongest measured road probability p in the 10 m preference band, sampling cell centres with a half-cell allowance. The additional route price is 72 exp(−6p). At p of 0.2, 0.5 and 0.8 it costs about 21.69, 3.58 and 0.59. A patch partly hidden by trees can still be worth considering. The same height, airframe and exclusion checks apply.

I request a second course only for weak average support. I sum exp(−6p) times each segment length and require this integral to decrease. Predicted duration and length can each increase by at most 5%. The estimate fell only from 81.80 to 81.70 equivalent metres here. The useful comparison comes from the independent measurements after flight.

**One instruction, two flown paths**

| Measurement | Original | Second course |
| --- | ---: | ---: |
| Distance | 854.1 m | 855.1 m |
| Elapsed | 96.6 s | 97.9 s |
| Within 10 m of road | 61.71% | 67.89% |
| Within 20 m, continuous | 76.64% | 80.50% |
| More than 20 m away | 199.5 m | 166.7 m |
| Peak horizontal speed | 12.83 m/s | 11.43 m/s |
| Heading / speed reversals | 5 / 7 | 5 / 9 |
| Peak jerk | 1.93 m/s³ | 2.05 m/s³ |
| Releases / replans | 97 / 0 | 98 / 0 |

The 10 m band defines a preference. The original evaluation requires at least 80% of the path within 20 m. The second route barely passed. Speed reversals and peak jerk rose, and neither run reached the requested 20 m/s. I used this example to choose the price, so it is a development case. Both runs continuously checked the path and kept their course.

[Compare the two paths](https://juliusju572.github.io/bev-flight/courses/road.html?lang=en&view=seen&at=24&paused) · [Measurements](reports/extended/control/road-link.json) · [Recompute](tools/road_evidence.py)

### Why a zero command still crossed a fence

On one roof-exclusion route the aircraft started at 2 m/s, with just 1.50 m between its edge and the fence. The planner reserved an extra 18 cm for tracking error and could not fit a first braking curve. It requested zero velocity. With lag and bounded jerk the aircraft kept moving, crossing the fence by 1.15 cm at 1.6 s. The roof remained untouched. The flight still failed.

[Scrub the first three seconds](https://juliusju572.github.io/bev-flight/braking.html?at=1.6&lang=en) · [10 Hz record](reports/extended/control/departure.json) · [Brake screen](src/bevflight/vision/launch_guard.py)

For a supplemental flight I removed velocity toward the line first, then slowed the remaining sideways motion. The aircraft kept its 1 m half-width square footprint. I ran the same tracker and plant forward for 40 steps and checked every swept segment. This stop reserved an extra 5 cm. Predicted peak tracking error was 1.86 mm. The closest recorded sample was 6.00 cm outside the fence. The regular reserve resumed at 3 s. Arrival took 120.1 s.

The original violation stays in the failure count. The horizontal exclusion and the traversable 5 m proximity band serve separate purposes. These centimetres describe one numerical replay with known pose, calibrated cameras and no crosswind.

### Searching without a destination coordinate

I chose red clay tennis courts and an oval running track. Rows of clay rectangles and the shape of a track stand out more reliably than a patch of green. The aircraft knows its survey legs and receives no target centre. A separate detector looks for candidates in a 384 × 256 downward render and projects a candidate into map coordinates using pose and sparse simulated depth. Three consistent sightings from distinct poses trigger a new destination. A search that ends without confirmation reports no lock.

In the main study I use dedicated shape detectors for these two targets. The language layer remained a proposal in my earlier work. This reconstruction accepts structured restrictions, altitude bands and patrol rules. A separate Chinese and English parser handles short visual conditions and relative turns. A future model such as Qwen3.5 could suggest more complex rules and candidate locations for independent coordinate, reachability and geofence checks.

[Find clay courts](https://juliusju572.github.io/bev-flight/en.html?demo=zurich#lab) · [Find a stadium](https://juliusju572.github.io/bev-flight/en.html?demo=stadium#lab) · [Without a lock](https://juliusju572.github.io/bev-flight/en.html?demo=negative#lab)

### What changes when I ask for a different place?

I tried two requests over the same stretch of city. With “fly to the clay tennis courts” the aircraft should stop over the courts. Change that to “find a running track stadium” and it should keep searching past the courts, then report that the survey ended without a match.

I sampled 20 equally spaced poses on each of five survey legs. With 12 prompts and a box score threshold of 0.02, YOLO-World M v2 returned 0 court or track boxes in 100 views. CLIP ViT-B/32 compared a centre crop of each image with 11 descriptions. Clay courts ranked first in 6/20 views on the tennis survey, and a running-track stadium in 12/20 on the other positive leg. These are counts of outputs. Many poses miss part of a venue, and the views have no hand-labelled boxes to measure detection accuracy.

[Inspect the 100 views](https://juliusju572.github.io/bev-flight/targets.html?lang=en) · [YOLO-World](reports/probe-world.json) · [CLIP](reports/probe-clip.json)

An optional text filter for Portable accepts short Chinese or English requests for these two target types. It invokes the shape detector only if the requested description ranks first with a relative score of at least 0.35. The score depends on competing prompts and is uncalibrated. Camera geometry, sparse depth and three sightings from distinct poses supply the location. The table shows the two flights where the requested target was present.

**Additional trials · text filtering and shape localisation**

| Requested place | Frames accepted | Lock time | Final horizontal error |
| --- | ---: | ---: | ---: |
| Clay courts | 12/76 | 64 s | 0.38 m |
| Track stadium | 31/59 | 48 s | 1.15 m |

Of 5 absent-target checks, two swapped only the requested place. In 5 runs the survey finished without a false lock. I reused development surveys to try prompts and thresholds. This small check cannot establish an open-vocabulary success rate. All seven runs are separate from the primary missions.

[Seven search logs](reports/grounding-check.json) · [Text-search script](tools/ground_search.py)

### Which side of the aircraft is the building on?

“When you see a building, turn right and fly 140 metres, then left for another 140.” At 5 s the forward and downward cameras both saw the same building. I lifted the selected pixels into 3D, compensated for the aircraft’s motion and expressed the result in its current body frame. The visible point was 20.35 m ahead, 6.75 m to the right and 19.42 m below. The centre of the building might still be behind a wall.

[Six localizations in 37 seconds. Both cameras expose once per second. The observer orbits the estimated columns. Only the requested noun changes in the last two flights.](https://juliusju572.github.io/bev-flight/media/onboard.mp4) · ©swisstopo

[Inspect any camera pixel](https://juliusju572.github.io/bev-flight/rig.html?lang=en) · [Watch both turns](https://juliusju572.github.io/bev-flight/onboard/flight.html?lang=en) · [Compare the two live runs](reports/paired/live.json)

I initially tested the vocabulary on orthoimagery. A separate experiment used a steerable inspection camera and a previously acquired survey. To measure what the two fixed cameras can do on their own, I gave YOLO-World just two 480 × 480 RGB images rendered at the aircraft’s pose. The detector has no map, coordinates, depth or labels. A separate network reads image and sparse range measurements. Image semantics, heights and the local BEV help select reliable pixels.

Both cameras follow the aircraft’s pitch and roll. The front lens tilts 12° down, the lower lens 90°. Each has a 100° field of view. Their optical centres coincide, so the 22° overlap supplies a consistency check without a stereo baseline. Each camera gets a simulated 12 × 12 grid of range anchors. Noisy visible-column heights come from a separate simulated measurement. Dense depth supplies supervision and post-flight audit only. The ranging assumptions need particular scrutiny over water, glass and thin wires.

A box can cover the wall, roof and background together. I sample plausible pixels inside it. Focal length and principal point define a camera ray for each pixel. Optical depth z is usually shorter than the along-ray distance. Camera extrinsics give forward, right and down. Timestamped attitude and position then give east, north and up.

~~~sh
p_camera = z × [(u − 239.5)/f, (v − 239.5)/f, 1]
p_body   = R_body←camera × p_camera + t_body←camera
p_world  = R_world←body(t) × p_body + position(t)
~~~

A 5 m column nominates a candidate. A 3D check requires at least three poses separated by 3 m within five seconds. Each accepted observation must fall within 2.5 m of the current proposal. The two cameras jointly cast at most one vote per shutter. I transform the fused point back into the body frame at the trigger. The turn is relative to the heading on entry. The building is a visual cue, never a waypoint inside the wall.

I ran this example twice online, once with YOLO-World on Apple GPU and once on CPU. Each run rendered and detected afresh. The estimated points differed by 5.3e-06 m. The 10 Hz flight tables were byte-identical. This measures implementation agreement, not absolute localization accuracy. For the larger comparisons I recorded the neutral search exposures and checked pose, time and RGB hashes before reusing any detection. Each controller continued its own closed loop and rendered fresh views after triggering.

[Sensor boundary](src/bevflight/paired.py) · [Body transforms](src/bevflight/vision/rig_pair.py) · [Ray consensus](src/bevflight/vision/consensus3d.py)

### Which pixels actually caused the turn?

I changed the column head and replayed the building request from the same launch. The search images matched exactly. At seconds 2, 3 and 4 the front camera contributed one pixel each. At second 5 each camera contributed one. Five pixels had box support across four distinct poses. Changing the head can select another point on the same wall and change the body coordinates.

**Two online commands. A negative right component points left.**

| Request | Trigger | Poses | Box support | F / R / D (m) | Mean distance |
| --- | ---: | ---: | ---: | ---: | ---: |
| Building · original | 5 s | 4 | 5/5 | 20.35 / 6.75 / 19.42 | 1.23 m |
| Building · adaptive | 5 s | 4 | 5/5 | 20.20 / 4.99 / 18.49 | 0.55 m |
| Lake · detector on | 10 s | 3 | 0/3 | 104.14 / -30.26 / 70.48 | 1.20 m |
| Lake · detector off | 10 s | 3 | 0/3 | 104.14 / -30.26 / 70.48 | 1.20 m |

“Turn right for 150 m at the lake, then left for 120 m.” The detector processed all 11 image pairs. None of the three accepted pixels had a supporting box. All came from front-view semantics and ranging at seconds 8 through 10. With detection switched off, the 10 Hz state log was byte-identical. The example demonstrates how a second recognition path works. It supplies no evidence that YOLO recognized the lake.

The frame shows a small pond between trees. The swisstopo water layer uses the class lake here. Its four-connected footprint occupies just 77 cells, roughly 1,925 m² after rasterization. An ordinary speaker may have a much larger lake in mind.

For the last column I rendered the logged poses after landing, verified the hashes of detector inputs and measured from each selected ray’s first hit to the fused point in 3D. The column averages these distances. Selected rays can differ across versions, so the number cannot measure absolute error to a fixed landmark. The later matched-pixel experiment compares models on identical rays.

[Building at 5 s](https://juliusju572.github.io/bev-flight/onboard/adaptive.html?paused&view=seen&at=5&lang=en) · [Pond at 10 s](https://juliusju572.github.io/bev-flight/onboard/lake.html?paused&view=seen&at=10&lang=en) · [Ray records](reports/paired/reprojection.json) · [Offline replays and logs](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/bev-flight-onboard.zip)

### Match the actual camera bytes to the detector log

Boxes, the BEV and flight tracks are overlays added after detection. I rendered the two searches again from the logged poses. All 17 raw input digests matched the detector records. At 5 s, hide the overlays, then inspect front (282, 357) and down (287, 22). Both rays constrain a single visible point. You can download the exact RGB bytes sent to the detector.

[Original building views](https://juliusju572.github.io/bev-flight/onboard/rgb-building.html?lang=en) · [Original pond views](https://juliusju572.github.io/bev-flight/onboard/rgb-pond.html?lang=en) · [Frame digests](reports/paired/inputs.json)

I flew from the same two starts again with a new head for surfaces and water subtypes. I saved both live images at every exposure. Only forward pixels contributed to the selected rays in these five runs. The first three rows used current-flight observations alone. The last two also used a previous autonomous survey and cantonal land cover.

**Repeated online flights with changes to perception**

| Reader | Trigger s | With box | Forward / right / down m | Separation m |
| --- | ---: | ---: | ---: | ---: |
| Compact · dense | 5 | 0 / 4 | +22.34 / +11.43 / +11.57 | 1.44 |
| Compact · box required | 5 | 4 / 4 | +22.33 / +11.45 / +11.57 | 1.44 |
| Small · box required | 5 | 4 / 4 | +21.91 / +10.87 / +11.43 | 1.13 |
| Compact · assisted hybrid | 6 | 0 / 3 | +140.19 / -28.23 / +69.79 | 2.11 |
| Compact · assisted dense | 6 | 0 / 3 | +140.19 / -28.22 / +69.82 | 2.09 |

Why did the last two fixes differ by 3.8 cm when neither counted a supporting box? At 3 s a box had weight 0.01477 after accounting for the pixel position. That falls below the 0.015 counting threshold. Hybrid mode still used the continuous weight in fusion. The small shift left trigger time and subsequent flight unchanged. Recording both inputs makes that distinction testable.

~~~sh
bevflight locate --mode dense --save-rgb --tables-only --out runs/eyes
python tools/check_landmark.py runs/eyes --pixels
~~~

[Run both detection modes](ONBOARD.md) · [Five paired flight records](reports/paired/locate.json) · [Byte-level verifier](tools/check_ports.py)

### A good position for the wrong landmark

The aircraft was flying northwest. The instruction called for a 180 m right turn at water, then 150 m to the left. At 16 s the forward pixel (357, 337) lay on a sports pitch with white lines. A swimming pool box scored just 0.020. The image and BEV predictions already favoured water. This weak box supplied the additional detector support the policy required. The compact model put the point 119.65 m ahead, 78.34 m right and 92.87 m below the aircraft.

**Three observations behind one false turn, checked after landing**

| Forward view | Reference | Ray error | Fix to reference hit |
| --- | ---: | ---: | ---: |
| 13 s | Sports pitch | 0.38 m | 1.53 m |
| 14 s | Sports pitch | 0.87 m | 0.94 m |
| 16 s | Sports pitch | 0.71 m | 1.21 m |

Each pixel landed near the reference surface. The requested class was absent from the search region. Fourteen of the 22 policies turned anyway. Adaptive fusion stopped after 36 image pairs. A spatial cost field can absorb some height or label noise when avoiding obstacles. A consistent class error can change the mission when the label itself triggers an action.

On a different launch, the reference scan contained 177 forward and 719 down-view water samples inside the search volume. Neither view returned a water box. Only the experimental branch using an earlier survey and public land-cover fractions confirmed water from three poses at 24 s and completed the legs. That run counts as map-assisted. Onboard adaptive fusion missed this cue.

Try the four-turn case. At 5 s, 8 rays across 4 poses identified a building. The aircraft then turned right, left, right and right. Its fix triggered that sequence without steering into the wall. These seven examples illustrate mechanisms. Several policies on one launch still count as one route.

[False turn at 16 s](https://juliusju572.github.io/bev-flight/decisions/?lang=en) · [Missed water](https://juliusju572.github.io/bev-flight/decisions/?case=new_water-01&lang=en) · [One cue, four turns](https://juliusju572.github.io/bev-flight/decisions/?case=new_four_turns-03&lang=en) · [Recompute all rays](tools/check_decisions.py) · [Audit records](reports/paired/decisions.json)

### How one detection can trigger the wrong manoeuvre

I flew the same approach twice. On one flight I asked for a left turn at a lake. I changed only the noun to pool for the other. Positions and images matched through second 18. The first flight got a lake box, with all seven rays on the lake. Five seconds later the second flight got a swimming pool box covering almost the entire downward image at a score of 0.017. All nine rays still landed on the lake. Geometry agreed while the noun was wrong.

[Switch between requests](https://juliusju572.github.io/bev-flight/lake.html?lang=en) · [Vocabulary check A](reports/paired/water/first-vocabulary.json) · [Vocabulary check B](reports/paired/water/next-vocabulary.json)

The control required multiple poses to confirm water, but only one matching box for the noun. A low proposal cutoff of 0.015 let the weak name borrow location evidence from six poses. I retained this control and added a compact classifier for the water type at each candidate pixel. That version requires support for the name at multiple poses too.

Could the words compete with each other? I sampled every fifth shutter in two panels of 72 launches, retaining both cameras. I repeated the queries on the same 1,920 images. Every noun was tested on every image, regardless of the request.

**YOLO-World responses on identical airborne views**

| Query | Vocabulary | Hits / positive views | False alarms / absent views | Boxes |
| --- | ---: | ---: | ---: | ---: |
| River | 12 words | 0 / 669 | 0 / 1229 | 0 |
| River | 3 labels | 0 / 669 | 0 / 1229 | 0 |
| River | Single noun | 7 / 669 | 0 / 1229 | 7 |
| Lake | 12 words | 16 / 459 | 29 / 1409 | 47 |
| Lake | 3 labels | 15 / 459 | 28 / 1409 | 45 |
| Lake | Single noun | 17 / 459 | 42 / 1409 | 63 |
| Swimming pool | 12 words | 1 / 452 | 4 / 1385 | 5 |
| Swimming pool | 3 labels | 1 / 452 | 6 / 1385 | 7 |
| Swimming pool | Single noun | 12 / 452 | 113 / 1385 | 126 |

I intersected the first rendered surface with Swiss federal vector labels. An image needs 16 target samples on the 96 × 96 grid to count as positive. A hit covers at least four. Zero target samples define absence. Views with 1–15 samples enter neither denominator. The map label pool covers more than swimming pools, and some images include cutoffs at tile edges. These counts characterize vocabulary response. Detection AP and completed flights answer different questions.

Even the single river query hit only 7 of 669 positive views. Asking only for swimming pool added 11 positive hits while increasing false alarms from 4 to 113. Wording affects the response. This viewing angle and domain need more than a prompt change.

### Turn right at the building, then left

“When you see a building, turn right and fly 140 m, then turn left and fly 120 m.” Where does the first 140 m begin? Which heading defines right? I save the pose and incoming direction when a landmark is confirmed. Those give the first turn its local frame. The second leg is constructed only when the first one ends.

Each flight has a starting state, a scan direction, a speed setting and a search budget. The parser handles one visual condition, one to four relative turns and an optional road or river preference. It rejects negation and unsupported clauses. The aircraft stops if the scan runs out. This bounded grammar covers a useful slice of aerial tasks. Arbitrary references, reasoning and dialogue remain open problems.

A finite cost encourages a tangent arc into the new heading. A* can route around a building that cuts across it. At 20 m/s the aircraft can overshoot a short leg before completing a 90° turn. I therefore cap the acquisition speed using the first leg length and braking dynamics. The requested setting becomes available again after confirmation.

### From a rectangle to a verifiable decision

The optional YOLO-World process receives RGB and class phrases. I project measured column tops into the camera and test which pixels fall inside each rectangle. Broad boxes carry less weight and overlapping detections contribute at most their strongest score. One cell needs three qualifying positions within five seconds, at least 3 m apart between votes. The box-required runs also demand at least one matching projection for that cell.

Across 24 building, tree and chained-turn requests, 18 passed with the original detector setup and 24 with a full image, four overlapping crops and a wider projection cone. Both changes were introduced together. Of 215 images, 191 met the spacing rule. The detector adds computation and is optional in this study. The main benchmark runs without it.

Across views, 2,489 of 4,605 cell observations with box weight ≥0.015 matched the requested weak label (54.0%). The selected trigger cell matched in 24/24 flights. This measures the result of filtering, not detector precision. A box around a building can include pavement, trees and neighbouring roofs.

[Explore boxes and votes](https://juliusju572.github.io/bev-flight/landmarks.html?lang=en) · [Box audit](reports/boxes.json) · [Original detector setup](reports/commands/world-verified.json)

### Can a map see through a bridge?

I tuned the onboard rules on 15 tiles, then switched to eight others. The first attempt missed three road tasks, one water task and one stop control. A bridge stood in the camera's way in the water case. Even a good overhead image cannot establish that a live camera saw water.

A separate aerial RGB image gives a prior for water and roads in each cell. That prior can aim an oblique camera. The simulated pan range is ±90° at up to 35°/s. A candidate needs a current observation, coverage in the inspection view and enough onboard evidence. The rank then combines that evidence with the overhead prediction and its neighbourhood.

![4 s](docs/confirm/t-water-04-0.webp) ![5 s](docs/confirm/t-water-04-1.webp) ![6 s](docs/confirm/t-water-04-2.webp)

Select a view to check the projection. All three confirm the cell at (412.5, 782.5) m in tile 2685-1251. · ©swisstopo

The trigger fired at 6 s. Onboard BEV assigned 1.3% probability to water there. The oblique observation brought it to 16.5%. The aerial prior was 72.2% and the combined score was 0.479. This run depends on a precomputed map. A stale prior can also misdirect the search.

In the first panning trial a road command fired 38.2 m from the reference road. I raised the minimum overhead support for active confirmation from 0.22 to 0.40 for both road and water. Those two groups helped develop the policy. A further eight tiles test its first frozen run.

**40 positive requests and 8 stop controls per panel, counted separately**

| Condition | Positive | Building | Tree | Road | Water | Chain | Stop | Safety failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Development · onboard | 40/40 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 0 |
| Transfer · first onboard run | 36/40 | 8/8 | 8/8 | 5/8 | 7/8 | 8/8 | 7/8 | 0 |
| Development · assisted | 40/40 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 0 |
| Transfer · assisted | 40/40 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 0 |
| New tiles · first attempt | 38/40 | 7/8 | 8/8 | 7/8 | 8/8 | 8/8 | 8/8 | 0 |

Each panel has unique starts and observed endpoints. The landmark must lie within 10 m of its reference class. Each leg needs 80–120% of the specified along-axis distance, displacement error within 20°, and at least one second above 2 m/s with velocity aligned to within 20°. A control must exhaust the search with no trigger and finish at or below 0.65 m/s. With eight runs per family, one miss means 87.5%.

[Check the side view](https://juliusju572.github.io/bev-flight/districts.html?trial=t-water-04&at=6&lang=en) · [Inspect the early false trigger](reports/commands/survey.json) · [First frozen run](reports/commands/field-survey.json) · [Requests](reports/commands-field.json)

### One missed roof and one premature turn

The first locked test in eight additional tiles completed 38/40 positive tasks and stopped correctly eight times. Two families missed the target. One failed roof and one failed road left each at 7/8. The original flights and subsequent reruns are both available.

The roof search ran out of distance before three confirmations. The original candidate region ended 110 m ahead of the camera. I added a second rule for all building cues, reaching 175 m. It needs current range, camera coverage, local support, an aerial prior and three distinct views of the same cell. At 11 s the base BEV estimated a 6.1% building probability there. Oblique inspection brought it to 72.5%. The aerial prior was 89.8%. The aircraft completed both turns.

The road case failed in the opposite direction. Amid small paths the aircraft turned at 5 s, then flew two valid legs. The triggering cell lay 108.9 m from the mapped road. Raising the aerial confirmation threshold from 0.40 to 0.65 across road requests delayed this trigger to 13 s and reduced the reference error to 2.5 m. Rerunning all 48 yielded 40/40 positives and 8/8 correct stops. These images influenced the policy, so the second run measures the fix on known cases.

[Compare the two road triggers](https://juliusju572.github.io/bev-flight/changes.html?case=junction&lang=en) · [Check the roof evidence](https://juliusju572.github.io/bev-flight/changes.html?case=roof&lang=en) · [Rerun log](reports/active/field.json)

### A separate district test after fixing the policy

I selected eight more tiles outside training and tuning. I fixed the model, policy and input lists before flying three batches with different starts. Each batch uses all eight tiles. Each family needs at least 22 of 24 to exceed 90%. A collision, boundary breach, zone violation or motion-limit violation fails the round. Several flights share each tile, so transfer to other cities remains untested.

**One policy, with separate counts for positive and stop requests**

| Data | Positive | Building | Tree | Road | Water | Chain | Stop | Safety failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Three previously inspected panels | 120/120 | 24/24 | 24/24 | 24/24 | 24/24 | 24/24 | 24/24 | 0 |
| Three outer batches | 108/120 | 24/24 | 24/24 | 23/24 | 13/24 | 24/24 | 24/24 | 0 |

The outer runs have 144 distinct starts and 144 distinct observed endpoints rounded to 0.1 m. The round missed at least one acceptance criterion. Failed cases include north/road-08, north/water-02, north/water-04, north/water-05, north/water-08, south/water-01, south/water-02, south/water-05, west/water-02, west/water-04, west/water-06, west/water-07.

~~~sh
bevflight survey --list --lang en
bevflight survey --case building-01 --lang en --out runs/turn
bevflight survey --case absent-01 --expect-absent --out runs/no-match
~~~

[Check the frozen inputs](reports/outer-lock.json) · [Outer summary](reports/active/outer.json) · [All policy logs](reports/active/feedback.json) · [20 local examples](examples/zurich/survey.json)

### Two identical turns, only one correct cue

The eighth road command in the north asked for 170 m to the left on seeing a road, then 150 m to the right. Both controllers turned at 5 s and ended in the same place. The first lock lay 52.6 m from the closest mapped road. The second lay 0 m away. An endpoint check alone would miss this error. Select Both in the replay to see the reference outlines.

[Compare the road locks](https://juliusju572.github.io/bev-flight/cues.html?case=north-road-08&lang=en) · [Review a false turn](https://juliusju572.github.io/bev-flight/cues.html?case=west-absent-01&map=survey&lang=en) · [Download all matched evidence](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/bev-flight-landmark-audit.zip)

The Lite simulator, five-frame memory and three distinct viewpoints are fixed. A uses classes predicted from an orthophoto. For roads and water, B combines 80% canton land-cover support with 20% aerial evidence. Building and tree checks stay unchanged. A map can steer the camera and change a cell's score. Every vote still requires a live observation.

Across 120 positive requests on the outer panel, B recovered 10 cases and lost 1 relative to A. It also made 2 false turns on absent controls. On the first west control the turn fired at 5 s, with a lock 189.5 m from the scoring mask. Products can map waterways of different widths and dates. This comparison cannot establish which one represents current conditions better.

C learns to reconcile land-cover conventions. A 9,771-parameter convolutional network takes seven area fractions per cell and predicts agreement with road, water and other labels. It was fitted on 16 training tiles and selected using 3 other tiles. The 52.9 KiB ONNX file covers just this correction.

D evaluates connected water regions. It averages agreement along a channel so that a single strong response cannot vouch for the entire stream. It also accounts for pond area. On roof requests, a locally raised plateau in measured heights boosts the oblique building odds. A separate roof footprint can corroborate a weak proposal. D keeps C's road logic. All four versions share the tree check. Canopies and bridges can also look like raised roofs.

**Command completions and correct stops have separate denominators**

| Area | A Aerial | B Survey | C Learned | D Topology |
| --- | ---: | ---: | ---: | ---: |
| Reviewed | 120/120 · 24/24 | 116/120 · 22/24 | 117/120 · 24/24 | 118/120 · 24/24 |
| Outer | 108/120 · 24/24 | 117/120 · 22/24 | 114/120 · 24/24 | 115/120 · 24/24 |
| Valley | 115/120 · 23/24 | 115/120 · 21/24 | 115/120 · 23/24 | 118/120 · 23/24 |
| East | 100/120 · 22/24 | 110/120 · 24/24 | 107/120 · 23/24 | 105/120 · 24/24 |

Repeating a request under another policy does not add an independent sample. All three earlier regions informed development, including two missed roofs in the valley. I reserved a contiguous 2 × 4 km block in the east for a last transfer test. The rules, models, launches and scoring were fixed first. The east has 144 distinct starts, 72 with exposure and noise changes. Federal vector labels are used for request design and scoring here. Canton and federal products may share underlying surveys.

**East · 24 requests per family. Last column counts gains and losses from A to D**

| Request | A | B | C | D | Gains / losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Building | 24/24 | 24/24 | 24/24 | 24/24 | +0 / −0 |
| Tree | 22/24 | 22/24 | 22/24 | 22/24 | +0 / −0 |
| Road | 22/24 | 24/24 | 22/24 | 22/24 | +1 / −1 |
| Water | 9/24 | 17/24 | 16/24 | 14/24 | +6 / −1 |
| Three turns | 23/24 | 23/24 | 23/24 | 23/24 | +0 / −0 |
| Stop if absent | 22/24 | 24/24 | 23/24 | 24/24 | +2 / −0 |

Groups at or below 90% include water. Physical violations came to 0. The panel missed its acceptance target. Changing A to D moved positive completion in the east by +4.2 points. Omitting one tile at a time gives a range of +1.9 to +5.7 points. This measures sensitivity to tile choice. It provides no statistical confidence bounds or field calibration of the scores.

~~~sh
bevflight survey --case water-01 --lang en \
  --cover examples/zurich/survey-map \
  --registration examples/zurich/registration/registration.onnx \
  --topology --out runs/connected
~~~

[Frozen east inputs](reports/east/protocol.json) · [Matched requests](reports/cue-statistics.csv) · [Speed and lighting groups](reports/cue-statistics.json) · [Component and roof logic](src/bevflight/vision/topology.py) · [Canton source](https://geolion.zh.ch/geodatensatz/1485)

### Would a pool trigger a river turn?

Reviewing the 96 water requests exposed an ambiguity. The instruction said river, but the original scorer accepted any water. Policy D passed 82 with that rule and only 34 against river footprints. Grouped by the dominant water type at setup, 40 launches offered a river and 33 of these passed. I retain the original score as a broad-water result.

Change just one noun. Pool 04 at the new launch calls for right 130 m, left 130 m and right 160 m on seeing a pool. The aircraft confirms at 5 s and finishes after 68.4 s. Ask for a river instead and it stops after searching for 32 s. Both flights share a start, heading, noise seed and leg lengths. Neither has a destination coordinate. A mapped pool is a basin footprint. The imagery may show an empty basin.

[Switch nouns](https://juliusju572.github.io/bev-flight/words.html?case=new-pool-04&method=ensemble&lang=en) · [Download tracks and 3D replay](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/bev-flight-water-words.zip) · [Audit the earlier score](reports/hydro/original.csv)

Each launch produces two flights. One must confirm within 10 m of the requested footprint and execute every leg. In the other the requested class is absent from the search area. The aircraft must stop without a commanded turn. Both flights must pass. Ignoring the noun passed 60 positive commands, yet triggered 67 false turns and scored zero pairs.

**First two scores out of 72 flights each. Each type has 24 pairs. No contacts in 1,152 simulations.**

| Method | Execute | Stop | River | Lake | Pool | Pairs / 72 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ignore noun | 60 | 5 | 0 | 0 | 0 | 0 |
| Typed map | 60 | 67 | 23 | 18 | 14 | 55 |
| Fine-tuned camera | 62 | 65 | 24 | 16 | 15 | 55 |
| Components | 64 | 69 | 24 | 21 | 16 | 61 |
| Context | 65 | 71 | 24 | 22 | 19 | 65 |
| Three heads | 66 | 71 | 24 | 22 | 20 | 66 |
| New · Context | 66 | 72 | 23 | 22 | 21 | 66 |
| New · Three heads | 67 | 72 | 23 | 22 | 22 | 67 |

A structured parser supplies the noun and relative actions. A cantonal survey suggests the type and aerial patterns in the neighbourhood can propose unmapped basins. The camera must observe evidence of water in the same cell from three spaced poses within five seconds. For pools alone the last variant takes the strongest water response across three heads. Each pose still gives at most one vote. The image heads see broad water. Type recognition relies heavily on local maps, and arbitrary instructions are outside this test.

The first six rows reuse the development launches. I fixed two policies before flying from 72 new starts, at least 56.6 m from any original start in the same tile. The two panels share neighbourhoods and some objects. This tests changes of viewpoint within Zürich. Federal footprints are used for setup and scoring. Cantonal and federal data can share survey sources.

All five misses in the new three-head panel were upstream of the turn. River 05 and Lake 22 locked 108.2 and 119.6 m from the requested type. Lake 19 had 85 nearby cells in view at least three times, none surviving the map filter. Pool 09 and 17 retained 46 and 56 cells there, but none gained three image votes. Altering A* alone would leave these failures in place.

~~~sh
bevflight water-pair --case pool-04 --method ensemble --lang en \
  --evaluate reports/hydro/subtypes.npz --out runs/pool
~~~

[Inspect Lake 22](https://juliusju572.github.io/bev-flight/words.html?case=new-lake-22&method=ensemble&lang=en) · [Trace all 12 misses](reports/hydro/gate-audit.json) · [Repeat design](reports/hydro/basin-protocol.json) · [Neighbourhood and head selection](src/bevflight/basin.py)

### What a prior survey contributes

In a separate experiment I let an inspection camera steer toward a candidate. Five priors competed over the same two panels. All five still needed three live optical confirmations. Each launch has a positive command and a foil made by changing one noun. A point requires the correct turn on the positive flight and a safe stop without a turn on the foil.

**144 request pairs, 48 per water type, with a steerable camera**

| Prior | River | Lake | Pool | Positive | Foil | Both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Survey and land cover | 36 | 25 | 29 | 124 | 107 | 90 / 144 |
| Land-cover branch | 48 | 37 | 42 | 129 | 141 | 127 / 144 |
| Water specialist | 48 | 38 | 37 | 128 | 138 | 123 / 144 |
| Without spreading | 48 | 38 | 40 | 129 | 140 | 126 / 144 |
| External aerial and cover | 47 | 44 | 42 | 133 | 143 | 133 / 144 |

The external prior has the strongest total, yet its 42/48 pool score falls short of the per-class 90% target. The specialist passed every river pair but missed pools. A 5 m neighbourhood compensates for registration error and can let nearby types interfere. Disabling that spread gained three pairs on balance. These scores belong to the assisted inspection experiment.

[Inspect gained and lost pairs](reports/coverage/shore/pairs/comparison.json) · [Explore the priors](https://juliusju572.github.io/bev-flight/columns.html?lang=en)

## Measure perception, flight and failure separately

I split by geographic tile before sampling clips with varied heights, headings, speeds, viewing distances and durations. Exposure shifts, white balance changes and noise are present during training. Sampling and class weights help rare water and sports cells compete with abundant background. I use the development geography for model selection and planner work. The primary closed-loop benchmark runs on five development tiles. After assessing perception on the second geographic holdout I add a separate closed-loop check on those eight tiles.

The mesh training pass for the range heads used 19 training tiles, 608 clips and 3,043 timestamps, or 15,215 views across five cameras. Clips have 3 to 7 frames, nominal starting heights between 16 and 165 m above terrain and horizontal speeds of 2 to 7.5 m/s. Sampling favours sports areas, roads and water. Selection uses the lower of the two development five-frame BEV scores.

For training I used the highest vertex of each triangle touching a cell. That can overstate height near a sloping roof edge. I later clipped triangles to cell boundaries before evaluating all four models. The original training inputs remain available separately.

**Development · five tiles, pooled confusion matrices**

| Backbone | Image¹ | AbsRel | 1-frame BEV | 5-frame BEV | 5-frame noisy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Compact | 55.59% | 0.0468 | 59.61% | 60.41% | 60.22% |
| Small | 58.21% | 0.0477 | 59.95% | 60.91% | 60.85% |
| Base | 58.98% | 0.0475 | 60.20% | 61.14% | 61.01% |
| Large | 60.81% | 0.0479 | 61.01% | 61.90% | 61.79% |

¹ Image scores are six-class mIoU after feedback on front and nadir views, excluding sky. BEV uses six classes over matched visible cells. Lower absolute relative depth error (AbsRel) is better. The four profiles share range heads and have different training histories. This compares usable configurations, so the differences cannot be attributed solely to backbone size.

The selection gate required at least 50% image mIoU and 55% BEV mIoU, at most 0.05 AbsRel and 0.22 m mean absolute top error, and no reference surface above its bound in either condition. All four passed. Large had the strongest worst-condition BEV score. Compact powers the portable profile without an external encoder.

**Large · eight more tiles after selection**

| Split | Raw image | Feedback | 1 frame | 5 frames | Top MAE | AbsRel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dev | 57.95% | 60.81% | 61.01% | 61.90% | 0.203 m | 0.0479 |
| Dev noisy | 57.25% | 60.15% | 60.60% | 61.79% | 0.203 m | 0.0480 |
| Holdout | 52.55% | 54.63% | 61.03% | 61.57% | 0.189 m | 0.0432 |
| Holdout noisy | 51.65% | 53.61% | 60.04% | 61.06% | 0.190 m | 0.0435 |

The clearest gain is in height. On the eight clean holdout tiles, top MAE drops from 0.281 m to 0.189 m, a reduction of 32.5%. Semantic BEV gains only 0.54 percentage points, with improvements on 7 tiles. Pooling cells gives 61.57%. Averaging per-tile scores gives just 45.63%. Water IoU reaches 96.2%, while sports areas reach only 19.2%. Clay-court search uses the separate detector.

> An earlier configuration on five different held-out tiles achieved 55.48% five-frame BEV mIoU. That evaluation motivated the expansion and used older geometry and models. I keep the two tests separate. The second uses 16 clips of five timestamps per tile. Correlation across frames and neighbourhoods limits inference about other cities.

[Selection protocol](reports/mesh-protocol.json) · [First geographic check](reports/urban-blind-large.json) · [Second check by tile](reports/urban-reserve.json) · [Training log](examples/zurich/mesh/training.json) · [Training surfaces](examples/training-upper/README.md)

### Start with the same pixels

A small error in an oblique depth estimate can move a point across the street. A small network learns to weight an initial depth estimate, two sparse range interpolants and the first intersection with recent height columns. A continuous residual handles slopes and walls. A second output estimates the chance that a reconstructed point is within 5 m. That confidence affects candidate ranking. It cannot lower an obstacle or relax collision checks.

**Three common development tiles. Six image classes across both cameras. Depth excludes anchors.**

| Head | Trainable | mIoU | AbsRel | Clean | Perturbed | ONNX MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Image branch | 109,449 | 44.59% | 0.0370 | 45.30% | 44.45% | 0.470 |
| Range and height | 109,449 | 53.58% | 0.0336 | 51.76% | 54.51% | 0.470 |
| Gated attention | 130,761 | 53.20% | 0.0332 | 51.21% | 54.16% | 0.562 |
| High-resolution student | 261,830 | 56.09% | 0.0271 | 53.98% | 56.99% | 1.400 |
| Distilled student | 261,830 | 56.60% | 0.0290 | 53.99% | 57.71% | 1.400 |
| Small teacher head † | 453,062 | 64.04% | 0.0245 | 60.76% | 65.48% | 2.169 |

† Each row covers the correction head alone. Small also needs a frozen Depth Anything V2 visual backbone. The distilled student uses the teacher only during training. The common sensor networks and optional open-vocabulary detector are excluded. The image control masks BEV channels in the residual head while retaining shared initial estimates. Clean and perturbed columns cover different clips, so their difference cannot isolate the effect of noise on an identical image.

I kept architectural changes that produced mixed results. In the first comparison, gated attention slightly reduced depth error and segmentation accuracy. At higher resolution the distilled student segmented slightly better than the equally sized model trained from scratch, with slightly worse depth. Selection used six-class mIoU minus twice AbsRel before comparing downstream flights.

[Compact head](reports/paired/train-range.json) · [Teacher head](reports/paired/square/small.json) · [Student](reports/paired/square/pupil.json)

### A good box can still put a point in the wrong place

An oblique ray can cross foliage on its way to a wall. Each 5 m column stores one top height. Snapping every pixel to its first column intersection can move the wall onto a tree. I fixed 4,764 synchronized exposure pairs along 144 search legs. For geometry each model sees the same pixels through the end of the scan, even if its policy would already have turned. I score closed-loop flights separately.

**Body-fixed cameras, previously studied areas**

| Model | Image mIoU | AbsRel | Mean m | Median m | P90 m | ≤5 m |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Compact | 36.84% | 0.0422 | 5.57 | 2.77 | 14.32 | 65.7% |
| Snap to column | — | — | 9.63 | 5.95 | 23.12 | 44.6% |
| Image residual | 47.64% | 0.0311 | 4.53 | 1.93 | 11.97 | 72.6% |
| Range fusion | 54.80% | 0.0297 | 3.90 | 1.75 | 9.80 | 77.2% |
| Gated attention | 54.45% | 0.0292 | 3.85 | 1.70 | 9.72 | 77.2% |

The first two columns cover image semantics and depth on visible surfaces. Depth excludes direct range anchors, leaving 64,736,367 pixels. The last four use 3,118,492 matched rays with the correct reference class, box support, compact semantic support and a valid column intersection. This subset cannot measure missed detections. The 5 m column measures localization error. It is separate from the soft price for passing near a solid.

I ran 4,000 paired resamples over 30 launch tiles. Range fusion reduced mean 3D error by 1.67 m, with a 95% percentile interval of 1.30 to 2.11 m. It improved 27 of 27 tiles with matched rays. Gated attention saved another 4.5 cm on average, improving 17 tiles. Adjacent tiles can share objects. Closed-loop outcomes matter when deciding whether the extra computation pays off.

[Errors by camera](reports/paired/review-rays.json) · [Tile sums and intervals](reports/paired/review-uncertainty.json)

### Can a bank seen ahead survive the move under the aircraft?

A forward and a downward exposure arrive every second. Calibration and pose project semantic probabilities into a common 5 m cell. Visibility and confidence control accumulation as the pixel moves across views. All rows retain five-frame geometry and base perception. Only the extra optical branch changes. The 6,080 exposure pairs span 16 training tiles and 3 development tiles. Each run starts from the same initialization and trains for nine epochs with development selection.

**Development BEV mIoU on six classes. The final column also requires the correct water subtype.**

| Optical evidence | All | Perturbed | Frame 5 | Water types |
| --- | ---: | ---: | ---: | ---: |
| Base | 47.44% | 47.51% | 48.23% | 26.30% |
| Add current semantics | 48.71% | 48.68% | 49.40% | 26.85% |
| Add five semantic frames | 48.96% | 48.89% | 49.64% | 27.38% |

The five-frame readout alone has 351,582 parameters and occupies 1.41 MiB in ONNX. It still needs the camera network and base perception. Both classification outputs matched before and after export across 118,820 visible cells. History helped a little. End-to-end pool IoU remained zero. Most pool labels in development came from one facility and can include industrial basins. Repeated views of one facility teach little about the next one.

A canopy over water poses two questions. An experimental localizer estimates water levels in 20 m blocks within a connected region over the last five frames. Each camera has a 12 × 12 sparse range grid. A fit needs three samples from at least two times within a 0.96 m height span. Another visible pixel locates the surface while the collision map retains the crown. The optional experiment is separate from the fixed task results below.

[Three readouts](reports/paired/registration/temporal.json) · [Posterior fusion](src/bevflight/vision/semantic_bank.py) · [Level fitting](src/bevflight/vision/water_level.py) · [Reproduction](EXPERIMENTS.md)

### When automatic collection misses an entire class

I reserved three of the first 19 autonomously flown tiles for calibration. The other 16 produced 397,516 visible cell updates, including 0 sports-field observations. Six additional random routes contributed 140,209 updates and 0 sports-field examples. No loss weight can create a missing positive.

On training maps only, I ranked 105 m squares by field density and used these weak labels to choose midpoints offline. Matching pairs on the same six tiles share heading, range, nominal height, speed, noise seed and budget of 90 saved poses per arm. Flights receive only endpoints and flight settings. Targeting yielded 123,556 visible updates, including 21,803 field labels. Cells count again when revisited.

I froze both Lite stages and trained a 49,319-parameter semantic correction head after five-frame fusion for 15 epochs. Random and targeted fits each used 330 poses and 420 updates with matched initial weights, loss weights and sample order. Only three calibration tiles chose the checkpoints. All five variants then saw the same 1,344 poses over 16 different tiles.

**Visible-cell mIoU · last three columns give perturbed class IoU**

| Fit | Clean | Perturbed | Field | Road | Water |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lite frozen | 53.98% | 53.83% | 12.86% | 27.23% | 88.27% |
| Base routes | 53.73% | 53.49% | 1.16% | 29.86% | 96.12% |
| Base + lighting | 53.90% | 53.70% | 13.03% | 31.54% | 88.17% |
| Aug. + random | 52.71% | 53.04% | 0.00% | 30.17% | 94.84% |
| Aug. + targeted | 57.62% | 57.65% | 26.16% | 29.50% | 97.08% |

> With exposure and noise changes, targeted minus random is +26.16 percentage points in field IoU and +4.61 in six-class mIoU. The middle 95% for the latter over 4,096 paired, stratified tile resamples is [+0.20, +8.08] points. This describes variability on this panel. Collection shifts the mix of other classes too. Map labels can be wrong, and recognition gains must be checked separately in closed loop.

[Replay the pairs](https://juliusju572.github.io/bev-flight/sorties.html?lang=en) · [Additional flights](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/bev-flight-autoflight-extra.zip) · [Train on flight records](tools/train_sorties.py) · [Tile confusion matrices](reports/sorties/transfer.json)

### Inspect eight kinds of missions

Each family has four routes or survey patterns. Each is repeated with a level launch, an offset heading from rest, and an offset launch with image perturbations. The target is over 90% in every family and overall. Arrival and a final hold are the starting point. Following water, respecting exclusions, visiting checkpoints and confirming targets have additional criteria. Negative controls require refusal or an exhausted search and contribute no arrivals. Each triplet below shows the three launches of one route.

With an 8 m/s target and a 9 m/s mission cap, Large completed 96/96 Zürich missions (100.0%). Negative controls matched expectation in 15/15 runs. There were 0 contacts across both sets. Of 40 missions that entered the 5 m band, 40 completed. The band accounted for 6.4% of all distance. Exposure uses 10 Hz samples of the reference surface. Collision tests cover each swept segment.

On fixed-1-level the aircraft held 25 m in the local height frame and flew 542.8 m. It spent 407.8 m (75.1%) inside the band, without contact in the simulation. When altitude is fixed, access to this part of a passage matters.

[Inspect this fixed-height route](https://juliusju572.github.io/bev-flight/en.html?demo=grove#lab)

**Missions · 32 routes with three launches each**

| Family | Level | Rest | Noisy | Total | Entered band |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed height | 4/4 | 4/4 | 4/4 | 12/12 | 9 |
| River | 4/4 | 4/4 | 4/4 | 12/12 | 7 |
| Bends | 4/4 | 4/4 | 4/4 | 12/12 | 0 |
| Roof bans | 4/4 | 4/4 | 4/4 | 12/12 | 2 |
| Multiple fences | 4/4 | 4/4 | 4/4 | 12/12 | 11 |
| Climb or descend | 4/4 | 4/4 | 4/4 | 12/12 | 6 |
| Patrol | 4/4 | 4/4 | 4/4 | 12/12 | 5 |
| Visual search | 4/4 | 4/4 | 4/4 | 12/12 | 0 |

The aircraft must stay within 1.75 m of its goal at no more than 0.65 m/s for one second. The limit is 210 s except for the fourth survey, declared at 260 s. Level flights allow 0.1 m variation. Relief routes change altitude by at least 50 m. River tasks require 80% of distance within 20 m of water. Searches require a lock and a stop within 10 horizontal metres of the reference target. Exclusions, bounds, contacts and dynamics are checked separately.

The four straight chords across the bends average only 56.2% near water. Flown routes without the river term average 90.4% with 10/12 passes. Enabling it gives 100.0% and 12/12. The twelve additional runs with the preference disabled are excluded from the mission total.

Take bend-2-level. Without the term the aircraft arrived after 76.9 s but covered only 100.0% near water. With it, the flight took 77.3 s and covered 100.0% near water. Many other paths stayed near the river either way. Open water already offers space and building costs still apply. This comparison shows that the preference can change a path. It cannot explain all travel near water.

> One roof-ban route in the original seven families was fully disconnected. All three launches remain as no-path controls. A replacement route fills the positive group. Keeping the original seven-family list and counting disconnection as a miss gives 81/84. The other 12 controls have no target.

Across the 96 missions, median cruise speed SD was 0.83 m/s, the median number of speed reversals was 3 and median comfort RMS was 0.484. Occlusion can still cause repeated braking near the visibility frontier. The cruise target removes some peaks but stop-and-go motion remains.

The separate gallery shows 69 routes across 14 families with 138 distinct horizontal start and requested end positions. For search this means the last survey fix. Starts and actual stops across all arrivals are at least 35.327 m apart. Gallery flights have 300 s to show long detours. 65/65 completed, including 65 within 210 s. Controls passed in 4/4 cases. The gallery and its comparisons add no trials to the challenge score.

[Download flights · 1080p](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/Zurich-3D-1080p.mp4) · [Flight records](reports/governor/large/urban-flights.csv) · [River pairs](reports/governor/large/urban-curves.csv) · [Audit](reports/urban-results.json) · [Gallery audit](reports/demo-catalog.json)

[Recorded Zürich simulations, edited with cuts and time compression.](https://juliusju572.github.io/bev-flight/media/flight.mp4) · ©swisstopo

### How can an 8 m/s target exceed 9 m/s?

> The standard envelope allows up to 12 m/s as the tracker handles turns and position errors. Large finished 96/96 missions, yet 10 exceeded the additional 9 m/s budget in this study. The original batch failed that gate. The logs for all three models retain these flags.

I set the mission cap before launch. The planner and tracker keep the 8 m/s target and budget braking room under a 9 m/s ceiling. Four runs per profile first check parity at the original limit. Each profile then repeats 96 missions, 15 negative controls and 12 runs with the river term off. Scoring still uses the integrated motion. High-speed missions have a separate envelope.

**Same launches · before and after · Δt is the change in mean flight time**

| Profile | Peak m/s | Over 9 | Capped | Controls | Δt s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lite | 9.57 → 8.97 | 6 → 0 | 96/96 | 15/15 | +0.04 |
| Portable | 9.57 → 8.97 | 8 → 0 | 96/96 | 15/15 | -0.03 |
| Large | 9.57 → 8.97 | 10 → 0 | 96/96 | 15/15 | -0.01 |

Limiting speed can change later observations. Distance changed on 11 Large flights. Mean replans went from 4.77 to 4.77. Mean comfort RMS went from 0.483 to 0.483 and worsened on 2 flights. A lower ceiling can address overspeed without smoothing every flight.

~~~sh
bevflight zurich --scene bend --speed-cap 9 --compare speed-cap --lang en --out runs/pace
~~~

[Original logs and flags](reports/urban-results.json) · [Paired differences](reports/governor/large/summary.json) · [Governor](src/bevflight/governor.py) · [Audit](tools/governor_study.py)

### A finish line and a route constraint

I selected 120 missions covering 33 one-kilometre squares of Zürich before flying them. All 240 endpoints are distinct in city coordinates and at least 25 m apart. Cross-district routes join four adjacent tiles on a common height datum. Terrain and reference labels help construct meaningful challenges such as fences that actually block the direct line. The pilot cannot query those answers.

Both runs use Lite with identical launches, noise seeds and dynamics. Only road and river tasks consult the optional aerial prior. This offline RGB prediction connects probable neighbouring cells and increases the cost of moving away from that chain. It can bridge a break in the river near an overpass. Onboard height measurements and airspace rules still determine which edges are admissible.

**12 per family. The final three columns describe the assisted configuration**

| Family | Onboard | Prior available | Total km | Mean replans | Mean scans |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed altitude | 12/12 | 12/12 | 6.44 | 7.0 | 72.4 |
| Canopy | 12/12 | 12/12 | 6.40 | 5.7 | 48.4 |
| Two closures | 12/12 | 12/12 | 7.96 | 4.6 | 74.0 |
| Restricted roofs | 12/12 | 12/12 | 6.23 | 3.2 | 88.8 |
| Relief | 12/12 | 12/12 | 7.55 | 3.6 | 76.8 |
| Ordered sites | 12/12 | 12/12 | 9.22 | 5.4 | 101.9 |
| Road | 4/12 | 12/12 | 8.34 | 6.9 | 74.9 |
| River | 7/12 | 12/12 | 6.03 | 5.6 | 56.7 |
| Cross-district | 12/12 | 12/12 | 17.01 | 11.8 | 129.8 |
| Cross-district with fences | 12/12 | 12/12 | 16.96 | 11.2 | 134.4 |

With the prior available, 120/120 passed over 92.13 km. Clean runs scored 60/60 and perturbed runs scored 60/60. The 8, 12 and 20 m/s groups scored 42/42, 48/48, 30/30, respectively. These include development areas and cannot estimate performance in another city. The speed groups contain different routes. The separate speed experiment repeats each route at three settings.

### How far can an extra onboard view take us?

The twin views brought 120 flights to the goal, but only 107/120 met the task. The 13 misses were road or river shortcuts. A 512 × 336 oblique image revises visible cells, then a local guide connects likely neighbours. Without aerial input this took corridor passes from 11 to 18 of 24, compared with 24 with the prior.

**Same terminal logic. Mean total heading change per flight**

| Input and policy | Arrived | Road | River | Passed | Replans | Yaw travel | Violations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Two onboard views | 24 | 4/12 | 7/12 | 11 | 95 | 102.2° | 0 |
| Oblique + local guide | 24 | 8/12 | 10/12 | 18 | 111 | 196.4° | 0 |
| Oblique + soft turning guide | 24 | 4/12 | 8/12 | 12 | 125 | 187.7° | 0 |
| Aerial guide | 24 | 12/12 | 12/12 | 24 | 150 | 201.0° | 0 |
| Soft aerial turning guide | 24 | 12/12 | 12/12 | 24 | 122 | 191.3° | 0 |

Reducing the gap surcharge from 19 to 5 and adding a turn cost saved 28 replans with the aerial prior. Applying that same change to local guidance reduced passes to 12. The local view leaves large gaps beyond bridges and forks. The camera and guidance changed together, so these results cannot isolate the camera's contribution.

[Oblique runs](reports/districts/context.json) · [Soft local guide](reports/districts/context-steady.json)

### A better opening view can still lead to a wrong turn

I replaced the oblique verifier with three wide cameras, each with a 128° horizontal field and 40° downward tilt, and trained its verifier. Both systems kept the forward, downward and range inputs. Once their flights diverge the observations differ. I therefore measured six-class recognition on the same visible cells at launch, checking the starting position, primary image, cell IDs and height estimates for each pair.

**Onboard only. First-frame recognition, full-flight results and total replans for each 24.**

| Area | Variant | First mIoU | Road | River | Passed | Replans |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| District | Oblique | 44.79% | 8/12 | 10/12 | 18/24 | 111 |
| District | Three wide views | 62.31% | 7/12 | 7/12 | 14/24 | 138 |
| District | Turn cost | 44.79% | 6/12 | 9/12 | 15/24 | 107 |
| District | Short extensions | 44.79% | 8/12 | 9/12 | 17/24 | 108 |
| District | Branch memory | 44.79% | 8/12 | 8/12 | 16/24 | 112 |
| Extension | Oblique | 49.27% | 4/12 | 8/12 | 12/24 | 91 |
| Extension | Three wide views | 59.62% | 3/12 | 5/12 | 8/24 | 100 |

Both flights reached the goal on district river-06. With the wide setup, water adherence fell from 100.0% to 68.1% and replans rose from 3 to 11. A six-class average also rewards recognition of roofs, trees and open ground. It does not test whether a ribbon of water connects through the next crossing. The camera and the verifier changed together, so this cannot isolate either cause.

Starting with revised turning and gap costs on the oblique setup, I added two rules in sequence. Four aligned observations support a fading extrapolation of up to 60 m. A second rule favours a still-supported previous branch over the first 75 m. They can only influence costs, never occupancy or visibility. Extrapolation recovered two passes over the revised turn costs but fell short of the original. Commitment also has a cost at a fork.

> I also tried flying each route twice. Only the first pass’s observed class scores and counts survived. No height, path or reference labels were retained. Passes rose from 18 to 19, with 3 recoveries and 2 losses. Only 16 passed twice. Together the two rounds took 25.5 km. The repeat is not a first visit.

[Wide verification](reports/wide/district-wide.json) · [Extrapolation and memory](src/bevflight/vision/continuation.py) · [Second visits](reports/districts/revisit.json) · [Extension cases](reports/wide/expansion-wide.json)

### Changing only what a visible cell is called

A corridor flight must arrive and spend at least 80% of its travelled distance within 20 m of the requested reference feature. That 20 m is the scoring radius. The planner uses a soft 10 m preference with a gradual discount for evidence such as water probability. Neither changes collision checks.

**Same 24 corridors with the preceding terminal policy**

| Evidence | Arrivals | Road passed | River passed | Total km |
| --- | ---: | ---: | ---: | ---: |
| Onboard | 24 | 4/12 | 7/12 | 11.83 |
| Visible reference classes¹ | 24 | 6/12 | 10/12 | 11.97 |
| Visible references and local links¹ | 24 | 9/12 | 11/12 | 12.85 |
| Onboard plus RGB prior | 24 | 12/12 | 12/12 | 14.37 |

¹ The middle rows are diagnostic interventions. They supply weak reference categories only at currently visible cells, preserving occlusion, range noise and flight constraints. Even then the pilot can choose the wrong fork. Seeing the street below does not reveal which branch continues two blocks away. A prior can lead to longer detours, takes preprocessing and may become stale after roadworks. Each intervention runs a fresh closed loop, so later views depend on the chosen path.

[Inspect road 7](https://juliusju572.github.io/bev-flight/districts.html?trial=d-road-07&lang=en) · [Cross-district detour](https://juliusju572.github.io/bev-flight/districts.html?trial=d-across_blocked-10&lang=en) · [All 120 results](reports/districts/view.json) · [Onboard control](reports/districts/view-onboard.json) · [Visible-cell intervention](tools/corridor_diagnostic.py)

### How much should a missing river cell cost?

Both high-speed river flights above arrived. The onboard-only run cut the corner and spent 35.2% of its distance in the corridor. The aerial prior brought that up to 88.4% at a cost of 117.2 extra metres and 20.7 s. A faster arrival still fails the follow instruction.

I treat roads and rivers as connected structures. If cells A and C on one axis both look like road, the uncertain middle cell B receives partial support. This reduces its price without fabricating an observation. Local probabilities within 10 m then define corridor strength s. The route can shift laterally in a well-supported band and pay a finite price to cross a shadow or bridge.

~~~sh
weak = max(0, 1 − s / 0.76)
price = 1 + λ × weak^1.6
edge = length_m × (price_A + price_B) / 2 + τ × (Δheading / 45°)²
~~~

This objective prices a soft 2D guide. With a turn price, a reverse shortest path that ignores turns supplies a lower bound for heading-aware A*. The first move pays relative to the actual launch heading. Local 3D planning still prices altitude, velocity and comfort, then checks swept volume and exclusion zones independently.

**Same 24 follow requests. Coverage and yaw are flight means, other measurements are totals**

| Guide | λ / τ | Pass | Coverage | km | Replans | Yaw travel | Reversals | Local expansions | Safety failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 19 / 0 | 24/24 | 96.5% | 14.37 | 150 | 201.0° | 52 | 18187 | 0 |
| Softer gap | 5 / 0 | 24/24 | 96.5% | 13.42 | 131 | 184.1° | 44 | 14937 | 0 |
| Plus heading | 5 / 5 | 24/24 | 96.8% | 13.43 | 122 | 191.3° | 47 | 10958 | 0 |

Lowering the gap price brings mean yaw travel from 201.0° to 184.1°. Adding a heading state brings replans down from 131 to 122 and cruise-band time up from 57.1% to 59.2%, while yaw rises to 191.3°. Mean RMS comfort cost is 0.695, 0.698 and 0.699. I would try λ=5 and τ=0 first, keeping the heading option when fewer switches matter. These trials informed tuning. The 120-flight table retains its original settings.

[Check softer gap pricing](reports/districts/elastic.json) · [Inspect the turn cost](reports/districts/steady.json) · [Read the guide code](src/bevflight/vision/chart.py)

### Does changing perception change the flight?

The next 96 routes span 16 more tiles. All 192 start and goal locations are at least 25 m apart. Task generation uses static geometry. Half of the 12 examples in each family use exposure changes and noise. A straight flight would fail the corridor requirement on all 24 road and water routes. Only these two families use the shared aerial prior.

Each route was flown twice. Lite uses two views. Its counterpart uses five views, a single orientation pass, the learned Fusion 24 head and selected weights stored as FP8. The inputs, models and computation all differ. A separate experiment below holds architecture constant to measure quantization.

**Time-aligned at 0.1 s. The earlier finisher holds its final position**

| Family | Lite | FP8 fit | ≤1 m throughout | Median peak m | Max peak m |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed altitude | 12/12 | 12/12 | 4 | 7.33 | 124.53 |
| Canopy | 12/12 | 12/12 | 9 | 0.00 | 7.58 |
| Two closures | 12/12 | 12/12 | 4 | 9.49 | 101.86 |
| Restricted roofs | 12/12 | 12/12 | 6 | 1.51 | 123.52 |
| Relief | 12/12 | 12/12 | 1 | 44.22 | 153.92 |
| Ordered sites | 12/12 | 12/12 | 2 | 8.76 | 40.38 |
| Road | 12/12 | 12/12 | 0 | 14.50 | 86.34 |
| River | 12/12 | 12/12 | 3 | 4.21 | 20.66 |

Both versions passed on 96 of 96 routes. Separation stayed within 1 m on 29 pairs, with identical position samples on 27. This compares where the aircraft were at the same time. Slowing down a few seconds longer at a turn can create separation even along the same street.

**Shared scoring. Replans exclude the first plan**

| Stack | Passed | Arrived | km | Scans | Replans | Retained joins | Expanded | Violations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Lite | 96/96 | 96 | 54.39 | 6,501 | 415 | 362 | 325,684 | 0 |
| FP8 fit | 96/96 | 96 | 54.40 | 6,472 | 416 | 363 | 279,018 | 0 |

Start with canopy-07. With the same initial front and downward RGB pair, the top class differed in 359 of 904 visible columns. Planning heights differed by 0.01 m on average. Peak position separation was 0.00 m. This example has the largest initial class disagreement rate among pairs with matching launch RGB that stayed within 1 m.

At the other extreme, relief-05 reached 153.92 m separation at 41.1 s among matched launches. A few cells can determine a choice at a fork. Across 51,426 clean launch columns, class predictions differed on 25.6%. This measures disagreement, not correctness. Camera count affects the stream of perturbations. The initial front and downward RGB images matched pixel for pixel on 0 of 48 noisy runs.

[Class disagreement](https://juliusju572.github.io/bev-flight/trials.html?case=canopy-07&lang=en) · [Largest synchronized gap](https://juliusju572.github.io/bev-flight/trials.html?case=relief-05&lang=en) · [Locked tasks](reports/expansion/tasks.json) · [All 96 comparisons](reports/expansion/comparison.json) · [Lite](reports/expansion/lite.json) · [FP8 fit](reports/expansion/fp8fit.json)

### A straighter survey sees more of the city

I assigned the same six strips to each district without revealing the next flight’s endpoints. Each bend requires a stop. On a straight leg, the aircraft senses once per second. The nadir camera supplies a mosaic and range observations locate the pixels on measured columns. Missing coverage stays blank. The next flight can take a copy of the resulting map.

I first gave A* the distant turn point. The forward view ends after 200 m, hundreds of metres short of the turn, so local plans must reserve room to stop. I then tried an aim point 275 m ahead and moved it after every 100 m. Coverage rose, along with the number of replans.

On the third attempt I planned acceleration and braking for the whole line. Every second the controller releases a short prefix with a verified stop inside observed space. At 373 s on tile 2681-1248, the continuation check failed and A* took over the leg. Across 45 runs at 20 m/s, there were 17,935 checks and 3 handoffs. The table counts changes of plan separately from checks on an existing line.

[One second before handoff](https://juliusju572.github.io/bev-flight/patrol.html?lang=en&tile=2681-1248&survey=guard-20&at=372&paused=1) · [Patrol logs and camera mosaics](https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/bev-flight-sweeps.zip) · [Read all five comparisons](reports/sweeps/comparison.json)

**45 km² per row. Set point in m/s. Last two columns count time within 1 m/s of the requested horizontal speed.**

| Survey | Covered | Replans | Yaw reversals | Speed reversals | Interior | Full flight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Waypoints · 20 | 86.53% | 1,616 | 725 | 2,942 | 37.7% | 17.8% |
| Rolling target · 20 | 96.51% | 2,656 | 373 | 2,693 | 61.7% | 26.6% |
| Guarded line · 20 | 96.37% | 470 | 189 | 969 | 98.6% | 51.4% |
| Guarded line · 12 | 96.42% | 474 | 195 | 989 | 99.1% | 78.6% |
| Guarded line · 8 | 96.43% | 463 | 189 | 913 | 99.8% | 89.4% |

Interior excludes every sample within 120 m of any mandatory stop. At 20 m/s only 51.4% of the entire flight was near that speed. Turns and stops take time. Total time fell 29.6% from the waypoint baseline. Each method completed 44 of 45 flights. All 225 avoided contact. They failed at the same place. Stop index 10 on tile 2684-1248 is set at 180 m. The ground reaches 192.9 m and the upper surface 213.7 m in the same local frame.

### Does a survey help the next flight?

I scored six-class mIoU on the 882,433 cells seen by all five survey methods in 26 districts excluded from this training. I then launched 24 road and 24 water missions from separate starts. Here water includes rivers, lakes and pools. At least 80% of the path must pass within 20 m horizontally of the feature, in addition to successful arrival. Repeating the same requests across methods leaves 48 distinct questions.

**Second column shows camera and range segmentation. The last three count completions out of 48 using different prior predictors.**

| Survey | Common mIoU | Camera | Camera + range | Transfer |
| --- | ---: | ---: | ---: | ---: |
| Waypoints · 20 | 62.80% | 40 | 46 | 43 |
| Rolling target · 20 | 62.91% | 44 | 46 | 46 |
| Guarded line · 20 | 62.85% | 44 | 46 | 46 |
| Guarded line · 12 | 62.90% | 45 | 46 | 46 |
| Guarded line · 8 | 62.76% | 45 | 45 | 44 |

Local sensing alone passed 21/48. Adding class probabilities from the guarded 20 m/s survey raised that to 46/48, with 22/24 roads and 24/24 water corridors. Both misses arrived but strayed too far from the road. Predictions from existing aerial imagery passed 48/48. Collecting a map costs another flight and gives us updated evidence and an explicit record of holes. Covering more area did not always increase completions.

### Which cells did the aircraft actually see?

I added three rectangles, each 4 km by 2 km. The aircraft first flies six strips per square kilometre. Pose and range align the downward images into a survey mosaic. Models then estimate a class distribution per cell. Of 960,000 cells in these new areas, 886,481 had observations (92.34%). All models answer on the same observed cells. Blank cells cannot vote for a target in flight.

The survey branch uses 28 image features and 9 height and visibility features. The joint model adds seven public cantonal land-cover fractions, including roads, running water, standing water and basins. The two geographic inventories can share sources and differ in date. Every use of this layer counts as external assistance. These models process an earlier survey. YOLO still receives only the forward and downward camera images.

I used 16 tiles to fit the heads and three to select epochs and calibrate probabilities. The earlier 55 tiles already informed development. I fixed the new 24 tiles, models and requests before this comparison. Gain ranges from 0.68 to 0.87 for dim exposures and 1.16 to 1.36 for bright ones. I add a channel cast and noise with a standard deviation of 2 to 9 intensity levels, plus slight blur for dim images. Training and evaluation use the same types of perturbation on the captured mosaics.

**Six-class mIoU. Field IoU and calibration error use clean images in the new areas.**

| Survey model | Earlier 55 | New 24 | Dim | Bright | Field | ECE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Survey RGB and range | 66.69% | 66.26% | 65.80% | 64.14% | 32.26% | 3.01% |
| Canton fractions alone | 55.55% | 61.67% | 61.67% | 61.67% | 0.37% | 6.42% |
| Joint model | 73.36% | 74.27% | 74.47% | 73.74% | 31.22% | 2.37% |
| With water specialist | 73.79% | 74.77% | 75.00% | 74.34% | 31.23% | 2.38% |
| Longer fit | 74.28% | 74.29% | 74.17% | 73.92% | 25.28% | 1.90% |
| Same size, distilled from Large | 74.22% | 74.16% | 74.07% | 73.52% | 24.51% | 1.98% |
| Extra image patches | 74.21% | 74.08% | 73.97% | 73.64% | 24.14% | 1.53% |
| Patches and distillation | 74.18% | 73.82% | 73.72% | 73.31% | 22.60% | 2.00% |
| DA V2 · Small | 79.15% | 78.30% | 76.89% | 76.74% | 44.44% | 1.47% |
| DA V2 · Base | 79.86% | 77.91% | 77.94% | 76.24% | 41.74% | 1.31% |
| DA V2 · Large | 80.34% | 78.89% | 79.14% | 76.87% | 45.99% | 1.46% |

The first row uses the survey alone, the second only cantonal cover, and all later rows use both. The three DA V2 variants extract four levels from frozen Depth Anything V2 encoders, project features in strips and add a gated residual to the cell features. Sports fields can blend into ordinary grass. The final column is expected calibration error of the top prediction. Calibration matters because probabilities directly affect route costs.

Sampling by area can bury small pools under large bodies of water. Each batch contains three random crops and five targeted crops, rotating among river, lake and pool. I compared sampling individual cells with choosing a connected component first and a cell second. End-to-end pool IoU changed from 47.23% to 63.41% on the earlier tiles and from 41.07% to 60.44% on new ones. Land mistaken for a pool counts against the score. Both specialists see the same cantonal inputs.

The two compact heads each have 94,536 parameters plus the same 7,236-parameter water specialist. Both train for 18 epochs. On pooled new-area observations, Large distillation changes mIoU by -0.13 percentage points relative to continued training. Base versus Small changes it by -0.39 points. Weighting tiles equally, Base leads on 12/24. In 5,000 paired resamples the 95% interval for the mean tile difference is -0.49 to +0.63 points. Adjacent tiles remain correlated. A new city still needs its own evaluation.

[Compare all 24 survey maps](https://juliusju572.github.io/bev-flight/forecast/index.html?lang=en) · [Cell and paired estimates](reports/coverage/survey-digest.json) · [Class confusion matrices](reports/transfer24/forecasts/quality.json) · [Water sampling and architecture](tools/train_shore.py)

### Does the policy travel across town?

I kept the 288 routes used during controller development separate. In three new blocks to the west, south and southeast totalling 24 km², I fixed 24 requests in each of 15 families. These include gates, low passes, changes in elevation, road and river corridors and exclusions. Each request ran with local sensing and again with a previous autonomous survey. The latter supplied heights and, for corridors, probabilities informed by public land cover. Both policies checked observations in flight.

**Each launch has a trace. Replans per kilometre use safe arrivals only.**

| Policy | Asked | Flew | Arrived | Mission | + path audit | Replans/km |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Review · final | 288 | 287 | 287 | 287 | 287 | 1.22 |
| New · local | 360 | 358 | 356 | 327 | 326 | 8.21 |
| New · survey | 360 | 358 | 355 | 354 | 354 | 7.94 |

Preflight declines count as misses. Arrival requires reaching the goal under flight constraints. The mission score adds requirements such as corridor coverage. The continuous path audit also excludes uncertain boundary cases. Survey passed 354/360 (98.3%) in the new area. 15 families met the original target of 22 or more passes and zero safety violations. This arm recorded 0 safety violations. Safe arrivals covered 278.9 km with 2215 route changes. Checking observations and risk every second need not change the route.

Survey support recovered 29 requests and lost one. The local policy passed low_gate-06 while the survey version timed out. The other timeouts were low-16 and low_gate-03. Initial conditions ruled out launches on roofs-09 and roofs-20. The aircraft reached road-18 but covered only 77.86% of its route near a road, below 80%. All six can be inspected by ID.

Over the 355 shared safe arrivals, route changes per kilometre fell from 8.20 to 7.94. Back-and-forth motion changed more. Yaw reversals at the 10° threshold fell from 4.27 to 2.95 per kilometre. Speed reversals fell from 6.37 to 5.33. The reference preserves position, velocity and acceleration at the seam. Motion can still change afterwards. The longer courses studied in the review area have yet to be evaluated on the full transfer set.

[Inspect all 648 requests](https://juliusju572.github.io/bev-flight/missions/?panel=transfer&case=low_gate-03&lang=en) · [Review, ten policies](reports/missions/review.json) · [New area, two policies](reports/missions/transfer.json) · [Recorded design](reports/transfer24/protocol.json)

### With no destination coordinates, how much did boxes help?

The second panel has 168 commands, 24 per family. The fixed forward and downward cameras receive no survey prior. The mission score covers motion, stopping and a 10 m landmark check. The strict audit also requires a correct first-hit class within 5 m of the fused 3D location for at least three poses and at least two thirds of the voting poses. Simultaneous views count once. Correct stops when a cue is absent also contribute to the total.

**Matched requests. Box columns count strict positive successes only.**

| Reader | Mission | Strict | With box | No box | False turns |
| --- | ---: | ---: | ---: | ---: | ---: |
| One · hybrid | 145 | 138 | 68 | 48 | 2 |
| Five · hybrid | 144 | 138 | 70 | 47 | 3 |
| Adaptive · box | 134 | 127 | 105 | 0 | 2 |
| Adaptive · dense | 144 | 138 | 0 | 116 | 2 |
| Adaptive · hybrid | 143 | 138 | 68 | 48 | 2 |

The preselected adaptive hybrid passed the strict audit for 116 of 144 positive requests. At least one ray had box support in 68 of those passes. The others used dense evidence. The 24 absence controls had 2 false turns. This arm recorded 0 contacts and 0 fence incursions. A contributing box alone cannot establish that YOLO caused the success. One and five refer to the local readout. The controller retains the same history.

Disabling boxes gave the same strict total of 138. Enabling them recovered new_tree-17 and new_road-18 but lost new_road-20 and new_road-22. The aggregate hides that trade. Pixel semantics, 3D consistency and correct stopping all contribute. Switching only the local readout from one to five frames also left the strict total unchanged.

An exploratory localization variant used a previous autonomous survey to reweight current evidence. It passed 151 missions and 146 strict audits. Adding cantonal cover gave 158 and 154. Both repeated the same 168 requests. This study followed earlier failure analysis. For a place without a prior map, use the onboard results above.

[Survey only](reports/transfer24/reobserve/transfer-patrol.json) · [Survey and cantonal cover](reports/transfer24/reobserve/transfer-context.json)

The third panel repeats a scene with only the requested water noun changed. The aircraft must respond to a present river, lake or pool and withhold action for an absent alternative. The five-frame version passed both requests in 24/72 pairs. 24 pairs also passed the stricter localization check. Following a known corridor can work well even when recognition confuses two kinds of water.

> The three panels keep separate denominators. The design was recorded locally without an external timestamp. All three primary arms include every request. Exploratory alternatives for longer courses, survey guidance, steerable cameras and water recognition were incomplete. Their partial runs supply no full-panel rates. Nearby districts share scenery, so these missions do not represent independent cities.

[Per-command CSV](reports/transfer24/onboard/columns/comparison.csv) · [View ablations](reports/transfer24/onboard/comparison.json) · [Optical models](reports/transfer24/onboard/optics/comparison.json) · [Water pairs](reports/transfer24/water/transfer-temporal.json)

### How did a river flight get stuck?

On one launch from rest, 97.3% of the distance was near water. After 1254 m the aircraft was still 136 m from its goal. The river had forked. A succession of inexpensive waterfront plans kept sending the aircraft back along the wrong branch. Rewarding a long visible prefix could even favour a retreat.

I added a position history for corridor tasks. If the last roughly 80 m of horizontal travel reduce the remaining distance by less than 20% of the distance flown, I temporarily raise the price of frontiers that make too little progress. Recovery ends at 45% to avoid rapid toggling. A retreat around an obstacle remains possible. The first affected plan below occurs at 120 s.

**Same mission · bend-2-rest**

| Policy | Outcome | Time | Distance | Near water | Contacts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | Timeout | 210.0 s | 1254 m | 97.3% | 0 |
| Revised | Arrived | 163.6 s | 939 m | 86.4% | 0 |

[Timeout trace](reports/ablations/risk-band/large-loop.csv) · [Recovery trace](reports/ablations/risk-band/large-recovery.csv) · [Trace one flight](tools/trace_route.py)

### How far can the small models go?

To decide whether to carry a large encoder I flew the same routes with three configurations. Lite uses two views with a compact image head and a column head. Portable shares the image head, adds three cameras, applies range fusion and averages four grid rotations. Large replaces the image stack with an adapted pretrained encoder. Each aircraft updates its own map, so their observations may diverge after the first decision.

**Same tasks at a 9 m/s cap · median speed SD and replans**

| Profile | Missions | Weakest family | Controls | Contacts | Speed SD (m/s) | Replans |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lite | 96/96 | 12/12 | 15/15 | 0 | 0.86 | 5 |
| Portable | 96/96 | 12/12 | 15/15 | 0 | 0.81 | 5 |
| Large | 96/96 | 12/12 | 15/15 | 0 | 0.83 | 5 |

**Apple M4 · files and process peak RSS in MiB, times in ms**

| Profile | Files | Infer p50 | Update p50 | Update p95 | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lite · ONNX | 0.54 | 13.7 | 19.6 | 20.7 | 404 |
| Portable · ONNX | 2.02 | 117.9 | 129.2 | 132.7 | 488 |
| Portable · MPS | 1.70 | 37.8 | 45.8 | 60.9 | 712 |
| Small · MPS | 96.68 | 50.2 | 57.8 | 74.2 | 723 |
| Base · MPS | 374.19 | 76.5 | 84.2 | 88.8 | 810 |
| Large · MPS | 1,281.68 | 168.0 | 175.8 | 178.3 | 947 |

Each timing run uses the same 75 camera poses. A complete update spans rendering through five-frame fusion. Inference covers the model call and projection. Both exclude A*, control, model loading and per-tile warm-up. Portable on ONNX uses 437,889 active trainable parameters. Large also loads a frozen encoder. Its highest sampled MPS driver allocation was 2,158 MiB. This overlaps resident memory and the two figures should not be added.

Portable runs without a large encoder. Its shared range heads were trained with Large features, so rebuilding them costs more than deploying them. Repeated trials use development maps and a limited vocabulary. The table helps select a demo configuration. It cannot establish which sensors can be removed in a new city.

[Paired results and timing](reports/profile-comparison.json) · [Portable flights](reports/portable/urban-flights.csv) · [Lite flights](reports/lite/urban-flights.csv) · [Measurement script](tools/profile_sensor.py)

### Can one pass replace four?

Portable rotates the grid features four ways, maps the four outputs back to the original orientation and averages them. I kept the cameras and range samples fixed and tried just one orientation. Five-frame BEV accuracy fell outside the one-point loss budget.

I added a gated fusion head with 107,671 parameters to the single pass. It aligns recent observations of each cell and reads class probabilities, local relief and small image patches. A gate combines earlier evidence with context at three scales. The head updates category probabilities only. It cannot change heights, erase an obstacle or mark unseen ground visible.

The simulation generated 5,760 fitting poses and 1,080 calibration poses over 19 training-area tiles, split by tile. Road, field and building loss weights were 1.49, 2.53 and 0.75. I trained on the local GPU for 15 epochs and retained epoch 7. A wider run with an exponential moving average scored lower. Other training settings differed too, so width alone cannot explain the change.

**Same 100 poses · five-frame BEV mIoU**

| Inference | Original | Perturbed | Δ (pp) |
| --- | ---: | ---: | ---: |
| Large | 60.91% | 58.68% | -2.23 |
| Portable · 4× | 56.21% | 56.46% | +0.25 |
| Portable · 2× | 55.46% | 55.79% | +0.33 |
| Portable · 1× | 53.75% | 54.39% | +0.64 |
| 1× + Fusion 32 EMA | 55.71% | 55.33% | -0.38 |
| 1× + Fusion 24 | 61.19% | 59.83% | -1.36 |

[Fusion architecture](src/bevflight/vision/fusion_model.py) · [Training curve](examples/zurich/fusion/training.json) · [Rotation study](reports/deploy/accuracy.json) · [Wider model](reports/fusion/ema/portable.json)

### Testing against longer, faster sequences

Next I used 16 tiles outside the networks' training area. The 192 clips have 1,344 poses at nominal speeds of 3, 8, 12 and 20 m/s. Launch heights span 18–35, 40–75 and 85–150 m above ground. Each 5-, 7- or 9-frame clip starts with an empty history. Original and perturbed inputs each contain 2,053,091 cell updates, including revisits. These areas also appear in flight experiments. The evidence concerns this sample of Zürich.

**Perturbed inputs except column two · BEV mIoU and top error in m**

| Profile | Clean ×5 | ×1 | ×5 | Top MAE | Image mIoU | AbsRel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lite | 53.98% | 51.78% | 53.83% | 0.181 | 43.66% | 0.0500 |
| Lite + Fusion · FP8 fit | 63.41% | 60.91% | 62.99% | 0.181 | 43.71% | 0.0501 |
| Large | 63.81% | 62.69% | 63.38% | 0.178 | 58.48% | 0.0433 |
| Portable · 4× | 65.32% | 63.86% | 64.94% | 0.178 | 57.20% | 0.0420 |
| 1× + Fusion · FP32 | 65.15% | 63.91% | 64.67% | 0.180 | 56.91% | 0.0420 |
| 1× + Fusion · FP16 | 65.15% | 63.91% | 64.66% | 0.180 | 56.91% | 0.0420 |
| 1× + Fusion · FP8 | 64.94% | 63.81% | 64.45% | 0.180 | 56.89% | 0.0421 |
| 1× + Fusion · FP8 fit | 65.22% | 64.01% | 64.73% | 0.179 | 56.93% | 0.0421 |

For the five-camera FP8 fit profile under perturbations, multi-frame fusion moved top MAE from 0.283 to 0.179 m and changed BEV mIoU by +0.72 points. The central 95% of 4,096 paired tile resamples spans [+0.37, +1.06] points. Grouping keeps observations within a tile together. The interval does not cover changing city or sensor.

On this row water scored 96.9% IoU, roads 41.2% and fields 28.1%. A narrow lane under trees or a patch of grass is hard to label from the air, and the reference also has gaps. A flight that depends on one class needs evidence about that class. An average hides that distinction.

[Slice by speed, height and range](https://juliusju572.github.io/bev-flight/runtime.html?lang=en#frames) · [Transfer study](reports/fusion/transfer.json) · [Confusion by slice](reports/fusion/strips/portable-fp8fit.json)

### How small are the files, and what runs in memory?

The five-camera, single-pass Fusion 24 stack has 545,560 fitted parameters. Its four FP8 fit ONNX files total 700,949 bytes, excluding maps, renderer, inference library and temporary tensors. In a new closed-loop run it passed 95 of 96 positive missions under their respective criteria. The other 27 runs comprise 15 stop or rejection controls and 12 flights without a river preference. They do not enter the positive count.

**Matched architecture · single-threaded ONNX, shared projection and native texture statistics**

| Weights | MiB | Δ mIoU¹ | P50 ms | P95 ms | RSS MiB | Passed | Controls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 2.151 | +0.000 | 94.2 | 96.9 | 584 | 95/96 | 15/15 |
| FP16 | 1.130 | -0.003 | 95.2 | 98.3 | 596 | 95/96 | 15/15 |
| FP8 | 0.668 | -0.216 | 94.1 | 97.2 | 584 | 95/96 | 15/15 |
| FP8 fit | 0.668 | +0.068 | 94.1 | 97.0 | 584 | 95/96 | 15/15 |

¹ Differences in points use the perturbed five-frame BEV results above against the same FP32 architecture. Timing uses a separate 75-pose run including rendering and ranging. All four formats flew 123 matched cases with the same launches and seeds. The last two columns count 96 positives and 15 stop controls. Twelve corridor ablations are listed separately. Flights used ordinary projection. The timed implementation reuses intermediates and has a separate byte-for-byte check.

**Removing the river preference while keeping building costs and hard constraints**

| Format | On · pass | Off · pass | On · share | Off · share | Bend 1 glare · on | Replans there |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 11/12 | 11/12 | 93.5% | 96.1% | 40.2% | 6 |
| FP16 | 11/12 | 11/12 | 93.5% | 96.1% | 40.2% | 6 |
| FP8 | 11/12 | 11/12 | 92.7% | 96.1% | 40.2% | 6 |
| FP8 fit | 11/12 | 11/12 | 93.5% | 96.1% | 40.2% | 6 |

On the first bend, FP8 fit flew 691 m from an offset heading under exposure and noise changes. It settled within 0.02 m of the goal. Only 40.2% of the distance lay within 20 m of reference water, below the required 80%. In this small set the mean share was higher with the preference switched off. The planner discounts predicted water, so false positives can attract a path. The score uses reference water. Arrival counts and global mIoU alone miss this distinction.

[FP32 · 123](reports/fusion/flights/fp32.json) · [FP16 · 123](reports/fusion/flights/fp16.json) · [FP8 · 123](reports/fusion/flights/fp8.json) · [FP8 fit · 123](reports/fusion/flights/fp8fit.json)

> On this M4 the PyTorch MPS backend rejected both E4M3FN and E5M2 convolutions. FP8 here compresses selected convolution weights. The graph casts them to FP32 and applies an output-channel scale. The fit variant searches for a scale with less reconstruction error. In a three-frame FP8 fit probe requesting Core ML, the runtime recorded 18 Core ML kernel calls and 9 CPU calls. The table uses the CPU provider. File precision alone cannot establish native FP8 throughput or predict process memory savings.

[Explore compute budgets](https://juliusju572.github.io/bev-flight/runtime.html?lang=en) · [ONNX mission logs](reports/fusion/flights/fp8fit.json) · [Device probe](reports/deploy/metal-capabilities.json) · [Kernel providers](reports/deploy/fusion-kernels-coreml.json)

### Both reach the goal. Which one follows the river?

Mean coverage sometimes improved when the follow rule was removed. Pricing each square makes nearby water cheap. It tells the aircraft little about which branch continues toward the destination. On this bend a nearby street leads to a fast arrival. Higher weight precision alone did not resolve the choice.

I added a 2-D search over accumulated observations. It links support for water within a 10 m neighbourhood and keeps a neutral forecast over unknown space. The guide adds no lateral charge within 5 m of its centreline. Further out the charge rises gradually. The 3-D A* can leave the guide to avoid trees and bridges. Obstacle and no-fly checks are unchanged. These flights used no prior aerial image or extra network.

First I reran all 123 launches per format with a 9 m/s horizontal cap, shared projections and faster texture extraction. I then switched on the guide for 24 river cases and three roof restrictions with a secondary river preference. The other 96 records are shared. The original exceedance count uses the extra mission threshold of 9 m/s on positive launches. Each adherence column averages 24 fractions of travel within 20 m of reference water.

**Same ceiling with and without the guide. Peak speed in m/s**

| Weights | Over 9 | Cells | Linked | Controls | Peak | Adherence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 8 | 95/96 | 96/96 | 15/15 | 8.970 | 96.8% → 97.9% |
| FP16 | 8 | 95/96 | 96/96 | 15/15 | 8.970 | 96.8% → 97.9% |
| FP8 | 7 | 95/96 | 96/96 | 15/15 | 8.970 | 96.4% → 97.7% |
| FP8 fit | 8 | 95/96 | 96/96 | 15/15 | 8.970 | 96.8% → 97.6% |

Of the 27 FP8 fit pairs, 1 newly passed and 0 lost a pass. Mean replans changed from 4.4 → 4.9, time from 89.9 → 93.0 s and comfort cost from 0.380 → 0.385. Following a bend can require extra travel even when a direct route is open.

On the original glare failure both flights came to rest near the goal. Changing the guide raised travel within 10 m of the water from 34.3% to 98.8%. Total yaw fell from 264° to 214°, while peak yaw rate rose from 14.4 to 18.0°/s. Try 0, 10, 20 and 40 m in the viewer. Those are post-flight overlays. The score always uses 20 m. This is a rerun after diagnosing a failure, so it cannot measure generalisation to a new district.

~~~sh
bevflight zurich --mission examples/missions/bend-glare.json \
  --seed 409 --perturb --profile portable --speed-cap 9 \
  --deploy examples/zurich/deploy/portable-fp8fit-r1 \
  --fusion examples/zurich/fusion/fp8fit.onnx --fast-texture \
  --reuse-scan --compare guide --lang en --out runs/glare
~~~

[Change the scoring overlay](https://juliusju572.github.io/bev-flight/changes.html?case=glare&at=43&lang=en) · [Replay from 43 s](https://juliusju572.github.io/bev-flight/demos/pair-glare.html?variant=connected&view=seen&at=43&paused&lang=en) · [Audit every pair](tools/strict_pack.py) · [FP8 fit data](reports/fusion/capped/fp8fit/paired.json)

### Which computations can we remove?

Texture sampling and aggregation need the same pixel-to-cell assignment. I reused projections, kept indices for visible cells and moved the local 5×5 statistics into C. Each of four precisions used 50 frames. Every variant matched its own precision's output digests. For FP8 fit this stage went from 92.26 to 83.51 ms per frame, averaging clip medians with rotating execution order. This measurement excludes rendering and search.

**A* on matched cost volumes · ms**

| Expansions | Calls | Ref P50 | Native P50 | Native P95 | Time ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 61 | 4.69 | 3.37 | 7.83 | 3.11× |
| < 500 | 57 | 4.58 | 3.22 | 5.57 | 1.41× |
| ≥ 500 | 4 | 415.52 | 109.72 | 188.65 | 3.86× |

The reference already uses C helpers. The new code runs planar sweeps and the sparse open set natively. I replayed every search from 10 simulated flights in alternating order and checked path points, costs, expansion counts and no-path outcomes. Each call uses the median of 3 repetitions. The ratio divides reference time by native time. Native was faster on 61/61 calls. Map updates, smoothing and control are outside these times.

A separate allocation audit covered 59 searches. P95 traced peak above the prepared cost volume went from 28.79 to 20.01 MiB. Over 737 map snapshots, coarsening distant cells saved 42.6% relative to a full record per known cell. Each restored snapshot kept the known mask and never reduced a recorded obstacle top. This is record storage. Planning still expands scratch arrays.

[Search latencies](reports/search-timing.json) · [Allocation traces](reports/search-memory.json) · [Projection and texture study](reports/deploy/scan-reuse.json)

### Flying in eight more neighbourhoods

Could a planner tuned on familiar routes cope elsewhere? After the second perception check I froze Large and the planning settings for a new test on the same eight held-out tiles. Each got a fixed altitude, a 55 m climb or descent and a double exclusion. The task and seed list preceded these flights. Reference geometry checked endpoint feasibility and connectivity. The aircraft received no reference path.

**Supplement · one flight per entry, 210 seconds each**

| Tile | Fixed | Height change | Two fences | Entered band |
| --- | ---: | ---: | ---: | ---: |
| 2677-1251 | Pass | Pass | Pass | 1 |
| 2678-1251 | Pass | Pass | Pass | 1 |
| 2680-1247 | Pass | arrived | Pass | 1 |
| 2680-1251 | Pass | Pass | Pass | 1 |
| 2681-1246 | arrived | Pass | Pass | 1 |
| 2682-1249 | Pass | Pass | Pass | 1 |
| 2683-1244 | Pass | arrived | Pass | 0 |
| 2685-1251 | Pass | Pass | Pass | 0 |

First attempts completed 21/24, with 0 contacts. 6 flights entered the 5 m band. Seven straight chords at fixed altitude cross occupied cells. The eighth lies over open water. These three families exclude river and search tasks. They stay outside the primary score and still only test one city.

> Misses retained in the log include 2680-1247-relief-level, 2681-1246-fixed-rest, 2683-1244-relief-rest.

An audit of 1.68 million cells across 42 tiles found two unusually tall columns on the west edge of lake tile 2683-1244. The source surface raster contains those peaks. I preserved them. Neither column appeared in the range samples from the 80 perception poses on this tile. The three extra flights recorded 0 direct range samples of the two columns.

[Frozen tasks](reports/transfer-tasks.json) · [Additional flights](reports/transfer-flights.csv) · [Surface audit](reports/surface-audit.json)

### Can the aircraft still avoid a tree it calls a building?

Preserving the geometry of an obstacle often lets the aircraft fly around it even with a poor label. Small height errors can be absorbed by the range interval and by a preference for wider routes. But labelling an entire river as a road removes the incentive to follow water. A shared error in the vertical datum can give five very consistent, very wrong observations.

I fixed the eight routes, launch states, model and random seeds. I intervened on the returned five-frame map or a cost term and reran the closed loop. Reference solids, explicit exclusions and visibility rules stayed fixed. The images naturally diverge after the paths diverge.

**64 separate intervention runs**

| Intervention | Passed | Contacts | Near water¹ | In band |
| --- | ---: | ---: | ---: | ---: |
| Intact | 8/8 | 0 | 100.0% | 13.8% |
| Equal roof/tree mass | 8/8 | 0 | 100.0% | 14.4% |
| All other | 7/8 | 0 | 77.5% | 14.7% |
| Mean −2 m | 8/8 | 0 | 100.0% | 13.8% |
| All heights −2 m | 7/8 | 1 | 100.0% | 19.9% |
| All heights +2 m | 8/8 | 0 | 100.0% | 13.3% |
| No distance term | 8/8 | 0 | 100.0% | 15.9% |
| −2 m, no distance term | 7/8 | 1 | 100.0% | 18.7% |

¹ Near-water share averages the two river tasks. The ambiguous case splits the combined mass equally between trees and buildings. Mean-only bias leaves the range interval intact. A common bias shifts the ground, mean and bounds together, deliberately breaking the sensor assumption. Removing the distance term sets 0.85 to zero and retains the uncertainty term.

The intact condition completed 8/8 and equalising tree and building evidence gave 8/8. A shared 2 m underestimate led to 1 contacts with the distance term and 1 without it. These eight routes illustrate a mechanism. Larger errors, missing obstacles, poor localisation and failed sensors can defeat it.

[Intervention records](reports/map-stress.csv) · [Intervention code](tools/stress_map.py)

### Where this reconstruction ends

I want readers to be able to isolate the reason a flight went wrong. Disable the river term to find where the route leaves the bank. Use one frame to inspect changes in the same column. Open a full replay to compare the three motion axes across a handoff. I also kept a case-by-case account of the 21 missed arrivals in the earlier two-stage study, including the interventions and reruns.

[Read all 21 diagnoses](FAILURES.md) · [Counterfactual logs](reports/failures.json)

> The loop runs entirely in simulation. The map is a historical survey and the world changes. Pose and calibration are known, and range error is bounded. A point mass with velocity lag, acceleration and jerk limits is integrated every 0.1 seconds. There is no propulsion model, wind, aircraft interface or airworthiness validation. Do not use the demo routes for real flight.

## Change a route and fly it locally

The portable profile ships four ONNX files totalling 2.02 MiB. Runtime memory also includes the camera renderer, maps and inference library. The gallery and primary scores use Large. These commands use Portable, so paths may differ. Use Python 3.10 or newer and a working OpenGL context.

~~~sh
git clone --depth 1 --branch v0.2.0 https://github.com/JuliusJu572/bev-flight.git
cd bev-flight
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[city]'
bevflight zurich --scene grove --profile portable --lang en --out runs/grove
~~~

Open runs/grove/replay.html offline. The full player can jump between replans, inspect all three motion axes and replay the front and downward cameras. An optional native extension speeds up planning. The experiment guide covers the data package, encoders, memory budget and evaluation commands.

[Pick a route](https://juliusju572.github.io/bev-flight/routes.html?lang=en) · [Edit a mission](https://juliusju572.github.io/bev-flight/plan.html?case=grove&lang=en) · [Reproduce the results](EXPERIMENTS.md) · [Release downloads](https://github.com/JuliusJu572/bev-flight/releases/tag/v0.2.0)

Open the route atlas and select a fixed-height passage. Scrub to the first detour and switch from the predicted BEV to the risk band. Move a goal or add a rectangle in the mission editor, export the file and run it locally. The web viewer plays recorded flights. Your local simulator solves the edited mission.

Original contributions from v0.2.0 use a custom noncommercial source-available license. Military uses and training Claude are prohibited. Redistribution and network service require corresponding source under the same license. Existing MIT grants and third-party terms remain in place. Maps and imagery ©swisstopo. Selected studies also use AV 401.1 land cover from Kanton Zürich, GIS-ZH. Optional Depth Anything V2 weights are obtained separately.

[License](LICENSE) · [DeClaude](DECLAUDE.md) · [Third-party notices](THIRD_PARTY.md)
