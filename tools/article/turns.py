"""Worked camera and controller examples, derived from rechecked logs."""

from __future__ import annotations

from .evidence import load
from .layout import Article


def turns(a: Article):
    t = a.t
    cases = load("paired/decisions")
    rows = cases["rows"]
    ex = rows["new_absent-01"]
    bad = ex["arms"]["compact-pair"]
    guard = ex["arms"]["adaptive-hybrid"]
    lake = rows["new_water-01"]
    assisted = lake["arms"]["reobserve-context"]
    free = lake["arms"]["adaptive-hybrid"]
    flight = rows["new_four_turns-03"]["arms"]["adaptive-hybrid"]
    if (
        ex["visibility"]["in_search"] != [0, 0]
        or bad["classes"] != [5] * 3
        or ex["decisions"].get("false_turn") != 14
        or guard["rays"]
        or assisted["boxed"]
        or lake["visibility"]["boxes"] != [0, 0]
        or lake["decisions"]["pass"] != 1
        or flight["boxed"]
        or free["status"] != "unconfirmed"
    ):
        raise ValueError("update the turn examples")
    a.h3(t("三条射线都算对了，为什么还会转错？", "A good position for the wrong landmark"))
    a.p(
        t(
            f"飞机向西北飞，指令是看到水就右转 180 米，再左转 150 米。前视第 16 秒的像素 (357, 337) 落在一块画了白线的运动场上。YOLO 把它圈进了 swimming pool 框，置信度只有 0.020。图像与 BEV 在前几秒已经积累了足够的误判，弱框补上了这条规则要求的检测支持。用基础版回算，那个位置在机头前 {bad['body'][0]:.2f} m、右 {bad['body'][1]:.2f} m、下 {bad['body'][2]:.2f} m。",
            f"The aircraft was flying northwest. The instruction called for a 180 m right turn at water, then 150 m to the left. At 16 s the forward pixel (357, 337) lay on a sports pitch with white lines. A swimming pool box scored just 0.020. The image and BEV predictions already favoured water. This weak box supplied the additional detector support the policy required. The compact model put the point {bad['body'][0]:.2f} m ahead, {bad['body'][1]:.2f} m right and {bad['body'][2]:.2f} m below the aircraft.",
        )
    )
    a.table(
        t(
            "同一误转的三次观测，离线复算",
            "Three observations behind one false turn, checked after landing",
        ),
        t(
            ["前视时刻", "参考地类", "单射线误差", "融合点到参考交点"],
            ["Forward view", "Reference", "Ray error", "Fix to reference hit"],
        ),
        [
            [f"{s} s", t("运动场", "Sports pitch"), f"{e:.2f} m", f"{g:.2f} m"]
            for s, e, g in zip((13, 14, 16), bad["errors"], bad["offsets"], strict=True)
        ],
    )
    a.p(
        t(
            f"这里有两份不同的答案。几何上，三个像素分别反投影到参考表面附近。语义上，搜索范围里压根没有水。该场景的 22 种配置有 14 种误转，自适应融合检查了 {guard['frames']} 对图像后停止。格子的高度或类别略有偏差时，绕障代价可以提供余量。要根据地标决定下一步动作，一次稳定的误认却可能直接改变任务。",
            f"Each pixel landed near the reference surface. The requested class was absent from the search region. Fourteen of the 22 policies turned anyway. Adaptive fusion stopped after {guard['frames']} image pairs. A spatial cost field can absorb some height or label noise when avoiding obstacles. A consistent class error can change the mission when the label itself triggers an action.",
        )
    )
    v = lake["visibility"]["in_search"]
    a.p(
        t(
            f"第二次找水正好相反。完整搜索录像里，前视和下视在搜索范围内分别留下 {v[0]} 和 {v[1]} 个水体采样点。两路检测器都没给出水体框。只有同时参考先前巡测预测和公开地类覆盖比例的实验分支在第 {assisted['at']} 秒得到三个机位的支持并完成动作。这一例归到地图辅助。仅用本次机载感知的自适应版本漏检。",
            f"On a different launch, the reference scan contained {v[0]} forward and {v[1]} down-view water samples inside the search volume. Neither view returned a water box. Only the experimental branch using an earlier survey and public land-cover fractions confirmed water from three poses at {assisted['at']} s and completed the legs. That run counts as map-assisted. Onboard adaptive fusion missed this cue.",
        )
    )
    a.p(
        t(
            f"还可以打开四次转向的例子。第 {flight['at']} 秒，{flight['poses']} 个机位的 {flight['rays']} 条射线确认建筑，随后依次向右、左、右、右转。确认位置用于触发指令，飞机不会飞向这面墙。七个例子按机制挑选，同次起飞下的策略对照共用场景，不能相加当作独立任务。",
            f"Try the four-turn case. At {flight['at']} s, {flight['rays']} rays across {flight['poses']} poses identified a building. The aircraft then turned right, left, right and right. Its fix triggered that sequence without steering into the wall. These seven examples illustrate mechanisms. Several policies on one launch still count as one route.",
        )
    )
    a.links(
        (t("误转的第 16 秒", "False turn at 16 s"), f"web/decisions/?lang={a.lang}"),
        (t("漏掉的水面", "Missed water"), f"web/decisions/?case=new_water-01&lang={a.lang}"),
        (
            t("一次确认，四次转向", "One cue, four turns"),
            f"web/decisions/?case=new_four_turns-03&lang={a.lang}",
        ),
        (t("复算全部射线", "Recompute all rays"), "tools/check_decisions.py"),
        (t("对照记录", "Audit records"), "reports/paired/decisions.json"),
    )


def release(a: Article):
    t = a.t
    doc = load("extended/control/renewals")
    comparisons = doc["comparison"]
    left, right = (comparisons[k] for k in ("local", "repair"))
    ledger = doc["ledger"]
    if not (
        left["within_10m"] == right["within_10m"] == [1.0, 1.0]
        and right["replans"] == 0
        and ledger["releases"] == right["observations"]
    ):
        raise ValueError("renewal example changed")
    a.h3(
        t("沿河观察 91 次，要换几次路线？", "A bend with 91 observations. How many route changes?")
    )
    a.p(
        t(
            "我把长线和接下来允许飞的那一段分开。我用先前的自动巡测预测和苏黎世州公开地类的覆盖比例，给 A* 一条沿河的走向。控制器每秒只检查前面的一小段，还要检查沿这段速度和加速度能不能平顺停住。下一秒观测支持原路线，就沿用同一条曲线。如果风险或偏差变大，局部三维搜索接管，并从上一段已放行的状态接续。",
            "An earlier automated survey and public land-cover fractions from the canton inform the long A* course. Every second the controller checks a short prefix and a complete braking manoeuvre from its end state. When the new observation supports the same course, the aircraft keeps following the same curve. Risk or drift can hand control to local 3-D search, which splices into the last released motion.",
        )
    )
    a.table(
        t(
            "相同起点、速度、初始朝向和曝光扰动，巡航目标 8 m/s",
            "Same launch, velocity, initial attitude and exposure perturbation at 8 m/s cruise",
        ),
        t(
            [
                "方式",
                "途中重规划",
                "航程",
                "巡航速度标准差",
                "峰值 jerk",
                "航向反转 ≥10°",
                "舒适度代价 RMS",
            ],
            [
                "Method",
                "Replans",
                "Distance",
                "Cruise SD",
                "Peak jerk",
                "Yaw reversals ≥10°",
                "Comfort cost RMS",
            ],
        ),
        [
            [
                name,
                row["replans"],
                f"{row['distance_m']:.1f} m",
                f"{row['cruise_std_mps']:.3f} m/s",
                f"{row['peak_jerk_mps3']:.2f} m/s³",
                row["yaw_reversals_10deg"],
                f"{row['comfort_rms']:.3f}",
            ]
            for name, row in (
                (t("本次观测", "Local"), left),
                (t("巡测与公开地类 + 本次检查", "Survey, land cover + live checks"), right),
            )
        ],
    )
    a.p(
        t(
            f"两次飞行都落在河道及其 10 m 范围内。第二次途中没有替换路线，也没有省掉计算。上层搜索取出 {ledger['heading_pops']:,} 个带航向的节点，另有 {ledger['relaxed_pops']:,} 次简化搜索出队。{ledger['releases']} 次检查中，有 {ledger['brakes']} 次给出可停车的后备曲线，最后 {ledger['terminal']} 次覆盖终点。回放里的红线画的是后备停车轨迹。实际飞行并没有反复制动。",
            f"Both paths stayed within the river footprint and its 10 m band. The second run kept the course throughout. The initial search still popped {ledger['heading_pops']:,} heading states and {ledger['relaxed_pops']:,} entries on a relaxed graph. Of {ledger['releases']} checks, {ledger['brakes']} supplied a fallback stop. The final {ledger['terminal']} included the destination. Red traces are braking alternatives. The aircraft didn’t execute a stop on every observation.",
        )
    )
    a.p(
        t(
            f"这趟的速度更平稳，代价是多飞 {right['distance_m'] - left['distance_m']:.1f} m，航向多反转一次。此前的巡测只在第二组使用，也有采集成本。只看重规划次数会把这几件事都漏掉。",
            f"Speed varied less, at the cost of {right['distance_m'] - left['distance_m']:.1f} extra metres and one additional yaw reversal. Only the second run had an earlier survey, which has an acquisition cost of its own. Replan counts alone hide those trade-offs.",
        )
    )
    a.links(
        (
            t("看蓝色放行段与红色停车段", "See the released prefix and fallback stop"),
            f"web/courses/bend.html?lang={a.lang}&view=seen&at=24&paused",
        ),
        (t("逐次放行日志", "Release ledger"), "reports/extended/control/bend/permissions.json"),
        (t("连续线段复核", "Continuous-path checks"), "reports/extended/control/renewals.json"),
    )


def recovery(a: Article):
    t = a.t
    doc = load("extended/control/recovery")
    rows = doc["rows"]
    history = load("extended/control/gap/renewal")["orders"][0]
    original = load("extended/control/gap/narrow")["orders"][0]
    changed = history["detour"]
    ledger = doc["displayed"]["elastic"]["ledger"]
    alerts = [r for r in history["alerts"] if r["decision"] != "priced"]
    if (
        [r["decision"] for r in alerts] != ["recheck"] * 3 + ["cleared"]
        or original["fallback"] != [28.0, "new risk"]
        or any(not r["safe"] or r["checks"]["geofence_touches"] for r in rows.values())
        or doc["task"]["task"]["band"] != [100, 100]
        or {c["reference_class"] for c in doc["conflicts"]} != {"TREE"}
    ):
        raise ValueError("fixed-level example changed")
    a.h3(t("树冠比航线高，飞行高度又锁住了", "Treetops in the way, with no room to climb"))
    a.p(
        t(
            f"我在第二批街区发现了这条失败航线。高度锁在局部坐标的 100 m。前方直线距离不远，但第一次巡测建议的 {history['length']:.0f} m 走向，连同机身宽度会扫过 {changed['conflicts']} 个已经测到的高格。落地后才核对地类，它们都标成了树木。即使叫不出名字，测到顶高就能帮助选路。原来的局部 A* 反复尝试回到这条走向上，所以我先改了远端建议。",
            f"This failure turned up on the second set of districts. The requested height was fixed at 100 m in the local frame. The first {history['length']:.0f} m suggestion crossed {changed['conflicts']} measured high columns once the aircraft footprint was included. A check after flight found that all five were labelled as trees. Their measured height was useful even without a name. Local A* kept trying to rejoin this course. I went back to how the distant course was chosen.",
        )
    )
    a.p(
        t(
            f"我保留原先的障碍接近代价。遇到走不通的建议时，先在已测区域中找一条能通过的折线。沿对角线走时，机身两侧也要放得下。这次找到一条 {changed['length']:.0f} m 的折线。它提供方向，真正能飞多远仍由本次观测决定。给每个弯道的控制点划出可移动的范围，再一起优化曲率，就不容易在平滑时切进树冠。",
            f"I kept the original proximity cost. When a suggestion crossed a measured obstruction, I searched for a connected alternative, checking both neighbours of diagonal steps. This produced a {changed['length']:.0f} m polyline. Current observations still governed every motion. Bounding each knot on the free side of nearby columns let the curve bend without cutting as many corners.",
        )
    )
    names = {
        "local": t("只有局部观测", "Local only"),
        "survey": t("加巡测走向", "Survey hint"),
        "passage": t("尝试整段曲线", "Continuous course"),
        "repair": t("修复走向，交给局部 A*", "Repaired hint + A*"),
        "narrow": t("缩小平滑跨度", "Tighter fit"),
        "geodesic": t("再估计剩余绕行", "Reprice remaining route"),
        "renewal": t("远处风险复看", "Recheck distant risk"),
        "elastic": t("再约束弯道形状", "Constrain the bend"),
    }
    a.table(
        t(
            "同一任务的八次开发回放。超时行的航程只统计到停止评测",
            "Eight development replays of one request. Distances stop at the time limit",
        ),
        t(
            ["方法", "结果", "用时", "航程", "重规划", "航向累计变化", "巡航速度标准差"],
            ["Method", "Result", "Time", "Distance", "Replans", "Total yaw", "Cruise SD"],
        ),
        [
            [
                name,
                t("到达", "Arrived") if r["status"] == "arrived" else t("超时", "Timeout"),
                f"{r['time_s']:.1f} s",
                f"{r['distance_m']:.0f} m",
                r["replans"],
                f"{r['yaw_travel_deg']:.0f}°",
                f"{r['cruise_std_mps']:.2f} m/s",
            ]
            for key, name in names.items()
            for r in [rows[key]]
        ],
    )
    a.p(
        t(
            f"缩小跨度和改算剩余路程都没能救回这趟。第 28 秒，沿曲线前方约 {alerts[0]['alert_m']:.0f} m 出现风险，两次都直接切换到局部搜索。在下一版中，只有当风险还远、当前放行段及其完整的后备停车曲线都通过检查时，才允许多看三次。第 31 秒风险消失。如果警报持续、逼近或刹不住，就要交回局部规划。最后一行优化了弯道，它没有经历这次远处警报。",
            f"Both the tighter fit and the change to the remaining-distance estimate timed out. At 28 s each handed control back to local search for a risk about {alerts[0]['alert_m']:.0f} m ahead along the curve. In the next version I allowed up to three rechecks while the alert was distant and the entire short motion and fallback stop were clear. The alert cleared at 31 s. A persistent or approaching risk, or an unverified brake, ends that permission. The last row used a different bend and never raised this particular alert.",
        )
    )
    a.p(
        t(
            f"最后一趟中途换线 0 次，仍做了 {ledger['releases']} 次放行检查。八次飞行共复核 {sum(r['checks']['ticks'] for r in rows.values()):,} 个控制时刻及其间的线段，未发现碰撞或越过禁飞边界。这条样本参与了设计，只算一个开发案例。",
            f"The final run kept its course through {ledger['releases']} permission checks. Across all eight runs, the audit checked {sum(r['checks']['ticks'] for r in rows.values()):,} control samples and the segments between them. It found no collision or geofence crossing. This launch informed the design and counts as one development case.",
        )
    )
    a.links(
        (
            t("对照两条飞到终点的路线", "Replay two arrivals"),
            f"web/courses/recovery.html?lang={a.lang}&view=seen&at=28&paused",
        ),
        (t("八份飞行记录与核验", "Logs and audit"), "reports/extended/control/recovery.json"),
        (t("复核程序", "Recompute the checks"), "tools/detour_evidence.py"),
    )


def blind_bend(a: Article):
    t = a.t
    data = load("extended/control/occlusion")
    timing = data["clock"]
    rows = data["rows"]
    old = rows["elastic"]
    final = rows["sightline"]
    if not (
        old["status"] == "timeout"
        and final["status"] == "arrived"
        and timing["jump"] == [0.0, 0.0, 0.0]
        and final["replans"] == 1
        and final["cruise_share"] == 0
        and all(v["safe"] and not v["checks"]["geofence_touches"] for v in rows.values())
    ):
        raise ValueError("blind-bend demonstration changed")
    a.h3(t("先把弯看清，再决定飞多快", "How much of the bend can I see?"))
    a.p(
        t(
            f"这条航线的高度锁在 110 m，另有一块禁飞区。目标速度 20 m/s。原来的平滑曲线在第 14 秒就交给局部搜索，直到 {old['time_s']:.0f} 秒耗尽预算。单独给这条线加调速也超时了。刚才那次是已知树冠挡路，这次有几格在上次巡测时没有看清。先找一条有观测支持的连通走向，再让当前的前视、下视和测距决定能放行多远。",
            f"This assignment fixes height at 110 m, excludes a rectangle and requests 20 m/s. The original smooth course handed off to local search at 14 s and timed out at {old['time_s']:.0f} s. Retiming that route alone also failed. In the previous example the survey had seen the treetops. Here the earlier patrol had missed some cells. I first looked for a connected suggestion with measurements, then let the live cameras and range checks decide how far to go.",
        )
    )
    a.p(
        t(
            f"第 {timing['t']:.0f} 秒的速度是 {timing['entry_speed']:.2f} m/s。沿曲线再走约 {timing['unseen_m']:.2f} m 就不能确认能否通过。此刻的触发距离是 {timing['trigger_m']:.2f} m。这个估算给下一次观测、加速度渐变和制动各留了一段路。它只决定何时试着慢下来。真正放行前，仍要逐段检查已知空间和完整停车曲线。",
            f"At {timing['t']:.0f} s the aircraft was moving at {timing['entry_speed']:.2f} m/s. The next unverified interval began about {timing['unseen_m']:.2f} m along the curve, within the {timing['trigger_m']:.2f} m trigger. The estimate allows travel for the next observation, a change in acceleration and braking. It only tells the controller when to try slowing down. A release still requires a swept check of the entire short motion and stopping alternative.",
        )
    )
    a.p(
        t(
            f"我让沿原曲线推进的时间倍率用 {timing['ramp_s']:.0f} 秒平滑降到 {timing['rate']:.0%}，短时保持，然后渐变回原速。后半程的计划时刻往后移了 {timing['delay_s']:.1f} 秒。把原曲线按这个规律重新采样，可以复算接下来 {timing['samples']} 个点的位置、速度和加速度。倍率是相对原计划的进度，原曲线本来就有快慢。",
            f"Over {timing['ramp_s']:.0f} s the reference clock dropped smoothly to {timing['rate']:.0%} of its previous rate. After a brief hold, it eased back. The later plan shifted by {timing['delay_s']:.1f} s. The same time change reconstructed the next {timing['samples']} position, velocity and acceleration samples. The percentage describes progression along a reference whose speed already varies.",
        )
    )
    selected = {
        "elastic": t("原曲线", "Earlier curve"),
        "lead_original": t("只加调速", "Retiming alone"),
        "cautious": t("改找有观测支持的路线", "Seek measured course"),
        "cover": t("再计入邻近高格", "Price high neighbours"),
        "wait": t("等到不能续飞再减速", "Wait until blocked"),
        "lead": t("提前两期，先试 40%", "Two periods, try 40%"),
        "pace60": t("提前两期，先试 60%", "Two periods, try 60%"),
        "sightline": t("提前一期，先试 60%", "One period, try 60%"),
    }
    a.table(
        t(
            "同一出发条件的调试过程。调速也计一次重规划",
            "Development replays from the same launch. Clock changes count as replans",
        ),
        t(
            ["策略", "结果", "航程", "用时", "重规划", "速度反转", "峰值加加速度"],
            ["Policy", "Result", "Distance", "Time", "Replans", "Speed reversals", "Peak jerk"],
        ),
        [
            [
                label,
                t("到达", "Arrived") if r["status"] == "arrived" else t("超时", "Timeout"),
                f"{r['distance_m']:.0f} m",
                f"{r['time_s']:.1f} s",
                r["replans"],
                r["speed_reversals"],
                f"{r['peak_jerk_mps3']:.2f} m/s³",
            ]
            for k, label in selected.items()
            for r in [rows[k]]
        ],
    )
    a.p(
        t(
            f"最后一趟最高只有 {final['horizontal_peak_mps']:.2f} m/s，巡航段速度标准差仍有 {final['cruise_std_mps']:.2f} m/s。它以一次调速飞完了任务，达到目标巡航区间的时间占比是 0%。所以这个例子能说明在视野不足时如何保持走向，不能用来声称已经稳定飞到了 20 m/s。参数是在看到这次失败后选的，另列整批重跑结果。",
            f"This run peaked at {final['horizontal_peak_mps']:.2f} m/s and had a cruise speed SD of {final['cruise_std_mps']:.2f} m/s. It finished with one retiming and spent 0% of the evaluated cruise window in the target band. This illustrates how to preserve course at a blind bend. It provides no evidence of sustained 20 m/s cruising. The parameters were selected after seeing this failure. The broader repeats are reported separately.",
        )
    )
    a.links(
        (
            t("从第 46 秒看一次减速", "Watch the adjustment at 46 s"),
            f"web/courses/sight.html?lang={a.lang}&view=seen&at=46.8&paused",
        ),
        (
            t("复算时钟与全部飞行记录", "Clock check and logs"),
            "reports/extended/control/occlusion.json",
        ),
        (t("重飞开发版本", "Repeat the prototypes"), "tools/repeat_courses.py"),
    )


def connection(a: Article):
    t = a.t
    q = load("extended/control/road-link")
    before, after = (q["rows"][name] for name in ("passage", "link"))
    if (
        before["pass_mission"]
        or not after["pass_mission"]
        or any(r["status"] != "arrived" or r["replans"] or not r["safe"] for r in (before, after))
    ):
        raise ValueError("road example changed")
    a.h3(t("道路在图上断了，飞机该从哪里穿过去", "What if the road disappears from the map?"))
    a.p(
        t(
            "在苏黎世东边这条路上，两个版本都能绕过楼群，到终点停稳。先看前视画面，树冠把街面盖住了。再看下视图，同一条街在楼下时断时续。要是我只认分类第一名，街道可能变成一串孤岛。沿河也会遇到相同的问题。",
            "Both aircraft came to a stop at the destination in eastern Zürich. In the front view, tree crowns hide the pavement. Look straight down and the same street appears in pieces. A map of the winning class can turn a continuous street into islands. The same problem occurs on riverbanks.",
        )
    )
    a.p(
        t(
            "先让原方案把走向相同的短缺口连起来。另算一条备选时，我还会看之前巡测的类别概率，巡测使用了州级地类比例。在 10 m 偏好带内取附近最强的道路证据 p。这里按 5 m 格心取样，圆形邻域再补半格。备选路线的附加价格是 72 exp(−6p)。当 p 从 0.2 增至 0.5 再到 0.8，价格约为 21.69、3.58 和 0.59。树冠造成的模糊地带也能有折扣。高度、机体和禁飞区仍按原规则检查。",
            "The initial route can bridge short, aligned gaps. For a second option I also examine probabilities from a previous survey informed by cantonal land cover. I take the strongest measured road probability p in the 10 m preference band, sampling cell centres with a half-cell allowance. The additional route price is 72 exp(−6p). At p of 0.2, 0.5 and 0.8 it costs about 21.69, 3.58 and 0.59. A patch partly hidden by trees can still be worth considering. The same height, airframe and exclusion checks apply.",
        )
    )
    decision = q["decision"]
    a.p(
        t(
            f"只有原路线的平均证据偏弱时，才值得再算一条。沿两条曲线把 exp(−6p) 乘以每段长度并累加。我要求这个总量下降，预测用时和航程各最多增加 5%。这次只从 {decision['before'][0]:.2f} 降到 {decision['after'][0]:.2f} 个等效米。这个差别很小。真正有说服力的是对照飞完后的独立测量。",
            f"I request a second course only for weak average support. I sum exp(−6p) times each segment length and require this integral to decrease. Predicted duration and length can each increase by at most 5%. The estimate fell only from {decision['before'][0]:.2f} to {decision['after'][0]:.2f} equivalent metres here. The useful comparison comes from the independent measurements after flight.",
        )
    )
    a.table(
        t("同一条指令，两条实际航迹", "One instruction, two flown paths"),
        t(["量", "原方案", "走廊复核"], ["Measurement", "Original", "Second course"]),
        [
            [label, *[fn(r) for r in (before, after)]]
            for label, fn in (
                (t("航程", "Distance"), lambda r: f"{r['distance_m']:.1f} m"),
                (t("用时", "Elapsed"), lambda r: f"{r['time_s']:.1f} s"),
                (
                    t("距道路 10 m 内", "Within 10 m of road"),
                    lambda r: f"{r['within_10m_corridor']:.2%}",
                ),
                (
                    t("距道路 20 m 内，逐段", "Within 20 m, continuous"),
                    lambda r: f"{sum(r['checks']['lateral_interval']) / 2:.2%}",
                ),
                (
                    t("距道路 20 m 以外", "More than 20 m away"),
                    lambda r: f"{sum(r['outside_m']) / 2:.1f} m",
                ),
                (
                    t("最高水平速度", "Peak horizontal speed"),
                    lambda r: f"{r['horizontal_peak_mps']:.2f} m/s",
                ),
                (
                    t("航向反转 / 速度反转", "Heading / speed reversals"),
                    lambda r: f"{r['yaw_reversals_10deg']} / {r['speed_reversals']}",
                ),
                (t("峰值加加速度", "Peak jerk"), lambda r: f"{r['peak_jerk_mps3']:.2f} m/s³"),
                (
                    t("放行次数 / 中途重规划", "Releases / replans"),
                    lambda r: f"{r['permission']['releases']} / {r['replans']}",
                ),
            )
        ],
    )
    a.p(
        t(
            "10 m 决定偏好。预先确定的验收要求是至少 80% 航程在 20 m 范围内。复核版刚刚过线，速度反转和加加速度却增加了，也没跑到请求的 20 m/s。这个例子参与了价格选择，不能当成对新街区的预测。两次飞行都持续检查能否通过，发现更近的路也没有中途来回换线。",
            "The 10 m band defines a preference. The original evaluation requires at least 80% of the path within 20 m. The second route barely passed. Speed reversals and peak jerk rose, and neither run reached the requested 20 m/s. I used this example to choose the price, so it is a development case. Both runs continuously checked the path and kept their course.",
        )
    )
    a.links(
        (
            t("切换两条路", "Compare the two paths"),
            f"web/courses/road.html?lang={a.lang}&view=seen&at=24&paused",
        ),
        (t("逐段测量", "Measurements"), "reports/extended/control/road-link.json"),
        (t("复核程序", "Recompute"), "tools/road_evidence.py"),
    )


def trees(a: Article):
    t = a.t
    q = load("extended/control/barrier")
    rows = q["rows"]
    bad = rows["elastic"]
    point = bad["closest"]
    close = point["line_blocked_by"]
    if (
        set(x["category"] for x in close) != {"tree"}
        or point["grid_reference_m"] != point["grid_survey_m"]
        or bad["status"] != "timeout"
        or rows["connected"]["status"] != "arrived"
        or not all(r["safe"] for r in rows.values())
    ):
        raise ValueError("different level return")
    a.h3(t("快到终点时，为什么反而越飞越远", "How can getting closer send a flight farther away?"))
    a.p(
        t(
            f"这次固定在局部坐标系的 25 m 高度，不能爬升。前一种平滑策略在第 {point['t']:.1f} 秒离目标最近，直线距离 {point['direct_m']:.1f} m。把这条线和地块逐一相交，会碰到 {len(close)} 个超出飞行高度的树冠格，最高 {max(z['top_m'] for z in close):.1f} m。按 5 m 格心绕过去，要走约 {point['grid_reference_m']:.1f} m。用先前巡测值和事后核验图算出的格心距离在这里相同。这个估算没有转弯、制动和机体宽度，实际飞行还要单独检查。",
            f"Height is locked at 25 m in the local frame. The earlier smooth controller came closest at {point['t']:.1f} s, just {point['direct_m']:.1f} m in a straight line. That line touches {len(close)} treetop cells above flight height, reaching {max(z['top_m'] for z in close):.1f} m. A path between 5 m cell centres takes about {point['grid_reference_m']:.1f} m. The earlier survey and the post-flight reference agree on the grid distance here. It ignores turns, braking and vehicle width. Execution needs separate checks.",
        )
    )
    a.p(
        t(
            f"飞机在弯道两侧都可能贴近旧航线。按最近点计进度，有时会奖励走向死角的动作。现在，定高绕障交回局部规划时，我从终点反向算一次通行距离，给剩余路程变长的动作加价。只在触发局部搜索时计算。本例查询 {q['queries']} 次，{q['priced']} 次得到有限估计，算不通的那次仍用原来的价格。两条航迹前 {q['first_position_change_s']:.1f} 秒位置相同。",
            f"On opposite sides of a bend, the aircraft can be near the old line in both places. Paying for progress by nearest point sometimes favours entering a dead end. After a level detour hands off to local search, I price the remaining distance from a reverse search starting at the goal. A move that increases the remaining distance costs more. This ran only at planning events. It returned a finite estimate {q['priced']} times in {q['queries']} queries. The original price handled the disconnected case. The two positions first differed at {q['first_position_change_s']:.1f} s.",
        )
    )
    methods = {
        "passage": t("巡测基线", "Survey baseline"),
        "detour": t("连通绕障", "Connected proposal"),
        "elastic": t("约束平滑", "Constrained curve"),
        "fixed": t("加低速视距调速", "Enable lower-speed retiming"),
        "tail": t("调速并改剩余距离", "Retiming and reverse search"),
        "connected": t("只改剩余距离", "Reverse search alone"),
    }
    a.table(
        t("同一高度，同一排树", "One height, one row of trees"),
        t(
            ["方案", "结果", "航程", "耗时", "重规划", "速度反转"],
            ["Method", "Outcome", "Distance", "Time", "Replans", "Speed reversals"],
        ),
        [
            [
                label,
                t("到达", "Arrived") if r["status"] == "arrived" else t("超时", "Timeout"),
                f"{r['distance_m']:.0f} m",
                f"{r['time_s']:.1f} s",
                r["replans"],
                r["speed_reversals"],
            ]
            for name, label in methods.items()
            for r in [rows[name]]
        ],
    )
    a.p(
        t(
            "在这条开发航线上，早先的绕障方案就能到达。平滑可改善某些弯道，也可能把飞机带到局部搜索更难接管的地方。把调速开关放宽到所有定高任务反而绕远了，所以我保留原来的速度触发条件。公开记录还保留了选定方案的原型，正式重跑的全部状态和原型相同，只算一次。",
            "The early detour had already finished this development flight. A smoother curve can leave the local planner in a worse position. Extending the speed adjustment to every level task lengthened this route, so I kept the earlier speed trigger. The log includes the winning prototype too. The formal repeat matched all of its states and counts once.",
        )
    )
    a.links(
        (
            t("从第 45 秒切换两条航迹", "Compare both runs at 45 s"),
            f"web/courses/barrier.html?lang={a.lang}&at=45&view=seen&paused",
        ),
        (
            t("七份记录与树冠高度", "Logs and tree heights"),
            "reports/extended/control/barrier.json",
        ),
        (t("独立距离核验", "Independent distance check"), "tools/barrier_evidence.py"),
    )
