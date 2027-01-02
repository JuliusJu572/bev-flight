"""Short bilingual prompts for the article, map explorer and route editor.

The numbers and paths come from logs. These captions tell the reader what to
look for and avoid drawing a conclusion from a single attractive flight.
"""

from bevflight.gallery import FAMILIES, FAMILY
from bevflight.gallery import GALLERY as ROUTES

GROUPS = {
    "bend": ("弯道跟河", "River bends"),
    "road": ("沿路飞行", "Road corridors"),
    "fixed": ("定高穿行", "Fixed altitude"),
    "roofs": ("屋顶禁飞", "Roof bans"),
    "corridor": ("水面走廊", "Water corridors"),
    "closures": ("矩形禁区", "Geofences"),
    "relief": ("大幅升降", "Climbs & descents"),
    "mixed": ("组合任务", "Mixed rules"),
    "patrol": ("多点巡检", "Patrols"),
    "search": ("视觉搜索", "Visual search"),
    "comfort": ("巡航对照", "Cruise"),
    "handoff": ("轨迹拼接", "Plan changes"),
    "sensor": ("多帧建图", "Fusion"),
    "refusal": ("拒绝与未发现", "Negative controls"),
}

# Each row contains a key, a Chinese and an English title, then its two prompts.
COPY = """
bend|弯曲支流|The fork|直线会切过街区。切换对照，观察去掉沿河偏好后航迹在哪里离开支流。|The straight chord cuts through the district. Switch off the water preference and look for the point where the path leaves the branch.
fork|逆向入弯|Upstream turn|从另一端进入支流。留意飞机转向时，前方的观测窗口也在跟着转动。|Approach the branch from the other side. Watch the front of the sensing window turn with the aircraft.
linden|沿河向东北|Northeast arm|终点在东北侧，河道先往北弯。对照航迹和直线能看出偏好的作用。|The destination lies to the northeast, but the river bends north first. Compare the track with the direct line.
meander|南侧长弯|Southern bend|从图块南端进入弯道。观察航线在建筑密集处怎样保留转向空间。|Enter the bend from the southern edge. Look for turning space where buildings crowd the banks.
bendwest|西行长弯|Westbound arc|从宽阔水面飞向细支流。观察收窄处的重规划和减速。|Fly from wide water toward a narrow branch. Watch for new plans and braking as the channel narrows.
bows|纵贯河谷|Through the valley|长距离连续弯道会暴露短规划段频繁减速的问题。可以结合速度曲线阅读。|A long winding route exposes repeated braking on short plans. Follow the speed trace as well as the aircraft.
boulevard|市区长街|Long city avenue|起终点连线会穿过街区。对照两条航迹，查看道路概率能否引导转弯。|The direct line cuts through blocks. Compare both tracks to see where road probability guides a turn.
arc|山脚弧线|A curving approach|起点靠近图块边缘。观察道路偏好怎样在路口与当前航向共同影响选择。|The route starts near the map edge. At a junction, compare road preference and the cost of changing heading.
avenue|南向干道|Southbound arterial|沿老城路网向南。查看连续观测能否补上被树冠遮住的一小段路。|Head south through the old town. Check how repeated views support a road obscured by tree cover.
embankment|河边道路|Riverside streets|河流和道路都可见，给出的偏好只有沿路和避开建筑。|Both water and roads are visible. Only roads and building stand-off enter the soft preferences.
diagonal|跨区斜行|Across the district|向东南斜穿多个路口。注意高速目标下，前方的减速距离也会变长。|Cross junctions toward the southeast. Watch how much room a high speed target leaves for braking.
boulevardeast|贯通长路|A long eastbound run|长直道有机会接近目标速度。留意接近终点时从何处开始减速。|A long straight gives the controller time to approach its target. Look for the start of the final deceleration.
grove|树冠与场馆|Canopy gap|高度锁定在图块基准上方 25 米。树冠或屋顶太高时，只能向两侧绕行。|Altitude is fixed at 25 m above the tile datum. The aircraft can only turn around tall crowns and roofs.
field|运动场低空|Low over pitches|固定高度穿过开阔地，和场馆密集区比较重规划次数及速度。|Cross open ground at one level and compare replans and speed with the dense stadium district.
ring|绕行场馆|Around the stands|直线穿过场馆外围。看看飞机是在 5 米风险带内通过，还是选择远一点的通道。|The direct line cuts across the stands. Watch for a close pass inside the 5 m band or a wider detour.
spine|街区斜穿|Across the blocks|斜穿建筑密集带，飞机没有向上绕开的自由度。|Cross a built-up strip diagonally with no option to escape by climbing.
lakeside|林缘通道|Forest edge|直线擦过高树。选择预测视图，跟踪新出现的高格怎样改变航向。|The chord grazes tall trees. In the predicted view, watch new high columns change the heading.
terrace|窄街折返|Narrow streets|从场馆西南侧出发。注意狭窄路段和开阔路段的速度差别。|Start southwest of the venue. Compare speed in narrow passages with speed in the open.
campus|场馆禁飞|Stadium roofs|屋顶范围是预先发布的硬禁区。即使飞机能爬到屋顶以上，也必须绕行。|Published roof footprints are hard exclusions. Climbing above an individual roof cannot remove the ban.
passage|街区对角线|Diagonal crossing|出发点和终点分处建筑群两侧。观察如何寻找连通的空隙。|The endpoints straddle a block of buildings. Trace the connected gaps between restricted footprints.
lanes|老城巷道|Old town lanes|在老城区穿行，区分地图给出的禁飞边界与模型估计的障碍高度。|Through the old town, distinguish mapped roof bans from estimated obstacle heights.
junction|跨河街区|Cross-bank route|跨河后还要绕过密集的屋顶。切换代价图查看硬限制的边界。|The flight still faces a dense roof mask after crossing the river. Use the cost view to inspect its edges.
slalom|街巷穿梭|City slalom|多次穿越楼间通道。留意转弯处跟踪轨迹与规划线的距离。|Follow a series of openings between buildings. Check the gap between the reference and flown lines at turns.
gallery|河畔楼群|Riverside roofs|沿河两侧都有建筑限制。观察航迹怎样离开水面进入街区。|Restricted roofs line both sides. Watch the transition from open water to the street grid.
river|利马特河|Along the Limmat|在同一起点比较有无任务偏好，再点开格子查看水面概率如何积累。|Compare mission preferences on and off, then inspect how the water probability builds in a cell.
canal|河道与禁区|Closed channel|河面有一块硬禁区。沿河偏好再强也不能穿越它。|A hard exclusion occupies part of the channel. The water preference cannot override it.
inlet|沿河向西|West along the river|一边沿水面飞，一边降低一个高度层。观察水面边缘的概率变化。|Drop one altitude level while following the river west. Watch the probabilities along the bank.
oldtown|老城河段|Through the old town|从老城北侧出发，沿河向南。试着在俯视图中辨认横跨河道的结构。|Follow the river south through the old town. Look for structures spanning the water in the overhead view.
quay|北段水岸|Northern quay|河道较宽时，最低代价的位置也可能偏离河道中心线。|In a broad reach, the lowest-cost point can sit away from the centreline.
shallows|南区水道|Southern channel|从南侧窄水道进入开阔区，看看五米栅格能留下多少水面信息。|Enter open ground along the southern channel. Inspect how much of the narrow waterway survives a five-metre grid.
closures|三片禁区|Three closures|三片交错的矩形限制决定绕行方向。拖动视角看航迹与边界的关系。|Three staggered rectangles shape the detour. Orbit to compare the flown path with their edges.
zigzag|横向错位|Offset pair|两块高度错开的禁区挡在东西方向上，不能从上方穿越。|Two staggered exclusions interrupt an eastbound crossing. Their restrictions apply at every altitude.
chicane|跨河折线|Across the Sihl|从南往北穿过两块横向禁区之间的空隙。|Approach a pair of wide, staggered closures from the south and watch the change of direction.
blocks|斜向封控|Diagonal blocks|两片禁区外还有建筑软代价。对比代价颜色和实际避让边界。|Building costs extend beyond two hard rectangles. Compare the cost colours with the actual flight boundary.
gates|双道闸口|Two gates|运动场一侧设置两道封控区，即使地形开阔也需要改变方向。|Two restrictions beside the pitches force a turn even over open terrain.
offset|三段绕行|Three detours|矩形禁区与起伏地势叠加。换成下视图看看最后一次修正发生在哪。|Restrictions overlap changing terrain. Switch to the nadir view to locate the final course correction.
relief|高岸下降|Off the high bank|起终点相差 55 米。留意允许下降速度怎样影响水平路径。|The endpoints differ by 55 m. Watch how the permitted descent rate affects the horizontal route.
downhill|山坡到球场|Down to the pitches|从较高地形下降到运动场附近，比较相对图块高度和离地高度。|Descend from higher terrain to the pitches and compare tile-relative altitude with height above ground.
summit|向坡地爬升|Uphill crossing|向西穿过起伏地形。爬升和前飞可以同时发生。|Head west over rising ground. Climbing and forward motion can happen together.
highbank|北岸爬升|Up the north bank|河岸上升较快。看看飞机在哪一段开始为后面的高地爬升。|The bank rises quickly. Look for where the aircraft begins climbing for higher ground ahead.
westhill|跨城上坡|Across rising streets|高差叠加密集街区。跟踪爬升速率与转向之间的关系。|A large height change coincides with dense streets. Compare climb rate with changes of heading.
descent|越城下沉|Long descent|从高处飞向河面附近，观察什么时候开始连续下降。|From high ground toward the river, find the start of the sustained descent.
estuary|河道与屋顶|Water and roofs|沿河是软偏好，屋顶禁飞是硬约束。即使水面识别不准，已发布的禁区仍然有效。|Water is a preference and roofs are a hard rule. Uncertain water labels cannot cancel published exclusions.
island|密集河岸|Dense waterfront|同时遵守屋顶禁飞、矩形禁区和沿河偏好，注意哪里最容易出现短距离重规划。|Combine roofs, a rectangular closure and a water preference. Look for places prone to short plans.
dock|码头绕行|Quayside turn|一小块禁区压在水面边缘，河岸屋顶也不能穿越。|A small fence clips the water and roof overflight is prohibited along the bank.
bank|支流入弯|Branch entrance|绕开封控区后还要贴近支流。水面概率下降时，看看路径如何变化。|Rejoin a narrow branch after avoiding a closure. Watch what happens when water confidence drops.
weave|屋顶与树冠|Roofs and crowns|屋顶与矩形区域禁止飞越。树冠和建筑周围的额外代价留给规划器权衡。|Roofs and a rectangle are off limits. Additional costs near crowns and buildings guide the remaining choices.
survey|受限巡检|Patrol with fences|按顺序访问检查点，还要避开建筑投影和临时禁区。|Visit checkpoints in order while respecting both footprint bans and a temporary closure.
patrol|场馆巡检|Venue inspection|按次序停稳再转向下一个检查点。留意目标标记切换的时机。|Settle at each checkpoint before the next one becomes active. Watch when the goal marker moves.
sweep|四段巡查|Four legs|三处中间检查点和一个终点。每个点都要通过到达与低速检查。|Three intermediate checks and a final stop. Each requires both proximity and low speed.
northloop|北岸巡查|Northern circuit|沿不同高度的航点巡查，比较正常制动和临近检查点的主动减速。|Visit points at different heights. Compare mid-flight braking with planned slowdowns near checkpoints.
switchback|折线巡检|Switchbacks|航点来回折返。观察完成悬停后怎样转向新的航段。|The requested legs double back. Watch the turn onto a new leg after each hover.
twobanks|两岸巡检|Both banks|在河道两侧依次访问检查点，航点之间允许自行选择高度。|Visit checkpoints on both sides of the river, leaving altitude choices between them to the planner.
rounds|河谷巡查|Valley inspection|跨越多片建筑区域。数一数任务换点和局部重规划各发生了几次。|Cross several blocks. Count checkpoint changes separately from local replans.
zurich|寻找红土球场|Clay court search|只给搜索航段。下视图找到一组平行红土球场后，用测距反投影并跨帧确认。|Only a survey leg is given. Parallel clay courts in the nadir image yield a range-based estimate, confirmed over multiple frames.
stadium|寻找环形场馆|Stadium search|草坪还不够。下视图还要看到包围内场的红色跑道才会申请改道。|Green turf alone is insufficient. The downward view must also show a red track surrounding the infield.
comfort|沿河巡航|Steady cruise|比较稳定巡航与关闭舒适优化的航迹。结合速度波动与全程用时阅读。|Compare steady cruise with comfort optimisation off. Inspect speed variation together with total time.
pace|带禁区巡航|Cruise past a fence|同一块禁区前，两种速度策略如何减速、转向再加速。|Compare braking, turning and acceleration under two speed policies near the same exclusion.
cruise|八米每秒|Eight metres per second|巡航参考为每秒 8 米。过弯和停车仍要遵守加速度与加加速度上限。|The cruise target is 8 m/s. Turns and stops still respect acceleration and jerk limits.
crossing|穿越与拼接|Changing plans|切换平滑与原始方案，查看重规划瞬间位置、速度和加速度的接缝。|Switch between stitched and raw plans. Inspect position, velocity and acceleration at each change.
handover|绕行时换线|Mid-detour switch|禁区前改变路径时，观察旧轨迹怎样接上新的参考线。|As the path changes near a closure, inspect how the previous trajectory joins a new reference.
join|转弯接续|Turn transition|从东南飞往西北。留意参考线切换和飞机实际响应之间的差异。|Travel northwest. Distinguish the switch in the reference from the aircraft’s actual response.
skyline|五帧与单帧|Five frames vs one|切换单帧与五帧。点一个可见格子，查看类别概率、高度和观测帧数。|Compare one and five frames. Inspect a visible cell for class probabilities, height and observation count.
facades|街区遮挡|Facade occlusion|狭窄街区里多个视角看见的屋面不同。关注新发现的高格和原先的估计。|Roofs appear from different angles in a dense district. Compare newly visible high cells with the earlier estimate.
forest|树线与草地|Treeline and turf|一条航线同时接近林地和开阔场地。比较两种地图在交界处的类别变化。|The route approaches trees and open ground. Compare class changes around the boundary in the two maps.
negative|没有红土球场|No clay courts|搜索区内没有指定目标。走完搜索航段仍未确认时，应如实结束搜索。|No matching target is present. A completed survey without confirmation should end without a lock.
missing|水面不是球场|A river search|沿老城河道搜索红土球场，检验无目标时会不会误报。|Search the old town river for clay courts and check for a false lock in an empty sector.
empty|没有环形跑道|No running track|沿河检查体育场线索。只有绿色区域并不足以确认场馆。|Check for a stadium along the river. Green patches alone should not confirm a venue.
courtyard|封闭院落|Sealed courtyard|屋顶禁飞把终点围住。检查规划器是否在出发处拒绝一条不连通的航线。|Roof exclusions surround the goal. Check whether the planner rejects a disconnected request at launch.
"""


def labels():
    out = {}
    for line in COPY.strip().splitlines():
        name, cn, en, note, text = line.split("|")
        if name in out:
            raise ValueError(f"duplicate title {name}")
        out[name] = dict(group=FAMILY[name], title=(cn, en), note=(note, text))
    if set(out) != set(ROUTES) or tuple(FAMILIES) != tuple(GROUPS):
        raise ValueError("incomplete gallery translations")
    return {k: out[k] for k in ROUTES}
