"""One moving start, both measured trajectories and the maneuvering reserve."""

from __future__ import annotations

from .evidence import load
from .layout import Article


def brake(a: Article):
    t = a.t
    log = load("extended/control/departure")
    old, new = log["original"], log["braked"]
    if old["status"] != "zone_violation" or new["zone_ticks"] or new["status"] != "arrived":
        raise ValueError("different departure")
    q = log["screen"]
    near = new["samples"][new["closest_sample"]]
    last = old["samples"][-1]
    a.h3(t("速度指令归零后，为什么还会越界？", "Why a zero command still crossed a fence"))
    a.p(
        t(
            f"有一条屋顶禁飞任务，飞机以 2 m/s 起步，机体边缘离禁飞区只有 1.50 m。规划器对跟踪误差多留了 18 cm，连第一段制动曲线也放不下。没有规划可跟时，控制器请求零速度。速度滞后与加加速度限制仍在，飞机继续滑行。第 {last[0]:.1f} 秒，机体边缘越过禁飞线 {-last[4] * 100:.2f} cm。没有碰到房顶，任务仍然失败。",
            f"On one roof-exclusion route the aircraft started at 2 m/s, with just 1.50 m between its edge and the fence. The planner reserved an extra 18 cm for tracking error and could not fit a first braking curve. It requested zero velocity. With lag and bounded jerk the aircraft kept moving, crossing the fence by {-last[4] * 100:.2f} cm at {last[0]:.1f} s. The roof remained untouched. The flight still failed.",
        )
    )
    a.links(
        (
            t("拖动前三秒", "Scrub the first three seconds"),
            "web/braking.html?at=1.6&lang=" + a.lang,
        ),
        (t("10 Hz 记录", "10 Hz record"), "reports/extended/control/departure.json"),
        (t("备用制动算法", "Brake screen"), "src/bevflight/vision/launch_guard.py"),
    )
    a.p(
        t(
            f"补充复飞时，我让飞机先抵消冲向禁飞线的速度，再收回沿边界滑行的分量。机体水平包络始终是半边长 1 m 的方形。程序把同一套跟踪器和动力学往前推演 {q['steps']} 步，逐段核对扫过的面积。这次制动多留 {q['pad_m'] * 100:.0f} cm，预演最大跟踪误差 {q['peak_error_m'] * 1000:.2f} mm。实际仿真中最接近边界的一帧还有 {near[4] * 100:.2f} cm。第 3 秒恢复常规预留，{new['duration']:.1f} 秒到达。",
            f"For a supplemental flight I removed velocity toward the line first, then slowed the remaining sideways motion. The aircraft kept its 1 m half-width square footprint. I ran the same tracker and plant forward for {q['steps']} steps and checked every swept segment. This stop reserved an extra {q['pad_m'] * 100:.0f} cm. Predicted peak tracking error was {q['peak_error_m'] * 1000:.2f} mm. The closest recorded sample was {near[4] * 100:.2f} cm outside the fence. The regular reserve resumed at 3 s. Arrival took {new['duration']:.1f} s.",
        )
    )
    a.p(
        t(
            "原始越界照常算失败。这个例子量的是水平禁飞边界，和按障碍距离定价的 5 m 可通行带分开处理。相机已标定，位置已知，模拟器没有侧风。厘米数字只对这一次数值试验有意义。",
            "The original violation stays in the failure count. The horizontal exclusion and the traversable 5 m proximity band serve separate purposes. These centimetres describe one numerical replay with known pose, calibrated cameras and no crosswind.",
        ),
        "footnote",
    )
