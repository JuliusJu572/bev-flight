# 飞行包线与三档速度 · Flight envelope and speed study

[中文](#中文) · [English](#english) · [任务矩阵 / Trials](reports/speed-tasks.json) · [飞行记录 / Logs](reports/speed-study.csv)

## 中文

我想把“转得太急、速度老在变”换成能反复测量的问题。同一架虚拟飞行器沿路、沿河或在树林间定高穿行时使用同一组机体约束。任务可以改变巡航目标，不能让机体跳过限幅。这里没有遥控器接口、实机指令、飞控固件或经过认证的安全保证。

### 官方资料能回答什么

| 量 | DJI Air 3 公开值 | 如何使用 |
| --- | --- | --- |
| 最大水平速度 | 海平面、无风 21 m/s，欧盟地区 19 m/s | 高速研究取 20 m/s 目标，采用 21 m/s 参考上限。苏黎世只提供场景几何，不决定产品限速 |
| 最大上升、下降速度 | 各 10 m/s | 仿真进一步收紧到上升 3.5、下降 2.5 m/s |
| 最大俯仰角 | 35° | 高速工况用作推力倾角上限，属于保守建模选择 |
| 最大起飞海拔 | 6000 m | 检查图块高程基准加起点 Z。与离地高、任务高度带、当地空域规定分别处理 |
| 续航测试飞行速度 | 28.8 km/h | 折合 8 m/s，作为本项目的巡航目标。续航测试有特定环境和相机条件 |
| 普通挡、开启避障且满足视觉条件 | 12 m/s，最大姿态角 30° | 巡航和快速工况用作仿真上限 |
| 前、后、左右、上、下有效感知速度 | 15、14、14、6、6 m/s | 标注感知适用范围。前视探测范围为 0.5–200 m，前视测距范围为 0.5–18 m |
| 最大转向速度 | 手册支持按挡位调整 | 在引用的规格表和手册中没有找到统一的机身偏航上限。云台俯仰控制速度不适用于机身 |

速度、角度、起飞海拔与传感器条件见 [DJI Air 3 官方规格](https://www.dji.com/air-3/specs)。普通挡和运动挡见 [中文手册 v1.6 第 44 页](https://dl.djicdn.com/downloads/DJI_Air_3/UM/20240627/DJI_Air_3_User_Manual_v1.6_zh-cn.pdf#page=44)，转向参数见 [第 91 页](https://dl.djicdn.com/downloads/DJI_Air_3/UM/20240627/DJI_Air_3_User_Manual_v1.6_zh-cn.pdf#page=91)。

**高速任务只模拟带独立传感器的飞行器。** Air 3 运动挡关闭视觉避障。这里使用每秒一次的仿真观测，机头前 200 m、后 100 m、左右各 100 m。只有通过视线检验的静态列才会返回带误差界的模拟测距。公开资料中的 200 m 探测范围不能推出这样的测量能力。所有档位均使用本项目的观测模型。

### 转向和拼接怎样约束

| 工况 | 巡航目标 | 水平上限 | 等速水平转弯半径下界 | 对应航迹角速度上界 |
| --- | ---: | ---: | ---: | ---: |
| 巡航 | 8 m/s · 28.8 km/h | 12 m/s | 25.6 m | 17.90°/s |
| 快速 | 12 m/s · 43.2 km/h | 12 m/s | 57.6 m | 11.94°/s |
| 高速 | 20 m/s · 72 km/h | 21 m/s | 160 m | 7.16°/s |

取合加速度上限 2.5 m/s²，水平向心分量也不超过 2.5 m/s²。等速、平飞、无风时，`R ≥ v² / a_lat`，`|ω| ≤ a_lat / v`。表中数字按目标速度计算。爬升、制动或限制 jerk 时可用的横向加速度更小，因此急弯需要降速。机头偏航与速度向量的方向可以不同。仿真另限机头偏航速度 18°/s、偏航角加速度 24°/s²、合加加速度 3.5 m/s³。这些都是可检查的项目设定，未经实机标定。

1. A* 以水平位置、离散高度、进入航向、进入速度类型为状态。代价包括飞行时间、障碍接近程度、语义概率、转向和按前向、横向、垂向分解的速度误差、加速度与 jerk 代理。可爬升同时前进。定高时只保留一层。
2. 为候选轨迹分配速度之前先检查转弯曲率、上下行速度、终点制动和几何。延续仍然可用的前段，再用五次多项式匹配两端的位置、速度和加速度。平滑段重新检查扫过的空间以及连续导数界。若无法拼接，保留仍安全的旧轨迹或尝试受限刹停。受限刹停无法容纳时，仿真继续检查惯性运动，照实报告失败。
3. 跟踪器与轨迹分开计分。0.1 s 的仿真步内，对加速度变化和偏航速率变化限幅。即使指令突变，也需预留把当前加速度逐渐收回到零的速度余量。姿态由重力补偿后的加速度方向估算。模型忽略风、阻力、电机和电池动态。
4. `peak_switch_dp_m`、`peak_switch_dv_mps`、`peak_switch_da_mps2` 分别是参考轨迹在同一时刻的跳变量。`switch_velocity_step_mps` 与 `switch_yaw_step_deg` 测实际状态在换轨点前后各一步的最大变化。换轨点两侧的航迹方向统计只使用水平速度均不低于 1 m/s 的样本。C² 连续仍可能有非零 jerk、速度变化或大幅缓慢转弯。
5. 主试验保持原来的空间端点和干扰种子。速度研究另取 4 条沿路、4 条沿河、4 条定高航线，每条飞 3 档。关闭道路偏好的 12 条只作对照。走廊任务要求至少 80% 的实际航程距相应地物不超过 20 m。规划中的 10 m 低价带、评分的 20 m 和障碍旁 5 m 软代价带分别计算。任何实体接触仍判失败。

## English

The three regimes use the same simulated dynamics for road following, water following and altitude-locked flight. Each request sets a cruise **target**. Tight turns, stopping room, altitude changes and the terminal hover can all force a lower speed. No interface connects this simulation to a real aircraft.

### Reference and assumptions

DJI publishes 21 m/s horizontal speed at sea level without wind (19 m/s in EU regions), 10 m/s up and down, 35° max pitch, and a 6000 m takeoff elevation. The last value is compared with launch Z plus the tile datum. It says nothing about allowed height above terrain. The constant 28.8 km/h in the endurance test motivated the project's 8 m/s target. Forward detection spans 0.5–200 m while forward measurement spans 0.5–18 m. Effective sensing speeds are up to 15 m/s forward, 14 m/s backward and sideways, and 6 m/s vertically. [DJI Air 3 specifications](https://www.dji.com/air-3/specs)

With obstacle avoidance enabled and suitable vision conditions, Normal mode is limited to 12 m/s and 30° attitude. **Sport mode disables visual obstacle avoidance.** The gain and expo settings allow the turn speed to vary. The cited material gives no single body yaw rate applicable everywhere. A camera gimbal specification cannot supply it. [DJI Air 3 User Manual v1.6](https://dl.djicdn.com/downloads/DJI_Air_3/UM/20240627/DJI_Air_3_User_Manual_v1.6_EN.pdf)

All runs use a separate simulated sensor at 1 Hz. Its heading-aligned window extends 200 m ahead, 100 m behind and 100 m on each side. Visible static columns return bounded synthetic range samples. This is a strong assumption even at low speed. The high-speed experiment uses the global 21 m/s envelope with that hypothetical sensor. The Zürich mesh supplies test geometry only.

| Profile | Target | Horizontal cap | Minimum steady radius at target | Maximum steady course rate at target |
| --- | ---: | ---: | ---: | ---: |
| Cruise | 8 m/s · 28.8 km/h | 12 m/s | 25.6 m | 17.90°/s |
| Rapid | 12 m/s · 43.2 km/h | 12 m/s | 57.6 m | 11.94°/s |
| High | 20 m/s · 72 km/h | 21 m/s | 160 m | 7.16°/s |

The simulator limits ascent to 3.5 m/s, descent to 2.5 m/s, acceleration magnitude to 2.5 m/s², jerk to 3.5 m/s³, yaw rate to 18°/s and yaw acceleration to 24°/s². These are project choices. The inclination bound is 30° for cruise and rapid and 35° for high speed. Thrust direction is estimated from acceleration plus gravity. Wind, drag, motors and battery dynamics are omitted.

For steady level motion, `R ≥ v² / a_lat` and `|ω| ≤ a_lat / v`. The table allocates the entire acceleration budget to the turn. Climbing and braking leave less for turning. Course is the direction of the horizontal velocity vector. Body yaw can differ.

### What the tests check

- A* charges a time and comfort proxy for discrete moves, with forward, left and up components. The trajectory generator uses curvature and braking bounds. A checked prefix and a quintic bridge carry position, velocity and acceleration into the next plan. Swept geometry and continuous derivative bounds are checked again. A rejected switch can retain a valid reference or initiate a checked stop. If that fails, the simulated vehicle still moves while decelerating.
- The plant reserves speed headroom to ramp acceleration down at the specified jerk. At each 0.1 s integration step the response is measured separately from the reference. `peak_switch_dp_m`, `peak_switch_dv_mps` and `peak_switch_da_mps2` compare reference values at the same instant. `switch_velocity_step_mps` and `switch_yaw_step_deg` measure the largest actual step on either side of a switch. Course changes exclude adjacent samples below 1 m/s. C² continuity alone does not establish low jerk or gentle turns.
- The speed study holds each of four road, four water and four fixed-height routes constant across all three targets. Twelve further runs disable only the road preference. They are controls. A corridor pass requires 80% of distance within 20 m of that semantic footprint. The planner's 10 m preferred strip and 5 m soft obstacle band serve different purposes. Any contact fails.

### 复现 · Reproduce

```sh
python tools/speed_study.py --manifest runs/speed-tasks.json
python tools/speed_study.py --profile lite --cache runs/lite-speed --out runs/lite-speed.csv
python tools/speed_study.py --profile large --device mps --memory-gib 3 \
  --encoder runs/base/large.safetensors --cache runs/large-speed \
  --out runs/large-speed.csv --web runs/gallery
python tools/speed_study.py --check --out reports/speed-study.csv
python -m pytest -q tests/test_airframe.py tests/test_continuity.py tests/test_topology.py
```

[Vehicle model](src/bevflight/airframe.py) · [Tracking](src/bevflight/tracking.py) · [Trajectory handoff](src/bevflight/stitch.py) · [Signal definitions](src/bevflight/heading.py) · [Data and third-party terms](DATA.md)
