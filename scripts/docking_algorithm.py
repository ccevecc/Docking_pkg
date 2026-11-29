#!/usr/bin/env python3
"""纯 Python 对接控制核心：静止二维码目标的直线插入对接。

不依赖 ROS，方便单元测试和离线仿真。状态机：

    WAITING_FOR_TARGET -> APPROACH -> ALIGN -> INSERT -> DOCKED
    （path_mode='quintic' 时走：WAITING -> SPLINE -> INSERT -> DOCKED，
      样条不可行则先 BACK_UP 拉开）

- APPROACH：远距离向目标轴线收敛，接近时减速。
- ALIGN：默认 rolling（持续低速前进）同时消除横向与航向误差；
  难情况（航向偏差过大）可在进入直线之前原地回正方向。
- BACK_UP：离 dock 太近但横向偏差仍过大时，先后退拉开距离再重新接近。
- SPLINE：quintic 模式下每周期从当前位姿重算 5 次样条平滑接入轴线，再接直线。
- LINE_TRACK：移动目标直线轨道——自车已在线上，一边走一边继续观察目标、在线微调
  这条线的方向（还没锁），逼近到目标后方。
- INSERT：锁定 dock/直线后沿固定轴线直线压入（omega=0）；静止目标减速停车，
  移动目标按「目标速度 + 余量」匀速跟进直到贴合目标后方。
- DOCKED：静止目标 v=0；移动目标保持队形（匹配目标速度，维持在期望中心距后方）。

静止目标行为保持不变；当 LineEstimator 判定目标正在走直线（is_straight 且沿线
散布足够、方向方差够小）时切换到直线跟踪，样条尾段方向 = 估计直线 θ̂。
"""

import math
from collections import deque
from dataclasses import dataclass

try:
    from line_estimator import LineEstimator, LineEstimatorParams
except ImportError:  # 离线测试用 importlib 加载时脚本目录不在 sys.path 上
    import importlib.util
    import os as _os
    _le_path = _os.path.join(
        _os.path.dirname(_os.path.abspath(__file__)), "line_estimator.py")
    _le_spec = importlib.util.spec_from_file_location("line_estimator", _le_path)
    _le_mod = importlib.util.module_from_spec(_le_spec)
    _le_spec.loader.exec_module(_le_mod)
    LineEstimator = _le_mod.LineEstimator
    LineEstimatorParams = _le_mod.LineEstimatorParams


# 状态常量
WAITING = 'WAITING_FOR_TARGET'
TRACKING = 'TRACKING'
APPROACH = 'APPROACH'
ALIGN = 'ALIGN'
BACK_UP = 'BACK_UP'
SPLINE = 'SPLINE'
LINE_TRACK = 'LINE_TRACK'
INSERT = 'INSERT'
DOCKED = 'DOCKED'


def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def clamp(value, low, high):
    return max(low, min(high, value))


def quintic_coeffs(p0, v0, p1, v1):
    """5 阶 Hermite 插值：起点 p0/切线 v0，终点 p1/切线 v1，两端曲率（二阶导）=0。

    返回 (a0..a5)，满足 p(u)=a0+a1u+...+a5u^5，u∈[0,1]。
    """
    d = p1 - p0 - v0
    e = v1 - v0
    return (p0, v0, 0.0, 10.0 * d - 4.0 * e, 7.0 * e - 15.0 * d, 6.0 * d - 3.0 * e)


def quintic_point(coeffs, u):
    """返回 (pos, vel, acc)：5 阶多项式在 u 处的值、一阶导、二阶导。"""
    a0, a1, a2, a3, a4, a5 = coeffs
    pos = a0 + u * (a1 + u * (a2 + u * (a3 + u * (a4 + u * a5))))
    vel = a1 + u * (2.0 * a2 + u * (3.0 * a3 + u * (4.0 * a4 + u * 5.0 * a5)))
    acc = 2.0 * a2 + u * (6.0 * a3 + u * (12.0 * a4 + u * 20.0 * a5))
    return pos, vel, acc


@dataclass
class Pose2D:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0


@dataclass
class PathSample:
    """轨迹采样点：位置、累计弧长、切线航向、曲率。"""
    x: float = 0.0
    y: float = 0.0
    s: float = 0.0
    yaw: float = 0.0
    kappa: float = 0.0


@dataclass
class DockingParams:
    # 几何：dock 位姿 = 目标中心 - desired_center_distance * axis
    desired_center_distance: float = 0.52
    standoff_offset: float = 0.50

    # 速度 / 加速度限制
    max_accel: float = 0.60
    max_decel: float = 0.80
    max_angular: float = 0.60
    max_angular_accel: float = 2.0

    # 控制增益
    heading_gain: float = 1.20
    yaw_rate_gain: float = 0.30

    # APPROACH
    approach_speed: float = 0.50
    align_entry_distance: float = 1.00
    lookahead_min: float = 0.32
    lookahead_max: float = 0.65

    # ALIGN（rolling 为主，难情况原地回正）
    align_roll_speed: float = 0.15
    align_lookahead: float = 0.12
    # INSERT（匀速直线）入口距离：距 dock 该距离内且对准就锁 dock 进直线压入。
    insert_distance: float = 0.55
    # 倒车恢复阈值：距 dock 小于该距离且横向偏差仍过大 -> 后退拉开再重来。
    backup_min_distance: float = 0.55
    align_heading_tolerance: float = 0.02
    align_yaw_rate_tolerance: float = 0.04
    align_rolling_hold_cycles: int = 4
    align_handoff_drift_tolerance: float = 0.008
    align_inplace_heading_threshold: float = 0.50

    # BACK_UP（近距离横向偏差过大时，先后退拉开距离再重新接近）
    backup_speed: float = 0.20
    # 倒车目标距离必须大于 SPLINE->ALIGN 交棒距离（standoff+align_entry+spline_handoff），
    # 否则一进 SPLINE 就交棒、滚动规划被空跳过去。
    backup_target_distance: float = 2.80
    backup_lateral_trigger: float = 0.05
    # 开局可行性：每米横向偏差需要多少米直线距离来收敛（经验值）。
    backup_converge_factor: float = 2.0
    # 倒车时航向没对齐到该阈值前先原地转向，避免边倒边甩。
    backup_heading_gate: float = 0.6

    # 路径模式："pure_pursuit"（默认，实时反馈）或 "quintic"（每周期重算 5 次样条接入轴线）
    path_mode: str = 'pure_pursuit'
    # quintic 样条：切线缩放、最小可行车速、最大曲率(1/m)、
    # 曲率限速安全系数、采样数、结束前减速余量。
    spline_tangent_scale: float = 1.0
    spline_min_speed: float = 0.12
    spline_max_curvature: float = 5.0
    spline_curvature_margin: float = 1.15
    spline_sample_count: int = 200
    spline_end_margin: float = 0.02
    # 距接入点该距离内就交棒给 ALIGN，避免纯追踪在样条末端切角/退化成急弯。
    spline_handoff_distance: float = 0.5
    # 倒车退出前航向要对齐到该阈值，否则带着大航向偏差进样条会退化成急弯。
    # _backup_control 是朝倒车目标点直线倒退，稳定航向会与轴线差 ~0.3 rad，
    # 阈值需留出余量，否则会卡在临界值、错过 SPLINE 交棒。
    spline_backup_heading_tolerance: float = 0.45

    # 滚动规划 / 轨迹拼接（path_mode='quintic' 时生效）
    planning_period: float = 0.10        # 规划周期（s），实车 100ms 滚动
    planning_delay: float = 0.02         # 定位->规划延迟（s），用于起点外推
    stitch_enabled: bool = True          # 是否启用上一帧轨迹投影拼接（False 回滚）
    max_pose_jump: float = 0.08          # 起点位置跳变阈值（m），超过则上一帧作废
    max_yaw_jump: float = 0.15           # 起点航向跳变阈值（rad）
    # 预留：拼接点 C2 曲率过渡段弧长（当前纯追踪控制仅需 C1 即可保证 omega 连续）
    stitch_blend_arc_length: float = 0.20

    # 平滑
    ego_yaw_rate_filter_alpha: float = 0.25   # ego 横摆角速度一阶低通（越大越平滑）
    output_omega_filter_alpha: float = 0.35   # 输出 omega 一阶低通（越大越平滑）
    lookahead_filter_alpha: float = 0.40      # lookahead 距离一阶低通

    # INSERT（固定直线，omega=0）
    # 速度差值：匀速直线对接时自车比目标快的量（静止目标=自车速度本身）。
    insert_speed_diff: float = 0.06
    insert_stop_margin: float = 0.01
    insert_speed_gain: float = 1.2
    insert_abort_lateral: float = 0.03
    insert_abort_heading: float = 0.04

    # DOCKED
    dock_distance_tolerance: float = 0.015
    dock_lateral_tolerance: float = 0.015
    dock_heading_tolerance: float = 0.02
    dock_hold_cycles: int = 10
    release_distance: float = 0.05
    release_lateral: float = 0.04
    release_heading: float = 0.05

    # 移动目标直线对接（配合 LineEstimator）
    use_line_estimator: bool = True       # 是否用 LineEstimator 估计目标直线并在线跟踪
    line_active_max_std: float = 0.08     # 方向 std 低于此才启用直线跟踪（rad）
    line_track_lateral: float = 0.04      # 进入/保持 LINE_TRACK 的横向容差（m）
    line_track_heading: float = 0.06      # 进入/保持 LINE_TRACK 的航向容差（rad）
    moving_speed_gain: float = 0.30       # 沿轴距离的比例增益（m/s per m）

    # 航向“可信直线”估计：静止目标慢速一阶低通，把 ArUco 航向的 OU 噪声平均掉，
    # 得到稳定轴线（位置仍实时）；移动目标快速跟踪真实航向变化
    # （LineEstimator 收敛后由其接管，此估计只在早期接近阶段兜底）。
    trusted_heading_alpha_static: float = 0.05    # 静止目标航向低通系数（越小越稳）
    trusted_heading_alpha_moving: float = 0.50    # 移动目标航向低通系数（快速跟踪）


@dataclass
class ControlResult:
    phase: str
    linear: float
    angular: float
    along_error: float   # 沿轴线到 dock 的剩余距离（m）
    lateral_error: float
    heading_error: float


class PoseFilter:
    """窗口滑动平均，用于静止目标位姿去抖；航向用圆平均避免 ±pi 跳变。"""

    def __init__(self, window_size=10, min_samples=3):
        self.window_size = max(1, int(window_size))
        self.min_samples = max(1, int(min_samples))
        self._xs = deque(maxlen=self.window_size)
        self._ys = deque(maxlen=self.window_size)
        self._sin = deque(maxlen=self.window_size)
        self._cos = deque(maxlen=self.window_size)
        self._count = 0

    def reset(self):
        self._xs.clear()
        self._ys.clear()
        self._sin.clear()
        self._cos.clear()
        self._count = 0

    def update(self, pose):
        x, y, yaw = pose.x, pose.y, pose.yaw
        self._xs.append(x)
        self._ys.append(y)
        self._sin.append(math.sin(yaw))
        self._cos.append(math.cos(yaw))
        self._count += 1
        if self._count < self.min_samples:
            return Pose2D(x, y, yaw)
        return Pose2D(
            sum(self._xs) / len(self._xs),
            sum(self._ys) / len(self._ys),
            math.atan2(sum(self._sin), sum(self._cos)),
        )


class DockingAlgorithm:
    def __init__(self, params=None):
        self.params = params if params is not None else DockingParams()
        self.phase = WAITING
        self.dock = Pose2D()
        self.standoff = Pose2D()
        self.axis = (1.0, 0.0)
        self.carrot = (0.0, 0.0)
        self.remaining = 0.0
        self.lateral = 0.0
        self.heading = 0.0
        self.docked = False
        self._lock = None
        self._align_hold = 0
        self._dock_hold = 0
        self._prev_linear = 0.0
        self._prev_angular = 0.0
        # 5 次样条模式的状态（纯追踪模式保持 None）。
        self.spline_pts = None
        self.spline_end = (0.0, 0.0)
        self._spline_s = None
        self._spline_feasible = False
        self._spline_max_curv = 0.0
        self._spline_chord = 0.0
        # 滚动规划 / 轨迹拼接状态。
        self.path = None                 # 当前跟踪的完整轨迹（PathSample 列表，s 递增）
        self.last_path = None            # 上一规划帧轨迹（用于投影拼接）
        self.last_plan_time = -1e9       # 上次规划时刻（算法内累积时间）
        self.last_plan_start = None      # 上次规划起点 Pose2D
        self._time = 0.0                 # 算法内累积时间（用于规划周期判断）
        self._ego_yaw_rate_filt = 0.0    # ego_yaw_rate 一阶低通状态
        self._omega_output = 0.0         # 输出 omega 一阶低通状态
        self._lookahead_filt = None      # lookahead 一阶低通状态
        self._s_car = 0.0                # 自车在 self.path 上的当前弧长
        # 移动目标直线估计 / 跟踪状态。
        self._line_est = LineEstimator()
        self._line_active = False        # 目标正在走直线且方向可用 -> 用线算 dock/axis
        self._line_converged = False     # 直线方向已收敛 -> 可锁线进匀速对接
        self._target_speed = 0.0         # 目标速度（m/s）
        self._heading_est = None         # 稳定航向估计（“可信直线”方向）

    def reset(self):
        self.phase = WAITING
        self._lock = None
        self._align_hold = 0
        self._dock_hold = 0
        self._prev_linear = 0.0
        self._prev_angular = 0.0
        self.docked = False
        self.spline_pts = None
        self.spline_end = (0.0, 0.0)
        self._spline_s = None
        self._spline_feasible = False
        self._spline_max_curv = 0.0
        self._spline_chord = 0.0
        self.path = None
        self.last_path = None
        self.last_plan_time = -1e9
        self.last_plan_start = None
        self._time = 0.0
        self._ego_yaw_rate_filt = 0.0
        self._omega_output = 0.0
        self._lookahead_filt = None
        self._s_car = 0.0
        self._line_est.reset()
        self._line_active = False
        self._line_converged = False
        self._target_speed = 0.0
        self._heading_est = None

    def update(self, ego, target, target_twist=(0.0, 0.0),
               ego_yaw_rate=0.0, dt=0.05):
        p = self.params
        dt = clamp(dt, 1e-3, 0.2)
        self._time += dt

        # ego 横摆角速度一阶低通（滤波后参与阻尼项与状态切换）。
        ego_yaw_rate = self._filter_ego_yaw_rate(ego_yaw_rate)

        if target is None:
            self.phase = WAITING
            self._lock = None
            self._align_hold = 0
            self._dock_hold = 0
            self._prev_linear = 0.0
            self._prev_angular = 0.0
            self.docked = False
            self.spline_pts = None
            self.spline_end = (0.0, 0.0)
            self._spline_s = None
            self._spline_feasible = False
            self._spline_max_curv = 0.0
            self._spline_chord = 0.0
            self.path = None
            self.last_path = None
            self.last_plan_time = -1e9
            self.last_plan_start = None
            self._lookahead_filt = None
            self._s_car = 0.0
            self._line_est.reset()
            self._line_active = False
            self._line_converged = False
            self._target_speed = 0.0
            return ControlResult(WAITING, 0.0, 0.0, 0.0, 0.0, 0.0)

        self._target_speed = math.hypot(target_twist[0], target_twist[1])
        self._update_heading_estimate(target)
        if p.use_line_estimator:
            self._line_est.add_position(target.x, target.y, self._time)
            self._line_est.add_heading(target.yaw, self._time)
        self._update_geometry(ego, target)
        if p.path_mode == 'quintic':
            # 规划帧/控制帧分离：每 planning_period 才真正重规划，
            # 其余控制周期继续跟踪上一帧拼接后的轨迹。
            if (
                self.phase in (WAITING, BACK_UP, SPLINE)
                and (self.path is None
                     or self._time - self.last_plan_time >= p.planning_period)
            ):
                self._plan(ego, ego_yaw_rate)
                self.last_plan_time = self._time
            if self.path is not None:
                # 自车在轨迹上的当前弧长（预瞄点以它为基准前移）。
                self._s_car = self._nearest_on_path(self.path, ego.x, ego.y).s
        self._transition(ego, ego_yaw_rate)

        if self.phase == APPROACH:
            linear, angular = self._approach_control(ego, ego_yaw_rate)
        elif self.phase == ALIGN:
            linear, angular = self._align_control(ego, ego_yaw_rate)
        elif self.phase == SPLINE:
            linear, angular = self._spline_control(ego, ego_yaw_rate)
        elif self.phase == LINE_TRACK:
            linear, angular = self._line_track_control(ego, ego_yaw_rate)
        elif self.phase == BACK_UP:
            linear, angular = self._backup_control(ego, ego_yaw_rate)
        elif self.phase == INSERT:
            if self._line_active:
                linear, angular = self._moving_follow_control()
            else:
                linear, angular = self._insert_control()
        elif self.phase == DOCKED:
            if self._line_active:
                linear, angular = self._moving_follow_control()
            else:
                linear, angular = 0.0, 0.0
        else:
            linear, angular = 0.0, 0.0

        linear = clamp(
            linear,
            self._prev_linear - p.max_decel * dt,
            self._prev_linear + p.max_accel * dt,
        )
        if self.phase != BACK_UP:
            # 前进阶段速度不为负；BACK_UP 需要允许倒车。
            linear = max(0.0, linear)
        if self.phase in (INSERT, DOCKED):
            # 直线阶段不允许再转动。
            angular = 0.0
        else:
            angular = clamp(
                angular,
                self._prev_angular - p.max_angular_accel * dt,
                self._prev_angular + p.max_angular_accel * dt,
            )
            angular = clamp(angular, -p.max_angular, p.max_angular)
            # 输出 omega 一阶低通：压掉高频横摆抖动（直线阶段不滤波，保持 0）。
            angular = (
                p.output_omega_filter_alpha * self._omega_output
                + (1.0 - p.output_omega_filter_alpha) * angular
            )
            angular = clamp(angular, -p.max_angular, p.max_angular)
            self._omega_output = angular

        self._prev_linear = linear
        self._prev_angular = angular
        self.docked = self.phase == DOCKED
        return ControlResult(
            self.phase, linear, angular,
            self.remaining, self.lateral, self.heading,
        )

    def _update_geometry(self, ego, target):
        p = self.params
        self._update_line_state(target)
        line_yaw = self._signed_line_yaw(target)
        if self._line_active:
            dock, (ax, ay) = self._line_dock(target)
        elif self._lock is not None:
            dock = self._lock
            ax = math.cos(dock.yaw)
            ay = math.sin(dock.yaw)
        elif line_yaw is not None:
            # 直线方向已可平滑估计但置信度还不够：尾段方向用 θ̂（平滑），
            # 位置仍贴原始目标（沿 θ̂ 后退 desired_center_distance）。
            ax = math.cos(line_yaw)
            ay = math.sin(line_yaw)
            dock = Pose2D(
                target.x - p.desired_center_distance * ax,
                target.y - p.desired_center_distance * ay,
                line_yaw,
            )
        else:
            th = (
                self._heading_est
                if self._heading_est is not None
                else target.yaw
            )
            dock = Pose2D(
                target.x - p.desired_center_distance * math.cos(th),
                target.y - p.desired_center_distance * math.sin(th),
                th,
            )
            ax = math.cos(dock.yaw)
            ay = math.sin(dock.yaw)
        self.dock = dock
        self.standoff = Pose2D(
            dock.x - p.standoff_offset * ax,
            dock.y - p.standoff_offset * ay,
            dock.yaw,
        )
        self.axis = (ax, ay)
        self.remaining = (dock.x - ego.x) * ax + (dock.y - ego.y) * ay
        self.lateral = ax * (ego.y - dock.y) - ay * (ego.x - dock.x)
        self.heading = wrap_angle(dock.yaw - ego.yaw)

    def _update_heading_estimate(self, target):
        """稳定航向估计（“可信直线”方向）。

        静止目标：慢速一阶低通，把 ArUco 航向的 OU 噪声平均掉，得到稳定轴线
        （dock 位置仍实时跟 target，只把方向做慢速收敛）；
        移动目标：快速跟踪真实航向变化，LineEstimator 收敛后由其接管。
        """
        p = self.params
        alpha = (
            p.trusted_heading_alpha_moving
            if self._target_speed >= 0.05
            else p.trusted_heading_alpha_static
        )
        if self._heading_est is None:
            self._heading_est = target.yaw
        else:
            self._heading_est = wrap_angle(
                self._heading_est
                + alpha * wrap_angle(target.yaw - self._heading_est))

    def _update_line_state(self, target):
        """根据 LineEstimator 输出决定是否启用直线跟踪（目标在动且走直线）。"""
        est = self._line_est
        self._line_active = (
            self.params.use_line_estimator
            and est.direction is not None
            and est.is_straight
            and est.path_len >= est.p.min_path_len
            and est.direction_std is not None
            and est.direction_std <= self.params.line_active_max_std
        )
        self._line_converged = est.converged
        if self._line_active and self._target_speed < 0.01:
            # twist 不可用/为 0 时，用窗口沿线散布长度估目标速度（对匀速直线近似成立）。
            self._target_speed = est.path_len / max(est.p.window_time, 1e-3)

    def _signed_line_yaw(self, target):
        """返回有符号的直线方向（0..2pi）：取最接近目标航向的那端。无估计时返回 None。"""
        est = self._line_est
        if est.direction is None:
            return None
        th = est.direction  # [0, pi)
        if abs(wrap_angle(th - target.yaw)) > math.pi / 2.0:
            th = wrap_angle(th + math.pi)
        return th

    def _line_dock(self, target):
        """用估计直线生成 dock：把目标当前位置投影到线上，再沿后退 desired_center_distance。"""
        p = self.params
        th = self._signed_line_yaw(target)
        ux, uy = math.cos(th), math.sin(th)
        cx, cy = (
            self._line_est.reference_point
            if self._line_est.reference_point is not None
            else (target.x, target.y)
        )
        d = (target.x - cx) * ux + (target.y - cy) * uy
        px = cx + d * ux
        py = cy + d * uy
        dock = Pose2D(
            px - p.desired_center_distance * ux,
            py - p.desired_center_distance * uy,
            th,
        )
        return dock, (ux, uy)

    def _needs_backup(self):
        """开局判定：当前位姿能否靠前进直线把横向误差收敛掉。

        差速底盘只能靠前进（或后退）运动消除横向误差；离 dock 越近、横向偏差
        越大，可用直线距离越不足。横向偏差已经很小（<= 触发阈值）时不倒车，
        交给后续 ALIGN 慢速收敛即可。
        """
        p = self.params
        if abs(self.lateral) <= p.backup_lateral_trigger:
            return False
        available = self.remaining - p.insert_distance
        required = p.backup_converge_factor * abs(self.lateral)
        return available < required

    def _transition(self, ego, ego_yaw_rate):
        p = self.params
        if self.phase == WAITING:
            if p.path_mode == 'quintic':
                # 开局按当前位姿算样条（已在 update 里算好）；太弯就先倒车拉开。
                self.phase = SPLINE if self._spline_feasible else BACK_UP
            else:
                # 冻结后先判定规划路径能否对接：不行就立即倒车拉开，再重新接近。
                self.phase = BACK_UP if self._needs_backup() else APPROACH
            return

        if self.phase == APPROACH:
            if self.remaining <= p.standoff_offset + p.align_entry_distance:
                # ALIGN 期间继续实时观测目标，进入 INSERT 才锁 dock。
                self.phase = ALIGN
                self._align_hold = 0
            return

        if self.phase == ALIGN:
            # 目标已判定在走直线：改走直线轨道（不锁点，线继续在线微调）。
            if self._line_active:
                self._lock = None
                self.phase = LINE_TRACK
                self._align_hold = 0
                self._dock_hold = 0
                return
            # 离 dock 太近但横向偏差仍过大：差速底盘无法原地消除横向误差，
            # 前进又没空间——先后退拉开距离再重新接近。
            if (
                self.remaining <= p.backup_min_distance
                and abs(self.lateral) > p.backup_lateral_trigger
            ):
                self.phase = BACK_UP
                self._align_hold = 0
                self._dock_hold = 0
                return
            predicted_lateral = (
                abs(self.lateral)
                + max(0.0, self.remaining) * math.tan(abs(self.heading))
            )
            ready = (
                self.remaining <= p.insert_distance
                and abs(self.heading) <= p.align_heading_tolerance
                and predicted_lateral <= p.align_handoff_drift_tolerance
                and abs(ego_yaw_rate) <= p.align_yaw_rate_tolerance
            )
            self._align_hold = self._align_hold + 1 if ready else 0
            if self._align_hold >= p.align_rolling_hold_cycles:
                # 进入匀速直线 INSERT：此刻锁定 dock/轴线，之后 omega=0 直走。
                self._lock = self.dock
                self.phase = INSERT
                self._align_hold = 0
            return

        if self.phase == BACK_UP:
            # 后退到足够距离后重新接近：解除 dock 锁定，重新走 APPROACH/样条。
            far_enough = self.remaining >= p.backup_target_distance - 0.15
            if p.path_mode == 'quintic':
                # 样条要求车先基本面朝 dock，否则带大航向偏差进样条会退化成急弯。
                aligned = abs(self.heading) <= p.spline_backup_heading_tolerance
                if far_enough and aligned and self._spline_feasible:
                    self.phase = SPLINE
                    self._lock = None
                    self._align_hold = 0
                    self._dock_hold = 0
            else:
                if far_enough:
                    self.phase = APPROACH
                    self._lock = None
                    self._align_hold = 0
                    self._dock_hold = 0
            return

        if self.phase == SPLINE:
            if self._line_active:
                # 移动目标：接近线且已贴线就进直线轨道（不锁点）。
                near = (
                    self.remaining
                    <= p.standoff_offset + p.align_entry_distance
                    + p.spline_handoff_distance
                )
                on_line = (
                    abs(self.lateral) <= p.line_track_lateral
                    and abs(self.heading) <= p.line_track_heading
                )
                if near and on_line:
                    self._lock = None
                    self.phase = LINE_TRACK
                    self._align_hold = 0
                    self._dock_hold = 0
                elif not self._spline_feasible:
                    self.phase = BACK_UP
                    self._align_hold = 0
            else:
                # 静止/不直：已接近接入点就交棒给 ALIGN 做精确对准。
                if (
                    self.remaining
                    <= p.standoff_offset + p.align_entry_distance
                    + p.spline_handoff_distance
                ):
                    self.phase = ALIGN
                    self._align_hold = 0
                elif not self._spline_feasible:
                    self.phase = BACK_UP
                    self._align_hold = 0
            return

        if self.phase == LINE_TRACK:
            # 目标停了/不直了 -> 回退到静态 ALIGN（继续实时观测，不锁）。
            if not self._line_active:
                self._lock = None
                self.phase = ALIGN
                self._align_hold = 0
                return
            aligned = (
                abs(self.lateral) <= p.line_track_lateral
                and abs(self.heading) <= p.line_track_heading
            )
            # 方向收敛 + 对准 + 足够近 -> 锁线进入匀速对接。
            if (
                self._line_converged
                and aligned
                and self.remaining <= p.insert_distance
            ):
                self._line_est.lock()
                self._lock = None
                self.phase = INSERT
                self._dock_hold = 0
                return
            # 离 dock 太近但横向偏差大 -> 后退拉开再重来。
            if (
                self.remaining <= p.backup_min_distance
                and abs(self.lateral) > p.backup_lateral_trigger
            ):
                self.phase = BACK_UP
                self._align_hold = 0
                self._dock_hold = 0
            return

        if self.phase == INSERT:
            if self._line_active:
                # 移动 INSERT：沿锁定的线匀速跟进，偏差过大退回直线轨道。
                if (
                    abs(self.lateral) > p.insert_abort_lateral
                    or abs(self.heading) > p.insert_abort_heading
                ):
                    self._line_est.unlock()
                    self.phase = LINE_TRACK
                    self._align_hold = 0
                    return
                reached = (
                    abs(self.remaining) <= p.dock_distance_tolerance
                    and abs(self.lateral) <= p.dock_lateral_tolerance
                    and abs(self.heading) <= p.dock_heading_tolerance
                )
                self._dock_hold = self._dock_hold + 1 if reached else 0
                if self._dock_hold >= p.dock_hold_cycles:
                    self.phase = DOCKED
                    self._dock_hold = 0
                return
            # 静止 INSERT：直线阶段偏差过大退回 ALIGN 重新对准。
            if (
                abs(self.lateral) > p.insert_abort_lateral
                or abs(self.heading) > p.insert_abort_heading
            ):
                self._lock = None
                self.phase = ALIGN
                self._align_hold = 0
                return
            reached = (
                self.remaining <= p.dock_distance_tolerance
                and abs(self.lateral) <= p.dock_lateral_tolerance
                and abs(self.heading) <= p.dock_heading_tolerance
            )
            self._dock_hold = self._dock_hold + 1 if reached else 0
            if self._dock_hold >= p.dock_hold_cycles:
                self.phase = DOCKED
                self._dock_hold = 0
            return

        if self.phase == DOCKED:
            released = (
                self.remaining > p.release_distance
                or abs(self.lateral) > p.release_lateral
                or abs(self.heading) > p.release_heading
            )
            if released:
                if self._line_active:
                    self._line_est.unlock()
                    self.phase = LINE_TRACK
                else:
                    self._lock = None
                    self.phase = ALIGN
                self._dock_hold = 0
            return

    def _approach_control(self, ego, ego_yaw_rate):
        p = self.params
        ax, ay = self.axis
        s = -self.remaining
        look = clamp(
            0.30 + 0.45 * abs(self._prev_linear),
            p.lookahead_min,
            p.lookahead_max,
        )
        self.carrot = (self.dock.x + (s + look) * ax, self.dock.y + (s + look) * ay)
        bearing_err = wrap_angle(
            math.atan2(self.carrot[1] - ego.y, self.carrot[0] - ego.x) - ego.yaw
        )

        align_entry_remaining = p.standoff_offset + p.align_entry_distance
        handoff = p.align_roll_speed
        speed = p.approach_speed
        speed = min(
            speed,
            math.sqrt(
                2.0 * p.max_decel * max(0.0, self.remaining - align_entry_remaining)
                + handoff * handoff
            ),
        )
        speed = max(speed, handoff)

        # 航向偏差大时适度限速，避免高速大转弯，但不要一上来就爬行。
        if abs(bearing_err) > 0.9:
            speed = min(speed, 0.20)
        elif abs(bearing_err) > 0.6:
            speed = min(speed, 0.30)
        elif abs(bearing_err) > 0.35:
            speed = min(speed, 0.40)

        omega = (
            speed * 2.0 * math.sin(bearing_err) / max(1e-3, look)
            - p.yaw_rate_gain * ego_yaw_rate
        )
        return speed, omega

    def _align_control(self, ego, ego_yaw_rate):
        p = self.params
        ax, ay = self.axis

        # 原地回正（只发生在直线插入之前）：
        # - 航向偏差大（难情况）；或
        # - 已进入最终段但航向仍未对准，先原地回正，避免边前进边转弯越过 dock。
        need_inplace = (
            abs(self.heading) > p.align_inplace_heading_threshold
            or (
                self.remaining <= p.insert_distance
                and abs(self.heading) > p.align_heading_tolerance
            )
        )
        if need_inplace:
            self.carrot = (
                ego.x + math.cos(self.dock.yaw),
                ego.y + math.sin(self.dock.yaw),
            )
            return 0.0, p.heading_gain * self.heading

        # rolling 对准：纯追踪到轴线上的预瞄点，边前进边消除横向误差。
        # 预瞄距离随横向误差放大：横向偏差大时若预瞄点过近，航向偏差会过大、
        # 转向饱和并来回摆动；放大预瞄点让转向平滑收敛。
        s = -self.remaining
        look = max(p.align_lookahead, abs(self.lateral))
        self.carrot = (self.dock.x + (s + look) * ax, self.dock.y + (s + look) * ay)
        bearing_err = wrap_angle(
            math.atan2(self.carrot[1] - ego.y, self.carrot[0] - ego.x) - ego.yaw
        )

        speed = p.align_roll_speed
        # 接近 INSERT 入口时减速到 insert_speed_diff。
        speed = min(
            speed,
            math.sqrt(
                2.0 * p.max_decel * max(0.0, self.remaining - p.insert_distance)
                + p.insert_speed_diff * p.insert_speed_diff
            ),
        )
        speed = max(speed, p.insert_speed_diff)
        omega = (
            speed * 2.0 * math.sin(bearing_err) / max(1e-3, look)
            - p.yaw_rate_gain * ego_yaw_rate
        )
        # 接近 handoff 时把航向更严格地压向轴线。
        omega += p.heading_gain * 0.5 * wrap_angle(self.dock.yaw - ego.yaw)
        return speed, omega

    def _backup_control(self, ego, ego_yaw_rate):
        """后退拉开距离，同时把车头回正到轴线方向。

        期望航向取「轴线方向」本身（稳定、良定义），而不是去追轴线上某个移动点：
        静止目标时两种写法等价，移动目标时 dock/r 都在动，追点会原地打转。
        航向没对齐前先原地转向（不倒车），对齐后再沿轴线直线倒车拉开距离；
        横向偏差留给随后的 SPLINE/LINE_TRACK 收敛。
        """
        p = self.params
        ax, ay = self.axis
        rx = self.dock.x - p.backup_target_distance * ax
        ry = self.dock.y - p.backup_target_distance * ay
        desired_yaw = math.atan2(ay, ax)  # 轴线方向
        heading_err = wrap_angle(desired_yaw - ego.yaw)
        omega = p.heading_gain * heading_err
        # 航向偏差大 -> 几乎原地转向；对齐后 -> 全速直线倒车。
        scale = clamp(
            1.0 - abs(heading_err) / max(1e-3, p.backup_heading_gate), 0.0, 1.0)
        speed = -p.backup_speed * scale
        self.carrot = (rx, ry)
        return speed, omega

    def _filter_ego_yaw_rate(self, raw):
        p = self.params
        self._ego_yaw_rate_filt = (
            p.ego_yaw_rate_filter_alpha * self._ego_yaw_rate_filt
            + (1.0 - p.ego_yaw_rate_filter_alpha) * raw
        )
        return self._ego_yaw_rate_filt

    @staticmethod
    def _nearest_on_path(path, x, y):
        """返回轨迹上离 (x, y) 最近的点（PathSample）。"""
        best = None
        best_d = float('inf')
        for pt in path:
            dx = pt.x - x
            dy = pt.y - y
            d = dx * dx + dy * dy
            if d < best_d:
                best_d = d
                best = pt
        return best

    def _extrapolate_start(self, ego, ego_yaw_rate):
        """按 planning_delay 外推规划起点：补偿定位->规划之间的延迟。"""
        p = self.params
        t = p.planning_delay
        v = self._prev_linear
        return Pose2D(
            ego.x + v * math.cos(ego.yaw) * t,
            ego.y + v * math.sin(ego.yaw) * t,
            wrap_angle(ego.yaw + ego_yaw_rate * t),
        )

    def _build_path(self, start):
        """从 start（位置+航向）生成『五次样条 + 直线尾段』的完整轨迹。

        - 样条：start -> J（dock 后方 standoff+align_entry 的接入点），
          终点切向=轴线，两端曲率=0（quintic Hermite）。
        - 直线尾段：J -> dock，沿轴线直线（曲率 0、航向=dock.yaw），
          供 INSERT 沿轴线匀速压入。
        返回 PathSample 列表，s 从 0 递增；同时更新样条可行性等内部状态。
        """
        p = self.params
        ax, ay = self.axis
        join_d = p.standoff_offset + p.align_entry_distance
        jx = self.dock.x - join_d * ax
        jy = self.dock.y - join_d * ay
        chord = math.hypot(jx - start.x, jy - start.y)
        scale = p.spline_tangent_scale * max(chord, 1e-3)
        cx = quintic_coeffs(start.x, scale * math.cos(start.yaw), jx, scale * ax)
        cy = quintic_coeffs(start.y, scale * math.sin(start.yaw), jy, scale * ay)

        n = max(16, int(p.spline_sample_count))
        pts = [PathSample(start.x, start.y, 0.0, start.yaw, 0.0)]
        s = 0.0
        px, py = start.x, start.y
        max_curv = 0.0
        for i in range(1, n + 1):
            u = i / n
            x, vx, axx = quintic_point(cx, u)
            y, vy, ayy = quintic_point(cy, u)
            curv = (vx * ayy - vy * axx) / max(1e-6, (vx * vx + vy * vy) ** 1.5)
            max_curv = max(max_curv, abs(curv))
            s += math.hypot(x - px, y - py)
            pts.append(PathSample(x, y, s, math.atan2(vy, vx), curv))
            px, py = x, y

        # 直线尾段：J -> dock，沿轴线。
        tail_len = join_d
        tail_n = max(2, int(round(tail_len / 0.05)))
        for i in range(1, tail_n + 1):
            frac = i / tail_n
            x = jx + (self.dock.x - jx) * frac
            y = jy + (self.dock.y - jy) * frac
            s += math.hypot(x - px, y - py)
            pts.append(PathSample(x, y, s, self.dock.yaw, 0.0))
            px, py = x, y

        self.spline_pts = [(pt.x, pt.y) for pt in pts]
        self._spline_s = [pt.s for pt in pts]
        self.spline_end = (jx, jy)
        self._spline_chord = chord
        self._spline_max_curv = max_curv
        # 可行性同时看几何曲率上限和速度：最慢车速下所需角速度也不能超限。
        curv_limit = min(
            p.spline_max_curvature,
            p.max_angular / max(p.spline_min_speed, 1e-3),
        )
        self._spline_feasible = max_curv <= curv_limit
        return pts

    def _plan(self, ego, ego_yaw_rate):
        """一次滚动规划：外推起点 -> 跳变判断 -> 投影拼接 -> 生成/缓存轨迹。"""
        p = self.params
        start = self._extrapolate_start(ego, ego_yaw_rate)

        stitch = (
            p.stitch_enabled
            and self.phase == SPLINE
            and self.last_path is not None
            and self.last_plan_start is not None
        )
        if stitch:
            jump_dist = math.hypot(
                start.x - self.last_plan_start.x,
                start.y - self.last_plan_start.y,
            )
            jump_yaw = abs(wrap_angle(start.yaw - self.last_plan_start.yaw))
            if jump_dist > p.max_pose_jump or jump_yaw > p.max_yaw_jump:
                stitch = False

        if stitch:
            # 把外推起点投影到上一帧轨迹，得到真正的规划起点 P_start。
            anchor = self._nearest_on_path(self.last_path, start.x, start.y)
            s_anchor = anchor.s
            new_path = self._build_path(Pose2D(anchor.x, anchor.y, anchor.yaw))
            head = [pt for pt in self.last_path if pt.s <= s_anchor]
            tail = [
                PathSample(pt.x, pt.y, s_anchor + pt.s, pt.yaw, pt.kappa)
                for pt in new_path[1:]  # 跳过与锚点重复的首点
            ]
            self.path = head + tail
            self.last_plan_start = Pose2D(anchor.x, anchor.y, anchor.yaw)
        else:
            self.path = self._build_path(start)
            self.last_plan_start = start

        self.last_path = self.path

    def _spline_carrot(self, look):
        """在 self.path 上按弧长连续插值得到预瞄点。

        预瞄弧长 = 自车当前弧长 _s_car + look，返回 (carrot_x, carrot_y)。
        """
        path = self.path
        if not path:
            return 0.0, 0.0
        target = self._s_car + look
        if target <= path[0].s:
            return path[0].x, path[0].y
        if target >= path[-1].s:
            return path[-1].x, path[-1].y
        for i in range(len(path) - 1):
            p0, p1 = path[i], path[i + 1]
            if p1.s >= target:
                span = p1.s - p0.s
                if span < 1e-9:
                    return p1.x, p1.y
                frac = (target - p0.s) / span
                return p0.x + frac * (p1.x - p0.x), p0.y + frac * (p1.y - p0.y)
        return path[-1].x, path[-1].y

    def _spline_control(self, ego, ego_yaw_rate):
        """沿拼接后的轨迹（样条 + 直线尾段）做纯追踪，接近接入点时减速到 insert_speed_diff。"""
        p = self.params
        look_desired = clamp(
            0.30 + 0.45 * abs(self._prev_linear),
            p.lookahead_min,
            p.lookahead_max,
        )
        if self._lookahead_filt is None:
            look = look_desired
        else:
            look = (
                p.lookahead_filter_alpha * self._lookahead_filt
                + (1.0 - p.lookahead_filter_alpha) * look_desired
            )
        self._lookahead_filt = look
        cx, cy = self._spline_carrot(look)
        self.carrot = (cx, cy)
        bearing_err = wrap_angle(
            math.atan2(cy - ego.y, cx - ego.x) - ego.yaw
        )

        # 用当前到接入点的实际距离做减速，平顺交棒给 ALIGN。
        jx, jy = self.spline_end
        to_join = math.hypot(jx - ego.x, jy - ego.y)
        speed = min(
            p.approach_speed,
            math.sqrt(
                2.0 * p.max_decel * max(0.0, to_join - p.spline_end_margin)
                + p.insert_speed_diff * p.insert_speed_diff
            ),
        )
        # 曲率限速：弯太急就把速度压到车能转过来的范围。
        curv_speed = p.max_angular / max(
            1e-3, self._spline_max_curv * p.spline_curvature_margin)
        speed = min(speed, curv_speed)
        speed = max(speed, p.insert_speed_diff)
        if abs(bearing_err) > 0.9:
            speed = min(speed, 0.20)
        elif abs(bearing_err) > 0.6:
            speed = min(speed, 0.30)
        elif abs(bearing_err) > 0.35:
            speed = min(speed, 0.40)

        omega = (
            speed * 2.0 * math.sin(bearing_err) / max(1e-3, look)
            - p.yaw_rate_gain * ego_yaw_rate
        )
        return speed, omega

    def _insert_control(self):
        p = self.params
        margin = max(0.0, self.remaining - p.insert_stop_margin)
        speed = min(
            p.insert_speed_diff,
            p.insert_speed_gain * margin,
            math.sqrt(2.0 * p.max_decel * margin),
        )
        self.carrot = (self.dock.x, self.dock.y)
        return speed, 0.0

    def _line_track_control(self, ego, ego_yaw_rate):
        """直线轨道：自车已在目标线上，边前进边继续观察，逼近移动目标后方。

        预瞄在线上、速度逼近移动 dock（远则接近速度，近则减速到目标速度+余量交棒）。
        预瞄用速度自适应（短预瞄在高速下转向过猛会横向振荡）。
        """
        p = self.params
        ax, ay = self.axis
        v_t = self._target_speed
        v_entry = v_t + p.insert_speed_diff
        look = clamp(
            0.30 + 0.45 * abs(self._prev_linear),
            p.lookahead_min,
            p.lookahead_max,
        )
        s = -self.remaining
        self.carrot = (
            self.dock.x + (s + look) * ax,
            self.dock.y + (s + look) * ay,
        )
        bearing_err = wrap_angle(
            math.atan2(self.carrot[1] - ego.y, self.carrot[0] - ego.x) - ego.yaw
        )
        # 逼近移动 dock：远则接近速度，近则减速到 v_t+margin 交棒给 INSERT。
        speed = min(
            p.approach_speed,
            math.sqrt(
                2.0 * p.max_decel
                * max(0.0, self.remaining - p.insert_distance)
                + v_entry * v_entry
            ),
        )
        speed = max(speed, v_entry)
        omega = (
            speed * 2.0 * math.sin(bearing_err) / max(1e-3, look)
            - p.yaw_rate_gain * ego_yaw_rate
        )
        omega += p.heading_gain * 0.5 * wrap_angle(self.dock.yaw - ego.yaw)
        return speed, omega

    def _moving_follow_control(self):
        """移动目标匀速跟进：目标速度 + 沿轴距离的比例修正（钳制在 ±余量内）。

        距 dock 远时速度 = 目标速度 + 余量（匀速逼近），随剩余距离缩到目标速度，
        恰好贴合目标后方且保持速度匹配。
        """
        p = self.params
        speed = self._target_speed + clamp(
            p.moving_speed_gain * self.remaining,
            -p.insert_speed_diff,
            p.insert_speed_diff,
        )
        speed = max(0.0, speed)
        self.carrot = (self.dock.x, self.dock.y)
        return speed, 0.0
