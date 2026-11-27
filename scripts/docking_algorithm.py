#!/usr/bin/env python3
"""纯 Python 对接控制核心：静止二维码目标的直线插入对接。

不依赖 ROS，方便单元测试和离线仿真。状态机：

    WAITING_FOR_TARGET -> APPROACH -> ALIGN -> INSERT -> DOCKED

- APPROACH：远距离向目标轴线收敛，接近时减速。
- ALIGN：默认 rolling（持续低速前进）同时消除横向与航向误差；
  难情况（航向偏差过大）可在进入直线之前原地回正方向。
- BACK_UP：离 dock 太近但横向偏差仍过大时，先后退拉开距离再重新接近。
- INSERT：锁定 dock 位姿后沿固定轴线直线压入（omega=0），减速停车。
- DOCKED：v=0，omega=0，保持 N 个周期。

当前只面向静止目标；移动目标对接保留给后续扩展。
"""

import math
from collections import deque
from dataclasses import dataclass


# 状态常量
WAITING = 'WAITING_FOR_TARGET'
TRACKING = 'TRACKING'
APPROACH = 'APPROACH'
ALIGN = 'ALIGN'
BACK_UP = 'BACK_UP'
INSERT = 'INSERT'
DOCKED = 'DOCKED'


def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def clamp(value, low, high):
    return max(low, min(high, value))


@dataclass
class Pose2D:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0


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
    align_insert_distance: float = 0.55
    align_heading_tolerance: float = 0.02
    align_yaw_rate_tolerance: float = 0.04
    align_rolling_hold_cycles: int = 4
    align_handoff_drift_tolerance: float = 0.008
    align_inplace_heading_threshold: float = 0.50

    # BACK_UP（近距离横向偏差过大时，先后退拉开距离再重新接近）
    backup_speed: float = 0.20
    backup_target_distance: float = 2.00
    backup_lateral_trigger: float = 0.05
    # 开局可行性：每米横向偏差需要多少米直线距离来收敛（经验值）。
    backup_converge_factor: float = 2.0
    # 倒车时航向没对齐到该阈值前先原地转向，避免边倒边甩。
    backup_heading_gate: float = 0.6

    # INSERT（固定直线，omega=0）
    insert_speed: float = 0.06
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

    def reset(self):
        self.phase = WAITING
        self._lock = None
        self._align_hold = 0
        self._dock_hold = 0
        self._prev_linear = 0.0
        self._prev_angular = 0.0
        self.docked = False

    def update(self, ego, target, target_twist=(0.0, 0.0),
               ego_yaw_rate=0.0, dt=0.05):
        p = self.params
        dt = clamp(dt, 1e-3, 0.2)

        if target is None:
            self.phase = WAITING
            self._lock = None
            self._align_hold = 0
            self._dock_hold = 0
            self._prev_linear = 0.0
            self._prev_angular = 0.0
            self.docked = False
            return ControlResult(WAITING, 0.0, 0.0, 0.0, 0.0, 0.0)

        self._update_geometry(ego, target)
        self._transition(ego_yaw_rate)

        if self.phase == APPROACH:
            linear, angular = self._approach_control(ego, ego_yaw_rate)
        elif self.phase == ALIGN:
            linear, angular = self._align_control(ego, ego_yaw_rate)
        elif self.phase == BACK_UP:
            linear, angular = self._backup_control(ego, ego_yaw_rate)
        elif self.phase == INSERT:
            linear, angular = self._insert_control()
        elif self.phase == DOCKED:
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

        self._prev_linear = linear
        self._prev_angular = angular
        self.docked = self.phase == DOCKED
        return ControlResult(
            self.phase, linear, angular,
            self.remaining, self.lateral, self.heading,
        )

    def _update_geometry(self, ego, target):
        p = self.params
        if self._lock is not None:
            dock = self._lock
        else:
            dock = Pose2D(
                target.x - p.desired_center_distance * math.cos(target.yaw),
                target.y - p.desired_center_distance * math.sin(target.yaw),
                target.yaw,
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

    def _needs_backup(self):
        """开局判定：当前位姿能否靠前进直线把横向误差收敛掉。

        差速底盘只能靠前进（或后退）运动消除横向误差；离 dock 越近、横向偏差
        越大，可用直线距离越不足。横向偏差已经很小（<= 触发阈值）时不倒车，
        交给后续 ALIGN 慢速收敛即可。
        """
        p = self.params
        if abs(self.lateral) <= p.backup_lateral_trigger:
            return False
        available = self.remaining - p.align_insert_distance
        required = p.backup_converge_factor * abs(self.lateral)
        return available < required

    def _transition(self, ego_yaw_rate):
        p = self.params
        if self.phase == WAITING:
            # 冻结后先判定规划路径能否对接：不行就立即倒车拉开，再重新接近。
            self.phase = BACK_UP if self._needs_backup() else APPROACH
            return

        if self.phase == APPROACH:
            if self.remaining <= p.standoff_offset + p.align_entry_distance:
                self._lock = self.dock  # 锁定 dock/轴线，避免二维码抖动移动直线
                self.phase = ALIGN
                self._align_hold = 0
            return

        if self.phase == ALIGN:
            # 离 dock 太近但横向偏差仍过大：差速底盘无法原地消除横向误差，
            # 前进又没空间——先后退拉开距离再重新接近。
            if (
                self.remaining <= p.align_insert_distance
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
                self.remaining <= p.align_insert_distance
                and abs(self.heading) <= p.align_heading_tolerance
                and predicted_lateral <= p.align_handoff_drift_tolerance
                and abs(ego_yaw_rate) <= p.align_yaw_rate_tolerance
            )
            self._align_hold = self._align_hold + 1 if ready else 0
            if self._align_hold >= p.align_rolling_hold_cycles:
                self.phase = INSERT
                self._align_hold = 0
            return

        if self.phase == BACK_UP:
            # 后退到足够距离后重新接近：解除 dock 锁定，重新走 APPROACH。
            if self.remaining >= p.backup_target_distance - 0.15:
                self.phase = APPROACH
                self._lock = None
                self._align_hold = 0
                self._dock_hold = 0
            return

        if self.phase == INSERT:
            if (
                abs(self.lateral) > p.insert_abort_lateral
                or abs(self.heading) > p.insert_abort_heading
            ):
                # 直线阶段偏差过大：退回 ALIGN 重新对准，不在直线阶段大角度纠偏。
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
                self.remaining <= p.align_insert_distance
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
        # 接近 INSERT 入口时减速到 insert_speed。
        speed = min(
            speed,
            math.sqrt(
                2.0 * p.max_decel * max(0.0, self.remaining - p.align_insert_distance)
                + p.insert_speed * p.insert_speed
            ),
        )
        speed = max(speed, p.insert_speed)
        omega = (
            speed * 2.0 * math.sin(bearing_err) / max(1e-3, look)
            - p.yaw_rate_gain * ego_yaw_rate
        )
        # 接近 handoff 时把航向更严格地压向轴线。
        omega += p.heading_gain * 0.5 * wrap_angle(self.dock.yaw - ego.yaw)
        return speed, omega

    def _backup_control(self, ego, ego_yaw_rate):
        """后退拉开距离，同时把车拉回轴线上。

        后退时车沿 (ego.yaw + pi) 方向移动，让这个方向指向轴线上的后退点。
        航向没对齐前先原地转向（不倒车），避免边倒边甩把横向偏差越甩越大；
        对齐后再全速直线倒车回轴线。
        """
        p = self.params
        ax, ay = self.axis
        rx = self.dock.x - p.backup_target_distance * ax
        ry = self.dock.y - p.backup_target_distance * ay
        angle_to_r = math.atan2(ry - ego.y, rx - ego.x)
        desired_yaw = wrap_angle(angle_to_r + math.pi)
        heading_err = wrap_angle(desired_yaw - ego.yaw)
        omega = p.heading_gain * heading_err
        # 航向偏差大 -> 几乎原地转向；对齐后 -> 全速倒车。
        scale = clamp(
            1.0 - abs(heading_err) / max(1e-3, p.backup_heading_gate), 0.0, 1.0)
        speed = -p.backup_speed * scale
        self.carrot = (rx, ry)
        return speed, omega

    def _insert_control(self):
        p = self.params
        margin = max(0.0, self.remaining - p.insert_stop_margin)
        speed = min(
            p.insert_speed,
            p.insert_speed_gain * margin,
            math.sqrt(2.0 * p.max_decel * margin),
        )
        self.carrot = (self.dock.x, self.dock.y)
        return speed, 0.0
