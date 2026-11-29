#!/usr/bin/env python3
"""目标直线轨迹在线估计器（纯 Python，不依赖 ROS）。

输入目标位置流（odom 系）+ 标签航向，输出目标直线方向、置信度、直线性与收敛标志，
供移动目标直线对接的样条尾段 / 直线轨道 / 匀速锁定时消费。

设计要点：
- 方向在「直线方向」空间 [0, π) 上估计（θ 与 θ+π 是同一条线），因此标签法向的
  180° 翻转歧义天然被消除，无需单独做翻转剔除。
- 方向用标量卡尔曼滤波融合两个测量：
    1) 速度方向：对最近时间窗内的目标位置做 TLS 直线拟合得到方向，方向方差随
       目标速度降低而增大（慢 -> 几乎不可信 -> 自动退让给标签航向）；
    2) 标签航向：ArUco 直接给的目标朝向，方差不随速度变化（慢/停也能用）。
  卡尔曼增益随先验方差收敛自动缩小 -> 越估越稳、不抖。
- 直线性：时间窗内各点到当前线方向的横向残差 RMS，用来判断目标是否真在走直线。
- 收敛 = 目标真在动（窗口沿线散布够长，静态噪声不会误判）+ 直线 + 方向方差小
  + 稳定一段时间。
"""

import math
from collections import deque
from dataclasses import dataclass


def wrap_angle(a):
    """把角度归一到 [-pi, pi)。"""
    return math.atan2(math.sin(a), math.cos(a))


def line_wrap(a):
    """把直线方向归一到 [0, pi)：θ 与 θ+pi 视为同一条线。"""
    return a % math.pi


def line_angle_diff(a, b):
    """两条直线方向的最小夹角（有符号），范围 [-pi/2, pi/2]。"""
    d = wrap_angle(a - b)
    if d > math.pi / 2.0:
        d -= math.pi
    elif d < -math.pi / 2.0:
        d += math.pi
    return d


@dataclass
class LineEstimatorParams:
    # 位置观测窗口（速度方向 / 直线性 / 沿线散布都基于它）
    window_time: float = 1.0          # 用最近多少秒的位置（s）
    max_window_samples: int = 400     # 窗口最大样本数
    pos_noise: float = 0.005          # 单帧位置定位噪声 std（m/轴）
    min_disp: float = 0.02            # 窗口沿线散布低于该值视为静止，不用速度方向（m）

    # 标签航向
    tag_yaw_noise: float = 0.08       # 标签法向噪声 std（rad），速度无关

    # 方向标量卡尔曼
    init_var: float = 0.25            # 初始方向方差 (rad^2)，约 (0.5 rad)^2 无信息
    process_var: float = 1e-4         # 过程噪声 (rad^2/s)，允许极缓慢漂移

    # 直线性 / 收敛
    straight_residual_max: float = 0.03   # 横向残差 RMS 阈值（m）
    min_path_len: float = 0.05            # 窗口沿线散布长度阈值（m）：证明目标真在动，
                                          # 静止目标的定位噪声散布远小于此
    converged_var: float = 0.0016         # 方向方差阈值 (rad^2)，约 (0.04 rad)^2
    stable_time: float = 0.5              # 连续满足收敛条件多久才 converged（s）


class LineEstimator:
    def __init__(self, params=None):
        self.p = params if params is not None else LineEstimatorParams()
        self.reset()

    def reset(self):
        self.theta = None            # 融合后的直线方向（rad，[0, pi)）
        self.theta_var = None        # 方向方差（rad^2）
        self._locked = False
        self._last_t = None
        self._stable_since = None    # 收敛条件连续成立的起始时间
        self.converged = False
        self.straight_rms = float('inf')
        self.path_len = 0.0          # 窗口内沿线散布长度（m），对噪声鲁棒
        self.reference_point = None  # (cx, cy) 窗口质心，作为线上参考点
        self._buf = deque()          # (t, x, y)

    # ------------------------------------------------------------------ 输入
    def add_position(self, x, y, t):
        if not all(math.isfinite(v) for v in (x, y, t)):
            return
        self._tick(t)

        # 维护时间窗
        self._buf.append((t, x, y))
        while self._buf and (t - self._buf[0][0]) > self.p.window_time:
            self._buf.popleft()
        while len(self._buf) > self.p.max_window_samples:
            self._buf.popleft()

        meas = self._fit_velocity_direction()
        if meas is not None:
            self._fuse(meas[0], meas[1])
        self._update_straightness()
        self._update_convergence(t)

    def add_heading(self, tag_yaw, t):
        """标签法向（与速度无关的直接朝向观测），tag_yaw 单位 rad。"""
        if not math.isfinite(tag_yaw) or not math.isfinite(t):
            return
        self._tick(t)
        # 归一到直线方向空间 [0, pi)，θ 与 θ+pi 同线，翻转歧义自动消除。
        self._fuse(line_wrap(tag_yaw), self.p.tag_yaw_noise ** 2)
        self._update_convergence(t)

    def lock(self):
        self._locked = True

    def unlock(self):
        self._locked = False

    # ------------------------------------------------------------------ 内部
    def _tick(self, t):
        if self._last_t is None:
            self._last_t = t
            return
        dt = max(0.0, t - self._last_t)
        self._last_t = t
        if self.theta_var is not None and not self._locked:
            self.theta_var += self.p.process_var * dt

    def _fit_velocity_direction(self):
        """对窗口内位置做 TLS 直线拟合，返回 (方向[0,pi), 方差) 或 None。

        同时更新 self.path_len = 窗口沿线散布长度 sqrt(12*lam_max)：
        对静止目标它约等于定位噪声（远小于 min_path_len），不会把噪声累加成假路径。
        """
        n = len(self._buf)
        if n < 3:
            return None

        W = 0.0
        sx = sy = sxx = syy = sxy = 0.0
        for _, x, y in self._buf:
            W += 1.0
            sx += x
            sy += y
            sxx += x * x
            syy += y * y
            sxy += x * y
        mx = sx / W
        my = sy / W
        cxx = sxx / W - mx * mx
        cyy = syy / W - my * my
        cxy = sxy / W - mx * my
        self.reference_point = (mx, my)

        trace = cxx + cyy
        disc = math.sqrt(max(0.0, (cxx - cyy) ** 2 + 4.0 * cxy * cxy))
        lam_max = 0.5 * (trace + disc)   # 沿线散布
        lam_min = 0.5 * (trace - disc)   # 垂直散布（残差方差）

        self.path_len = math.sqrt(max(0.0, 12.0 * lam_max))
        if lam_max < 1e-12 or self.path_len < self.p.min_disp:
            return None  # 目标基本没动，速度方向不可观测

        theta_v = line_wrap(0.5 * math.atan2(2.0 * cxy, cxx - cyy))
        # 方向方差 ≈ 垂直方差 / (沿线散布 * 样本数)：
        #   慢目标沿线散布小 -> 方差大 -> 自动不可信，正好是“速度调权”的来源。
        var_v = max(lam_min, 1e-9) / (lam_max * float(n))
        return theta_v, var_v

    def _fuse(self, meas_theta, meas_var):
        if self._locked:
            return
        if self.theta is None:
            self.theta = line_wrap(meas_theta)
            self.theta_var = min(meas_var, self.p.init_var)
            return
        P = self.theta_var
        z = line_angle_diff(meas_theta, self.theta)
        K = P / (P + meas_var)
        self.theta = line_wrap(self.theta + K * z)
        self.theta_var = (1.0 - K) * P

    def _update_straightness(self):
        if self.theta is None or len(self._buf) < 3:
            self.straight_rms = float('inf')
            return
        th = self.theta
        nx, ny = -math.sin(th), math.cos(th)
        if self.reference_point is None:
            cx = sum(b[1] for b in self._buf) / len(self._buf)
            cy = sum(b[2] for b in self._buf) / len(self._buf)
        else:
            cx, cy = self.reference_point
        ss = 0.0
        for _, x, y in self._buf:
            d = nx * (x - cx) + ny * (y - cy)
            ss += d * d
        self.straight_rms = math.sqrt(ss / len(self._buf))

    def _update_convergence(self, t):
        straight_ok = self.straight_rms <= self.p.straight_residual_max
        path_ok = self.path_len >= self.p.min_path_len
        var_ok = self.theta_var is not None and self.theta_var <= self.p.converged_var
        if straight_ok and path_ok and var_ok:
            if self._stable_since is None:
                self._stable_since = t
            self.converged = (t - self._stable_since) >= self.p.stable_time
        else:
            self._stable_since = None
            self.converged = False

    # ------------------------------------------------------------------ 输出
    @property
    def direction(self):
        """直线方向（rad，[0, pi)）。"""
        return self.theta

    @property
    def direction_std(self):
        return None if self.theta_var is None else math.sqrt(self.theta_var)

    @property
    def is_straight(self):
        return self.straight_rms <= self.p.straight_residual_max

    @property
    def confidence(self):
        """0..1 软置信度：方向收敛程度 + 直线性 + 沿线散布的综合（供软增益/显示用）。"""
        if self.theta_var is None:
            return 0.0
        c_var = 1.0 - min(1.0, math.sqrt(self.theta_var) / math.sqrt(self.p.converged_var))
        c_straight = 1.0 - min(1.0, self.straight_rms / self.p.straight_residual_max)
        c_path = min(1.0, self.path_len / self.p.min_path_len)
        return max(0.0, min(1.0, 0.5 * c_var + 0.3 * c_straight + 0.2 * c_path))

    @property
    def locked(self):
        return self._locked
