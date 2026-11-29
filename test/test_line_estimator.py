"""line_estimator 的离线仿真测试（不依赖 ROS）。"""

import importlib.util
import math
import random
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "line_estimator.py"
SPEC = importlib.util.spec_from_file_location("line_estimator", SCRIPT)
LE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LE)


def _line_err(est, theta_true):
    return abs(LE.line_angle_diff(est.direction, theta_true))


def _feed_straight(est, theta_true, speed, duration, dt=0.05, pos_noise=0.005,
                   tag_noise=0.05, flip_pi=False, seed=1, feed_heading=True):
    """让目标沿 theta_true 匀速走 duration 秒，位置加噪，可选标签航向加噪/翻转。"""
    rng = random.Random(seed)
    x = 0.0
    y = 0.0
    t = 0.0
    for _ in range(int(duration / dt) + 1):
        x += speed * math.cos(theta_true) * dt
        y += speed * math.sin(theta_true) * dt
        t += dt
        est.add_position(x + rng.gauss(0.0, pos_noise),
                         y + rng.gauss(0.0, pos_noise), t)
        if feed_heading:
            tag = theta_true + rng.gauss(0.0, tag_noise)
            if flip_pi and rng.random() < 0.5:
                tag += math.pi
            est.add_heading(tag, t)
    return est


def test_fast_straight_converges():
    """快速直线目标：方向应精确收敛，直线性成立，converged。"""
    theta = 0.3
    est = _feed_straight(LE.LineEstimator(), theta, speed=0.3, duration=3.0)
    assert est.converged
    assert est.is_straight
    assert _line_err(est, theta) < 0.03
    assert est.direction_std is not None and est.direction_std < 0.04


def test_slow_straight_direction_still_reasonable():
    """慢目标速度方向噪声大，但标签航向兜底，方向仍落在真值附近（不要求 converged）。"""
    theta = 0.3
    est = _feed_straight(LE.LineEstimator(), theta, speed=0.08, duration=3.0)
    assert est.is_straight
    assert est.direction is not None
    assert _line_err(est, theta) < 0.10


def test_turning_target_not_straight():
    """持续拐弯的目标：直线性判断应为 False，不能 converged。"""
    est = LE.LineEstimator()
    rng = random.Random(1)
    x = 0.0
    y = 0.0
    yaw = 0.3
    t = 0.0
    dt = 0.05
    v = 0.3
    for _ in range(int(3.0 / dt) + 1):
        x += v * math.cos(yaw) * dt
        y += v * math.sin(yaw) * dt
        t += dt
        yaw += 1.5 * dt  # 持续大角速度拐弯
        est.add_position(x + rng.gauss(0.0, 0.005),
                         y + rng.gauss(0.0, 0.005), t)
        est.add_heading(yaw + rng.gauss(0.0, 0.05), t)
    assert not est.is_straight
    assert not est.converged


def test_static_target_does_not_converge():
    """静止目标（只有定位噪声）：不能把噪声当成路径，converged 保持 False。"""
    est = LE.LineEstimator()
    rng = random.Random(2)
    t = 0.0
    for _ in range(int(3.0 / 0.05) + 1):
        t += 0.05
        est.add_position(rng.gauss(0.0, 0.005), rng.gauss(0.0, 0.005), t)
        est.add_heading(0.3 + rng.gauss(0.0, 0.05), t)
    assert not est.converged
    # 沿线散布长度应远小于“真在动”的阈值，证明噪声没被累加成路径。
    assert est.path_len < est.p.min_path_len


def test_direction_stable_once_converged():
    """收敛后继续喂带噪点：方向不应明显漂移（抗抖）。"""
    theta = 0.3
    est = _feed_straight(LE.LineEstimator(), theta, speed=0.3, duration=3.0)
    assert est.converged
    d_before = est.direction
    _feed_straight(est, theta, speed=0.3, duration=1.0, seed=99)
    assert abs(LE.line_angle_diff(est.direction, d_before)) < 0.02


def test_tag_pi_flip_has_no_effect():
    """标签航向随机翻转 pi：直线方向空间自动消除翻转，方向仍应收敛到真值。"""
    theta = 0.3
    est = _feed_straight(LE.LineEstimator(), theta, speed=0.3, duration=3.0,
                         flip_pi=True)
    assert est.converged
    assert _line_err(est, theta) < 0.03


def test_velocity_only_fast_target_converges():
    """不喂标签航向，仅靠位置差分，快速目标也应能收敛（验证速度方向通道）。"""
    theta = 0.3
    est = _feed_straight(LE.LineEstimator(), theta, speed=0.5, duration=3.0,
                         feed_heading=False)
    assert est.converged
    assert _line_err(est, theta) < 0.03


def test_lock_freezes_direction():
    """lock() 后方向应完全冻结，不再随输入变化。"""
    theta = 0.3
    est = _feed_straight(LE.LineEstimator(), theta, speed=0.3, duration=3.0)
    est.lock()
    d = est.direction
    _feed_straight(est, theta + 0.5, speed=0.3, duration=1.0, seed=7)
    assert est.direction == d
