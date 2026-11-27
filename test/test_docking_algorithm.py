"""docking_algorithm 核心的离线运动学仿真测试（不依赖 ROS）。"""

import importlib.util
import math
import random
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "docking_algorithm.py"
SPEC = importlib.util.spec_from_file_location("docking_algorithm", SCRIPT)
ALGO = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ALGO)


def simulate(ego, target, params=None, dt=0.05, max_time=120.0,
             noise=0.0, seed=1):
    params = params or ALGO.DockingParams()
    algo = ALGO.DockingAlgorithm(params)
    filt = ALGO.PoseFilter()
    rng = random.Random(seed)
    v = 0.0
    omega = 0.0
    phases_seen = []
    insert_omega = []
    inplace_cycles = 0
    result = None
    for _ in range(int(max_time / dt) + 1):
        tgt = target
        if noise > 0.0:
            tgt = ALGO.Pose2D(
                target.x + rng.gauss(0.0, noise),
                target.y + rng.gauss(0.0, noise),
                target.yaw + rng.gauss(0.0, noise * 0.3),
            )
        tgt = filt.update(tgt)
        result = algo.update(ego, tgt, (0.0, 0.0), omega, dt)
        if not phases_seen or phases_seen[-1] != result.phase:
            phases_seen.append(result.phase)
        if result.phase == ALGO.INSERT:
            insert_omega.append(result.angular)
        if (
            result.phase == ALGO.ALIGN
            and abs(result.heading_error) > params.align_inplace_heading_threshold
        ):
            inplace_cycles += 1
        v += ALGO.clamp(
            result.linear - v, -params.max_decel * dt, params.max_accel * dt)
        omega += ALGO.clamp(
            result.angular - omega,
            -params.max_angular_accel * dt,
            params.max_angular_accel * dt,
        )
        ego.x += v * math.cos(ego.yaw) * dt
        ego.y += v * math.sin(ego.yaw) * dt
        ego.yaw = ALGO.wrap_angle(ego.yaw + omega * dt)
        if result.phase == ALGO.DOCKED:
            break
    return result, phases_seen, insert_omega, inplace_cycles


def test_straight_behind_docks():
    ego = ALGO.Pose2D(0.0, 0.0, 0.0)
    target = ALGO.Pose2D(3.0, 0.0, 0.0)
    result, phases, _, _ = simulate(ego, target)
    assert result.phase == ALGO.DOCKED
    assert phases.index(ALGO.INSERT) < phases.index(ALGO.DOCKED)
    assert abs(result.lateral_error) < 1e-3
    assert abs(result.heading_error) < 0.02


def test_lateral_offset_docks_without_inplace_stop():
    ego = ALGO.Pose2D(0.0, 0.0, 0.0)
    target = ALGO.Pose2D(4.0, 1.0, 0.0)
    result, phases, _, inplace = simulate(ego, target)
    assert result.phase == ALGO.DOCKED
    assert abs(result.lateral_error) < 0.015
    assert abs(result.heading_error) < 0.03
    # 一般横向偏差场景不应触发原地转向。
    assert inplace == 0


def test_heading_offset_docks():
    ego = ALGO.Pose2D(0.0, 0.0, 0.5)
    target = ALGO.Pose2D(4.0, 0.0, 0.0)
    result, phases, _, _ = simulate(ego, target)
    assert result.phase == ALGO.DOCKED
    assert abs(result.lateral_error) < 0.015
    assert ALGO.INSERT in phases


def test_target_yaw_docks():
    ego = ALGO.Pose2D(0.0, 0.2, -0.65)
    target = ALGO.Pose2D(4.5, 1.1, 0.55)
    result, _, _, _ = simulate(ego, target)
    assert result.phase == ALGO.DOCKED
    assert abs(result.lateral_error) < 0.015
    assert abs(result.heading_error) < 0.03


def test_noise_robustness_with_pose_filter():
    ego = ALGO.Pose2D(0.0, 0.0, -0.5)
    target = ALGO.Pose2D(4.0, 1.0, 0.25)
    result, _, _, _ = simulate(ego, target, noise=0.003, seed=7)
    assert result.phase == ALGO.DOCKED
    assert abs(result.lateral_error) < 0.015


def test_insert_is_straight_line():
    ego = ALGO.Pose2D(0.0, 0.0, 0.0)
    target = ALGO.Pose2D(4.0, 1.0, 0.0)
    _, _, insert_omega, _ = simulate(ego, target)
    assert insert_omega
    # INSERT 阶段 omega 恒为 0（固定直线）。
    assert all(o == 0.0 for o in insert_omega)


def test_large_heading_aligns_in_place_before_insert():
    # 目标很近且初始航向偏很大：应在 INSERT 之前原地回正方向。
    ego = ALGO.Pose2D(0.0, 0.0, 1.5)
    target = ALGO.Pose2D(0.6, 0.0, 0.0)
    result, phases, _, inplace = simulate(ego, target)
    assert result.phase == ALGO.DOCKED
    assert inplace > 0
    assert phases.index(ALGO.ALIGN) < phases.index(ALGO.INSERT)


def test_too_close_with_lateral_offset_backs_up_then_docks():
    # 太近 + 横向偏差大：差速底盘无法原地消除横向误差、前进又没空间。
    # 应在冻结后开局就判定对接不了，立即后退拉开距离，而不是先走一段再倒车。
    ego = ALGO.Pose2D(0.0, 0.0, 0.0)
    target = ALGO.Pose2D(1.706, 0.646, 0.095)
    result, phases, _, _ = simulate(ego, target)
    assert result.phase == ALGO.DOCKED
    assert ALGO.BACK_UP in phases
    assert phases[0] == ALGO.BACK_UP  # 开局立即倒车，不先前进
    assert abs(result.lateral_error) < 0.015
    assert abs(result.heading_error) < 0.03


def test_pose_filter_averages_jitter():
    filt = ALGO.PoseFilter(window_size=10, min_samples=3)
    samples = []
    rng = random.Random(1)
    for _ in range(20):
        raw = ALGO.Pose2D(1.0 + rng.gauss(0.0, 0.05),
                          2.0 + rng.gauss(0.0, 0.05),
                          0.1 + rng.gauss(0.0, 0.05))
        samples.append(filt.update(raw))
    last = samples[-1]
    assert abs(last.x - 1.0) < 0.02
    assert abs(last.y - 2.0) < 0.02
    assert abs(ALGO.wrap_angle(last.yaw - 0.1)) < 0.02
