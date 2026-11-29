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


def _run_quintic(ego, target, params=None, dt=0.05, max_time=120.0,
                 ego_pos_noise=0.0, ego_yaw_noise=0.0, omega_noise=0.0, seed=1):
    """quintic 模式闭环仿真：给 ego 测量加噪声，返回 (algo, result, phases, ang_hist)。"""
    params = params or ALGO.DockingParams(path_mode='quintic')
    algo = ALGO.DockingAlgorithm(params)
    filt = ALGO.PoseFilter()
    rng = random.Random(seed)
    v = 0.0
    omega = 0.0
    result = None
    phases = []
    ang_hist = []
    for _ in range(int(max_time / dt) + 1):
        tgt = filt.update(target)
        meas = ALGO.Pose2D(
            ego.x + rng.gauss(0.0, ego_pos_noise),
            ego.y + rng.gauss(0.0, ego_pos_noise),
            ego.yaw + rng.gauss(0.0, ego_yaw_noise),
        )
        result = algo.update(
            meas, tgt, (0.0, 0.0), omega + rng.gauss(0.0, omega_noise), dt)
        if not phases or phases[-1] != result.phase:
            phases.append(result.phase)
        ang_hist.append(result.angular)
        v += ALGO.clamp(result.linear - v,
                        -params.max_decel * dt, params.max_accel * dt)
        omega += ALGO.clamp(result.angular - omega,
                            -params.max_angular_accel * dt,
                            params.max_angular_accel * dt)
        ego.x += v * math.cos(ego.yaw) * dt
        ego.y += v * math.sin(ego.yaw) * dt
        ego.yaw = ALGO.wrap_angle(ego.yaw + omega * dt)
        if result.phase == ALGO.DOCKED:
            break
    return algo, result, phases, ang_hist


def test_quintic_tail_is_straight_along_axis():
    """路径最后一段必须沿目标轴线直线（曲率 0、航向=轴线）。"""
    params = ALGO.DockingParams(path_mode='quintic')
    algo = ALGO.DockingAlgorithm(params)
    ego = ALGO.Pose2D(0.0, 0.5, -0.3)
    target = ALGO.Pose2D(4.0, 0.0, 0.0)
    for _ in range(3):
        algo.update(ego, target, (0.0, 0.0), 0.0, 0.05)
    path = algo.path
    assert path is not None and len(path) > 10
    ax, ay = algo.axis
    tail = path[-10:]
    for a, b in zip(tail, tail[1:]):
        assert abs(ax * (b.y - a.y) - ay * (b.x - a.x)) < 1e-6
        assert abs(ALGO.wrap_angle(a.yaw - algo.dock.yaw)) < 1e-6


def test_quintic_docks_with_ego_noise():
    ego = ALGO.Pose2D(0.0, 0.0, 0.0)
    target = ALGO.Pose2D(4.0, 0.0, 0.0)
    _, result, phases, _ = _run_quintic(
        ego, target, ego_pos_noise=0.001, ego_yaw_noise=0.004,
        omega_noise=0.0025, seed=5)
    assert result.phase == ALGO.DOCKED
    assert abs(result.lateral_error) < 0.015
    assert abs(result.heading_error) < 0.03


def test_quintic_stitch_disabled_still_docks():
    """stitch_enabled=False 应回退到修改前行为，仍能完成对接。"""
    params = ALGO.DockingParams(path_mode='quintic', stitch_enabled=False)
    ego = ALGO.Pose2D(0.0, 0.0, 0.0)
    target = ALGO.Pose2D(4.0, 0.0, 0.0)
    _, result, phases, _ = _run_quintic(ego, target, params=params)
    assert result.phase == ALGO.DOCKED


def test_quintic_path_is_continuous():
    """拼接后的轨迹弧长单调递增，采样点无跳变（无 teleport）。"""
    algo, _, _, _ = _run_quintic(
        ALGO.Pose2D(0.0, 0.8, -0.2), ALGO.Pose2D(4.0, 0.0, 0.0),
        ego_pos_noise=0.002, ego_yaw_noise=0.004, omega_noise=0.0025, seed=4)
    path = algo.path
    assert path is not None and len(path) > 10
    assert all(b.s >= a.s for a, b in zip(path, path[1:]))
    for a, b in zip(path, path[1:]):
        assert math.hypot(b.x - a.x, b.y - a.y) < 0.1


def test_quintic_backup_then_spline_rolls():
    """quintic 模式『太近 + 横向大』开局：应先倒车，随后真正进入 SPLINE 滚动规划。

    SPLINE 必须持续多个控制周期（滚动规划真正跑起来），而不是倒过头跳过样条。
    这对应实车日志里 BACK_UP -> ALIGN 直接把 SPLINE 空跳过去的问题。
    """
    params = ALGO.DockingParams(path_mode='quintic')
    algo = ALGO.DockingAlgorithm(params)
    filt = ALGO.PoseFilter()
    ego = ALGO.Pose2D(0.0, 0.0, 0.0)
    target = ALGO.Pose2D(1.706, 0.646, 0.095)
    v = 0.0
    omega = 0.0
    result = None
    phases = []
    max_spline_run = 0
    cur_spline_run = 0
    for _ in range(int(120.0 / 0.05) + 1):
        tgt = filt.update(target)
        result = algo.update(ego, tgt, (0.0, 0.0), omega, 0.05)
        if not phases or phases[-1] != result.phase:
            phases.append(result.phase)
        if result.phase == ALGO.SPLINE:
            cur_spline_run += 1
            max_spline_run = max(max_spline_run, cur_spline_run)
        else:
            cur_spline_run = 0
        v += ALGO.clamp(result.linear - v,
                        -params.max_decel * 0.05, params.max_accel * 0.05)
        omega += ALGO.clamp(result.angular - omega,
                            -params.max_angular_accel * 0.05,
                            params.max_angular_accel * 0.05)
        ego.x += v * math.cos(ego.yaw) * 0.05
        ego.y += v * math.sin(ego.yaw) * 0.05
        ego.yaw = ALGO.wrap_angle(ego.yaw + omega * 0.05)
        if result.phase == ALGO.DOCKED:
            break
    assert result.phase == ALGO.DOCKED
    assert phases[0] == ALGO.BACK_UP
    assert ALGO.SPLINE in phases
    # SPLINE 至少持续 8 个控制周期（0.4s），证明滚动规划真正发生而非 1 帧被跳过。
    assert max_spline_run >= 8


def _run_moving(ego0, target0, v_t, theta, params=None, dt=0.05, max_time=60.0,
                ego_pos_noise=0.0, ego_yaw_noise=0.0, omega_noise=0.0,
                target_pos_noise=0.0, target_yaw_noise=0.0, seed=1,
                dock_hold=30):
    """移动目标闭环仿真：目标沿 theta 匀速直线移动，自车追上并保持队形。

    目标观测直接加噪（不再用静态 PoseFilter 平均，避免移动目标引入滞后）。
    返回 (algo, result, phases, ego, target, v)。
    """
    params = params or ALGO.DockingParams(path_mode='quintic')
    algo = ALGO.DockingAlgorithm(params)
    rng = random.Random(seed)
    v = 0.0
    omega = 0.0
    ego = ALGO.Pose2D(ego0.x, ego0.y, ego0.yaw)
    target = ALGO.Pose2D(target0.x, target0.y, theta)
    result = None
    phases = []
    docked_cycles = 0
    for _ in range(int(max_time / dt) + 1):
        target.x += v_t * math.cos(theta) * dt
        target.y += v_t * math.sin(theta) * dt
        target.yaw = theta
        tgt = ALGO.Pose2D(
            target.x + rng.gauss(0.0, target_pos_noise),
            target.y + rng.gauss(0.0, target_pos_noise),
            theta + rng.gauss(0.0, target_yaw_noise),
        )
        twist = (v_t * math.cos(theta), v_t * math.sin(theta))
        meas = ALGO.Pose2D(
            ego.x + rng.gauss(0.0, ego_pos_noise),
            ego.y + rng.gauss(0.0, ego_pos_noise),
            ego.yaw + rng.gauss(0.0, ego_yaw_noise),
        )
        result = algo.update(
            meas, tgt, twist, omega + rng.gauss(0.0, omega_noise), dt)
        if not phases or phases[-1] != result.phase:
            phases.append(result.phase)
        v += ALGO.clamp(result.linear - v,
                        -params.max_decel * dt, params.max_accel * dt)
        omega += ALGO.clamp(result.angular - omega,
                            -params.max_angular_accel * dt,
                            params.max_angular_accel * dt)
        ego.x += v * math.cos(ego.yaw) * dt
        ego.y += v * math.sin(ego.yaw) * dt
        ego.yaw = ALGO.wrap_angle(ego.yaw + omega * dt)
        if result.phase == ALGO.DOCKED:
            docked_cycles += 1
            if docked_cycles >= dock_hold:
                break
    return algo, result, phases, ego, target, v


def test_moving_straight_target_docks_and_holds():
    """匀速直线移动目标：自车应追上、贴线、在目标后方保持队形。"""
    v_t = 0.15
    theta = 0.0
    params = ALGO.DockingParams(
        path_mode='quintic', insert_speed_diff=0.02, insert_distance=0.20)
    algo, result, phases, ego, target, v = _run_moving(
        ALGO.Pose2D(0.0, 0.3, 0.0), ALGO.Pose2D(2.5, 0.0, 0.0),
        v_t, theta, params=params,
        target_pos_noise=0.003, target_yaw_noise=0.05, seed=3,
    )
    assert result.phase == ALGO.DOCKED
    assert ALGO.SPLINE in phases
    assert ALGO.LINE_TRACK in phases
    # 直线估计确实被启用并锁定。
    assert algo._line_active
    assert algo._line_est.locked
    # 队形：自车应在目标中心后方 desired_center_distance 处、贴线、航向一致。
    gap = math.hypot(target.x - ego.x, target.y - ego.y)
    assert abs(gap - params.desired_center_distance) < 0.06
    assert abs(ego.y - target.y) < 0.04
    assert abs(ALGO.wrap_angle(ego.yaw - theta)) < 0.06
    # 速度匹配目标速度。
    assert abs(v - v_t) < 0.05


def test_static_target_still_freezes_and_does_not_use_line():
    """静止目标：不得启用直线跟踪（line_active 恒 False），走原有锁死路径。"""
    params = ALGO.DockingParams(path_mode='quintic')
    algo = ALGO.DockingAlgorithm(params)
    ego = ALGO.Pose2D(0.0, 0.0, 0.0)
    target = ALGO.Pose2D(4.0, 0.0, 0.0)
    for _ in range(60):
        algo.update(ego, target, (0.0, 0.0), 0.0, 0.05)
    assert algo._line_active is False
    assert algo._line_est.locked is False


def test_static_docking_with_realistic_ou_yaw_noise_docks():
    """回归：静止目标航向带 OU 相关噪声（~0.04 rad）不应让 ALIGN 打转死循环。

    真实 ArUco 航向噪声是时间相关的（快 OU tau=0.2s + 慢偏置 tau=3s），
    10 样本滑动平均压不掉它；修复前 dock.yaw 抖动、heading 卡在 ~0.07 进不了
    INSERT，触发 BACK_UP 死循环。修复后航向“可信直线”低通收敛，正常 DOCKED。
    """

    class OU:
        def __init__(self, rng, tau):
            self.rng = rng
            self.tau = max(1e-3, tau)
            self.state = 0.0
            self._init = False

        def step(self, dt, std):
            std = max(0.0, std)
            if not self._init:
                self.state = self.rng.gauss(0.0, std)
                self._init = True
                return self.state
            rho = math.exp(-dt / self.tau)
            innov = std * math.sqrt(max(0.0, 1.0 - rho * rho))
            self.state = rho * self.state + self.rng.gauss(0.0, innov)
            return self.state

    params = ALGO.DockingParams(path_mode='quintic', use_line_estimator=False)
    algo = ALGO.DockingAlgorithm(params)
    filt = ALGO.PoseFilter(window_size=10, min_samples=3)
    rng = random.Random(1)
    ou_yaw = OU(rng, 0.20)
    bias_yaw = OU(rng, 3.0)
    ego = ALGO.Pose2D(0.0, 0.0, 0.0)
    target = ALGO.Pose2D(4.0, 0.0, 0.0)
    v = 0.0
    omega = 0.0
    result = None
    phases = []
    dt = 0.05
    for _ in range(int(120.0 / dt) + 1):
        yaw_noise = ou_yaw.step(dt, 0.04) + bias_yaw.step(dt, 0.5 * 0.04)
        tgt = ALGO.Pose2D(
            target.x + rng.gauss(0.0, 0.003),
            target.y + rng.gauss(0.0, 0.003),
            target.yaw + yaw_noise,
        )
        tgt = filt.update(tgt)
        result = algo.update(ego, tgt, (0.0, 0.0), omega, dt)
        if not phases or phases[-1] != result.phase:
            phases.append(result.phase)
        v += ALGO.clamp(result.linear - v,
                        -params.max_decel * dt, params.max_accel * dt)
        omega += ALGO.clamp(result.angular - omega,
                            -params.max_angular_accel * dt,
                            params.max_angular_accel * dt)
        ego.x += v * math.cos(ego.yaw) * dt
        ego.y += v * math.sin(ego.yaw) * dt
        ego.yaw = ALGO.wrap_angle(ego.yaw + omega * dt)
        if result.phase == ALGO.DOCKED:
            break
    assert result.phase == ALGO.DOCKED
    assert ALGO.INSERT in phases


def test_moving_target_with_heading_offset_recovers_from_backup():
    """移动直线目标 + 初始横向/航向偏差：应从 BACK_UP 恢复并完成对接（回归）。

    初始五次样条因航向偏差过弯不可行会先 BACK_UP；倒车应回正航向、拉开距离后
    重新走 SPLINE -> LINE_TRACK -> INSERT(锁线) -> DOCKED，而不是原地打转。
    """
    v_t = 0.15
    theta = 0.0
    params = ALGO.DockingParams(
        path_mode='quintic', insert_speed_diff=0.02, insert_distance=0.20)
    algo, result, phases, ego, target, v = _run_moving(
        ALGO.Pose2D(0.0, 0.3, 0.3), ALGO.Pose2D(2.5, 0.0, 0.0),
        v_t, theta, params=params,
        target_pos_noise=0.003, target_yaw_noise=0.05, seed=3,
    )
    assert result.phase == ALGO.DOCKED
    assert ALGO.BACK_UP in phases
    assert ALGO.SPLINE in phases
    assert ALGO.LINE_TRACK in phases
    gap = math.hypot(target.x - ego.x, target.y - ego.y)
    assert abs(gap - params.desired_center_distance) < 0.06
    assert abs(ego.y - target.y) < 0.04
    assert abs(ALGO.wrap_angle(ego.yaw - theta)) < 0.06
    assert abs(v - v_t) < 0.05
