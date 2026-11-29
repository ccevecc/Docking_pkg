"""不带二维码的移动直线目标对接仿真。

匀速直线运动的目标 + 仿真自车，直接跑 odom_docking_controller 的控制算法，
验证移动直线目标对接（LineEstimator 的 LINE_TRACK -> 锁线 -> 匀速跟随），
把二维码定位这条链路排除掉。目标位姿已加 ArUco 量测级别的噪声。

默认场景：自车在目标正后方约 3 m 处，带横向偏差（ego_y）和航向偏差（ego_yaw），
直接追上去对齐，全程不倒车。

用法示例：
    ros2 launch Docking_pkg docking_moving_target.launch.py target_speed:=0.15
    加大横向/航向偏差：
    ros2 launch Docking_pkg docking_moving_target.launch.py \
        target_speed:=0.15 ego_y:=0.5 ego_yaw:=0.5
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    docking_share = get_package_share_directory("Docking_pkg")
    rviz_config = os.path.join(docking_share, "config", "docking.rviz")

    target_x0 = LaunchConfiguration("target_x0")
    target_y0 = LaunchConfiguration("target_y0")
    target_world_yaw = LaunchConfiguration("target_world_yaw")
    target_speed = LaunchConfiguration("target_speed")
    yaw_noise = LaunchConfiguration("yaw_noise")
    noise_scale = LaunchConfiguration("noise_scale")
    depth_noise_quad = LaunchConfiguration("depth_noise_quad")
    noise_tau = LaunchConfiguration("noise_tau")
    bias_tau = LaunchConfiguration("bias_tau")
    ego_x = LaunchConfiguration("ego_x")
    ego_y = LaunchConfiguration("ego_y")
    ego_yaw = LaunchConfiguration("ego_yaw")
    use_rviz = LaunchConfiguration("rviz")

    # 只模拟自车（/ego/pose、/ego/twist、odom->ego_base TF），不发布仿真目标。
    ego_simulator = Node(
        package="Docking_pkg",
        executable="demo_sim_node",
        name="demo_sim_node",
        output="screen",
        parameters=[
            {
                "sim.publish_qr": False,
                "sim.publish_simulated_target": False,
                "sim.ego_x": ego_x,
                "sim.ego_y": ego_y,
                "sim.ego_yaw": ego_yaw,
                "sim.wheel_radius": 0.254,
                "sim.wheel_track": 0.60,
                "sim.publish_hz": 50.0,
                "sim.measurement_noise_std": 0.001,
                "sim.velocity_noise_std": 0.005,
                "sim.body_length": 0.52,
                "sim.body_width": 0.45,
                "sim.body_height": 0.40,
                "sim.cone_bus": 0.08,
            }
        ],
    )

    # 匀速直线运动目标：发布和 hybrid_target_bridge 相同的三个话题。
    target = Node(
        package="Docking_pkg",
        executable="moving_target_publisher.py",
        name="moving_target_publisher",
        output="screen",
        parameters=[
            {
                "target_x0": target_x0,
                "target_y0": target_y0,
                "target_world_yaw": target_world_yaw,
                "target_speed": target_speed,
                "yaw_noise": yaw_noise,
                "noise_scale": noise_scale,
                "depth_noise_quad": depth_noise_quad,
                "noise_tau": noise_tau,
                "bias_tau": bias_tau,
                # 相机安装偏置（随自车）+ 距离相关噪声模型常数（见 moving_target_publisher.py）
                "ego_pose_topic": "/ego/pose",
                "camera_x": 0.35,
                "camera_y": 0.0,
                "camera_yaw": 0.0,
                "depth_noise_base": 0.003,
                "lateral_noise_base": 0.0005,
                "lateral_noise_ang": 0.001,
                "bias_scale": 0.5,
                "pose_topic": "/hybrid_target/pose",
                "twist_topic": "/hybrid_target/twist",
                "marker_topic": "/hybrid_target/markers",
                "frame_id": "odom",
            }
        ],
    )

    planner = Node(
        package="Docking_pkg",
        executable="odom_docking_controller.py",
        name="odom_docking_controller",
        output="screen",
        parameters=[
            {
                # 几何：dock = 目标中心 - desired_center_distance * 轴线
                "desired_center_distance": 0.52,
                "standoff_offset": 0.50,
                # APPROACH
                "approach_speed": 0.50,
                "align_entry_distance": 1.00,
                "lookahead_min": 0.32,
                "lookahead_max": 0.65,
                # ALIGN（rolling 为主，难情况原地回正）
                "align_roll_speed": 0.15,
                "align_lookahead": 0.12,
                "align_insert_distance": 0.55,
                "align_heading_tolerance": 0.02,
                "align_yaw_rate_tolerance": 0.04,
                "align_rolling_hold_cycles": 4,
                "align_handoff_drift_tolerance": 0.008,
                "align_inplace_heading_threshold": 0.50,
                # INSERT（固定直线，omega=0）
                "insert_speed": 0.06,
                "insert_stop_margin": 0.01,
                "insert_speed_gain": 1.2,
                "insert_abort_lateral": 0.03,
                "insert_abort_heading": 0.04,
                # DOCKED
                "dock_distance_tolerance": 0.015,
                "dock_lateral_tolerance": 0.015,
                "dock_heading_tolerance": 0.02,
                "dock_hold_cycles": 10,
                "release_distance": 0.05,
                "release_lateral": 0.04,
                "release_heading": 0.05,
                # 速度 / 加速度 / 增益
                "max_accel": 0.60,
                "max_decel": 0.80,
                "max_angular": 0.60,
                "max_angular_accel": 2.0,
                "heading_gain": 1.20,
                "yaw_rate_gain": 0.30,
                # 轮系 / 滤波 / 周期
                "wheel_radius": 0.254,
                "wheel_track": 0.60,
                "max_wheel_rad_s": 8.0,
                "control_period": 0.05,
                # 移动目标：目标位姿滤波器窗口调小，减小沿线滞后
                # （静态仿真用 10；移动目标 10 帧平均会在 0.15m/s 下落后约 5cm）。
                "pose_filter_window": 3,
                "pose_filter_min_samples": 3,
                # 轨迹拼接 + 滚动规划（100ms）
                "path_mode": "quintic",
                "planning_period": 0.10,
                "planning_delay": 0.02,
                "stitch_enabled": True,
                "max_pose_jump": 0.08,
                "max_yaw_jump": 0.15,
                # 平滑
                "ego_yaw_rate_filter_alpha": 0.25,
                "output_omega_filter_alpha": 0.35,
                "lookahead_filter_alpha": 0.40,
                "ego_pose_filter_window": 5,
                "ego_pose_filter_min_samples": 3,
                # 移动直线对接（LineEstimator）
                "use_line_estimator": True,
                "line_active_max_std": 0.08,
                "line_track_lateral": 0.04,
                "line_track_heading": 0.06,
                "line_track_entry_distance": 0.20,
                "moving_speed_margin": 0.02,
                "moving_speed_gain": 0.30,
            }
        ],
    )

    rviz = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="screen",
        arguments=["-d", rviz_config],
        condition=IfCondition(use_rviz),
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "target_x0",
                default_value="3.0",
                description="目标中心初始 X 坐标（自车正后方距离），单位 m",
            ),
            DeclareLaunchArgument(
                "target_y0",
                default_value="0.0",
                description="目标中心初始 Y 坐标，单位 m",
            ),
            DeclareLaunchArgument(
                "target_world_yaw",
                default_value="0.0",
                description="目标直线运动方向（朝向），单位 rad",
            ),
            DeclareLaunchArgument(
                "target_speed",
                default_value="0.15",
                description="目标匀速直线运动速度，单位 m/s",
            ),
            DeclareLaunchArgument(
                "yaw_noise",
                default_value="0.04",
                description="目标朝向（航向）噪声 std（rad），模拟 ArUco",
            ),
            DeclareLaunchArgument(
                "noise_scale",
                default_value="1.0",
                description="全局噪声倍率：0=无噪声，1=标称，2=加倍",
            ),
            DeclareLaunchArgument(
                "depth_noise_quad",
                default_value="0.002",
                description="深度噪声二次项系数（std=base+quad*r^2），单位 m/m^2",
            ),
            DeclareLaunchArgument(
                "noise_tau",
                default_value="0.20",
                description="快噪声相关时间（OU 过程），单位 s",
            ),
            DeclareLaunchArgument(
                "bias_tau",
                default_value="3.0",
                description="慢偏置相关时间（低频漂移），单位 s",
            ),
            DeclareLaunchArgument(
                "ego_x",
                default_value="0.0",
                description="自车初始 X 坐标，单位 m",
            ),
            DeclareLaunchArgument(
                "ego_y",
                default_value="0.3",
                description="自车初始 Y 坐标（横向偏差），单位 m",
            ),
            DeclareLaunchArgument(
                "ego_yaw",
                default_value="0.3",
                description="自车初始航向角（航向偏差），单位 rad",
            ),
            DeclareLaunchArgument(
                "rviz",
                default_value="true",
                description="是否启动 RViz",
            ),
            ego_simulator,
            target,
            planner,
            rviz,
        ]
    )
