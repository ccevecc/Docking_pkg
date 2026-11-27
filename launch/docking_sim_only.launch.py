"""不带二维码的对接闭环仿真。

固定目标位姿 + 仿真自车，直接跑 odom_docking_controller 的控制算法，
用来单独验证“接近 -> 直线插入 -> 对接”是否正常，把二维码定位链路排除掉。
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

    target_x = LaunchConfiguration("target_x")
    target_y = LaunchConfiguration("target_y")
    target_yaw = LaunchConfiguration("target_yaw")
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
                "sim.ego_x": 0.0,
                "sim.ego_y": 0.0,
                "sim.ego_yaw": 0.0,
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

    # 固定静止目标：发布和 hybrid_target_bridge 相同的三个话题。
    target = Node(
        package="Docking_pkg",
        executable="static_target_publisher.py",
        name="static_target_publisher",
        output="screen",
        parameters=[
            {
                "x": target_x,
                "y": target_y,
                "yaw": target_yaw,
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
                "pose_filter_window": 10,
                "pose_filter_min_samples": 3,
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
                "target_x",
                default_value="4.0",
                description="目标中心在 odom 中的 X 坐标，单位 m",
            ),
            DeclareLaunchArgument(
                "target_y",
                default_value="0.0",
                description="目标中心在 odom 中的 Y 坐标，单位 m",
            ),
            DeclareLaunchArgument(
                "target_yaw",
                default_value="0.0",
                description="目标朝向（轴线方向），单位 rad",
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
