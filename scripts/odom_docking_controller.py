#!/usr/bin/env python3
"""ROS 适配层：静止二维码目标的直线插入对接。

只负责订阅/发布和参数映射，控制逻辑全部在 `docking_algorithm.DockingAlgorithm`
里，方便离线仿真与单元测试。
"""

from dataclasses import fields
import math

from geometry_msgs.msg import Point, PoseStamped, Twist, TwistStamped
from nav_msgs.msg import Path
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, Float64MultiArray, String
from visualization_msgs.msg import Marker, MarkerArray

from docking_algorithm import (
    DockingAlgorithm,
    DockingParams,
    Pose2D,
    PoseFilter,
    clamp,
)


def yaw_from_quaternion(q):
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


class OdomDockingController(Node):
    def __init__(self):
        super().__init__('odom_docking_controller')

        # 控制参数：与 DockingParams 字段保持一致，逐一声明。
        defaults = DockingParams()
        for f in fields(defaults):
            self.declare_parameter(f.name, getattr(defaults, f.name))

        # 轮系 / 滤波 / 周期参数。
        self.wheel_radius = float(
            self.declare_parameter('wheel_radius', 0.254).value)
        self.wheel_track = float(
            self.declare_parameter('wheel_track', 0.60).value)
        self.max_wheel_rad_s = float(
            self.declare_parameter('max_wheel_rad_s', 8.0).value)
        self.control_period = float(
            self.declare_parameter('control_period', 0.05).value)
        self.status_log_period = float(
            self.declare_parameter('status_log_period', 0.25).value)
        pose_filter_window = int(
            self.declare_parameter('pose_filter_window', 10).value)
        pose_filter_min_samples = int(
            self.declare_parameter('pose_filter_min_samples', 3).value)

        values = {f.name: self.get_parameter(f.name).value
                  for f in fields(DockingParams)}
        self.params = DockingParams(**values)
        self.algo = DockingAlgorithm(self.params)
        self.pose_filter = PoseFilter(
            pose_filter_window, pose_filter_min_samples)
        # ego 位姿也做轻量滑动平均（窗口更小，减少延迟），压掉 yaw 的直通噪声。
        self.ego_pose_filter = PoseFilter(
            int(self.declare_parameter('ego_pose_filter_window', 5).value),
            int(self.declare_parameter('ego_pose_filter_min_samples', 3).value),
        )

        self.target = None
        self.target_twist = (0.0, 0.0)
        self.ego = None
        self.ego_yaw_rate = 0.0
        self.last_time = self.get_clock().now()

        self.path_pub = self.create_publisher(Path, '/planning/path', 5)
        self.marker_pub = self.create_publisher(
            MarkerArray, '/planning/markers', 5)
        self.wheel_pub = self.create_publisher(
            Float64MultiArray, '/wheel_cmd', 5)
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 5)
        self.status_pub = self.create_publisher(
            String, '/docking/status', 5)
        self.docked_pub = self.create_publisher(
            Bool, '/position_only/docked', 5)

        self.create_subscription(
            PoseStamped, '/hybrid_target/pose', self.on_target, 10)
        self.create_subscription(
            TwistStamped, '/hybrid_target/twist', self.on_target_twist, 10)
        self.create_subscription(
            PoseStamped, '/ego/pose', self.on_ego, 20)
        self.create_subscription(
            TwistStamped, '/ego/twist', self.on_ego_twist, 20)

        self.timer = self.create_timer(
            max(0.01, self.control_period), self.on_timer)
        self.get_logger().info(
            'Odom docking controller started: '
            f'desired_center_distance={self.params.desired_center_distance:.3f}')

    def on_target(self, msg):
        raw = Pose2D(
            float(msg.pose.position.x),
            float(msg.pose.position.y),
            yaw_from_quaternion(msg.pose.orientation),
        )
        # 采样平均去抖：静止目标位姿做窗口滑动平均，航向用圆平均。
        self.target = self.pose_filter.update(raw)

    def on_target_twist(self, msg):
        # 预留：当前只做静止目标，twist 暂不参与控制。
        self.target_twist = (
            float(msg.twist.linear.x),
            float(msg.twist.linear.y),
        )

    def on_ego(self, msg):
        raw = Pose2D(
            float(msg.pose.position.x),
            float(msg.pose.position.y),
            yaw_from_quaternion(msg.pose.orientation),
        )
        filt = self.ego_pose_filter.update(raw)
        self.ego = (filt.x, filt.y, filt.yaw)

    def on_ego_twist(self, msg):
        self.ego_yaw_rate = float(msg.twist.angular.z)

    def on_timer(self):
        now = self.get_clock().now()
        dt = clamp((now - self.last_time).nanoseconds * 1e-9, 1e-3, 0.20)
        self.last_time = now

        if self.target is None or self.ego is None:
            self.publish_command(0.0, 0.0)
            return

        ego = Pose2D(*self.ego)
        result = self.algo.update(
            ego, self.target, self.target_twist, self.ego_yaw_rate, dt)

        self.publish_command(result.linear, result.angular)
        self.publish_path_and_markers(now)
        self.publish_status(result)

    def publish_command(self, linear, angular):
        twist = Twist()
        twist.linear.x = linear
        twist.angular.z = angular
        self.cmd_vel_pub.publish(twist)

        left_linear = linear - angular * self.wheel_track / 2.0
        right_linear = linear + angular * self.wheel_track / 2.0
        left = clamp(
            left_linear / self.wheel_radius,
            -self.max_wheel_rad_s,
            self.max_wheel_rad_s,
        )
        right = clamp(
            right_linear / self.wheel_radius,
            -self.max_wheel_rad_s,
            self.max_wheel_rad_s,
        )
        self.wheel_pub.publish(Float64MultiArray(data=[left, right]))

    def publish_path_and_markers(self, stamp):
        dock = self.algo.dock
        standoff = self.algo.standoff
        ax, ay = self.algo.axis

        path = Path()
        path.header.stamp = stamp.to_msg()
        path.header.frame_id = 'odom'
        if self.algo.path:
            # 拼接后的完整轨迹（样条 + 直线尾段），逐点带航向。
            for pt in self.algo.path:
                pose = PoseStamped()
                pose.header = path.header
                pose.pose.position.x = pt.x
                pose.pose.position.y = pt.y
                pose.pose.orientation.z = math.sin(pt.yaw / 2.0)
                pose.pose.orientation.w = math.cos(pt.yaw / 2.0)
                path.poses.append(pose)
            guide = [(pt.x, pt.y) for pt in self.algo.path]
        else:
            # 纯追踪模式回退：固定导轨 standoff -> dock（沿轴线延伸一点便于观察）。
            guide = [
                (standoff.x, standoff.y),
                (dock.x, dock.y),
                (dock.x + 0.30 * ax, dock.y + 0.30 * ay),
            ]
            for x, y in guide:
                pose = PoseStamped()
                pose.header = path.header
                pose.pose.position.x = x
                pose.pose.position.y = y
                pose.pose.orientation.z = math.sin(self.algo.dock.yaw / 2.0)
                pose.pose.orientation.w = math.cos(self.algo.dock.yaw / 2.0)
                path.poses.append(pose)
        self.path_pub.publish(path)

        markers = MarkerArray()
        line = Marker()
        line.header = path.header
        line.ns = 'docking'
        line.id = 0
        line.type = Marker.LINE_STRIP
        line.action = Marker.ADD
        line.scale.x = 0.015
        line.color.r = 0.1
        line.color.g = 0.9
        line.color.b = 0.2
        line.color.a = 0.9
        line.pose.orientation.w = 1.0
        line.points = [Point(x=x, y=y, z=0.02) for x, y in guide]
        markers.markers.append(line)

        # 预瞄点
        carrot = Marker()
        carrot.header = path.header
        carrot.ns = 'docking'
        carrot.id = 1
        carrot.type = Marker.SPHERE
        carrot.action = Marker.ADD
        carrot.scale.x = carrot.scale.y = carrot.scale.z = 0.06
        carrot.color.r = 1.0
        carrot.color.g = 0.6
        carrot.color.b = 0.0
        carrot.color.a = 0.9
        carrot.pose.position.x = self.algo.carrot[0]
        carrot.pose.position.y = self.algo.carrot[1]
        carrot.pose.position.z = 0.02
        carrot.pose.orientation.w = 1.0
        markers.markers.append(carrot)
        self.marker_pub.publish(markers)

    def publish_status(self, result):
        ego_yaw = self.ego[2] if self.ego is not None else 0.0
        text = (
            f'{result.phase} remain={result.along_error:.3f} '
            f'lat={result.lateral_error:.3f} hdg={result.heading_error:.3f} '
            f'tyaw={self.algo.dock.yaw:.3f} eyaw={ego_yaw:.3f} '
            f'v={result.linear:.3f} w={result.angular:.3f}'
        )
        self.status_pub.publish(String(data=text))
        self.docked_pub.publish(Bool(data=self.algo.docked))
        self.get_logger().info(
            text, throttle_duration_sec=max(0.05, self.status_log_period))


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = OdomDockingController()
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
