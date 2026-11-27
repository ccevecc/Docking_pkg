#!/usr/bin/env python3
"""发布一个固定的静止目标位姿，用于不带二维码的对接闭环仿真。

与 hybrid_target_bridge 输出同样的三个话题（pose / twist / markers），
这样 odom_docking_controller 可以不加任何改动地直接跑，纯粹验证控制算法，
把二维码定位这条链路排除掉。
"""

import math

import rclpy
from geometry_msgs.msg import PoseStamped, TwistStamped
from rclpy.node import Node
from visualization_msgs.msg import Marker, MarkerArray


class StaticTargetPublisher(Node):
    def __init__(self):
        super().__init__('static_target_publisher')

        self.x = float(self.declare_parameter('x', 4.0).value)
        self.y = float(self.declare_parameter('y', 0.0).value)
        self.yaw = float(self.declare_parameter('yaw', 0.0).value)
        self.pose_topic = str(
            self.declare_parameter('pose_topic', '/hybrid_target/pose').value)
        self.twist_topic = str(
            self.declare_parameter('twist_topic', '/hybrid_target/twist').value)
        self.marker_topic = str(
            self.declare_parameter(
                'marker_topic', '/hybrid_target/markers').value)
        self.frame_id = str(self.declare_parameter('frame_id', 'odom').value)
        self.length = float(self.declare_parameter('length', 0.52).value)
        self.width = float(self.declare_parameter('width', 0.45).value)
        self.height = float(self.declare_parameter('height', 0.40).value)
        publish_hz = float(self.declare_parameter('publish_hz', 30.0).value)

        self.pose_pub = self.create_publisher(PoseStamped, self.pose_topic, 5)
        self.twist_pub = self.create_publisher(
            TwistStamped, self.twist_topic, 5)
        self.marker_pub = self.create_publisher(
            MarkerArray, self.marker_topic, 5)
        self.timer = self.create_timer(1.0 / publish_hz, self.on_timer)
        self.get_logger().info(
            f'静态目标: x={self.x:.3f} y={self.y:.3f} yaw={self.yaw:.3f}')

    def on_timer(self):
        now = self.get_clock().now()

        pose = PoseStamped()
        pose.header.stamp = now.to_msg()
        pose.header.frame_id = self.frame_id
        pose.pose.position.x = self.x
        pose.pose.position.y = self.y
        pose.pose.position.z = 0.0
        pose.pose.orientation.z = math.sin(self.yaw / 2.0)
        pose.pose.orientation.w = math.cos(self.yaw / 2.0)
        self.pose_pub.publish(pose)

        twist = TwistStamped()
        twist.header = pose.header
        self.twist_pub.publish(twist)

        marker = Marker()
        marker.header = pose.header
        marker.ns = 'target'
        marker.id = 0
        marker.type = Marker.CUBE
        marker.action = Marker.ADD
        marker.pose.position.x = self.x
        marker.pose.position.y = self.y
        marker.pose.position.z = self.height / 2.0
        marker.pose.orientation = pose.pose.orientation
        marker.scale.x = self.length
        marker.scale.y = self.width
        marker.scale.z = self.height
        marker.color.r = 0.90
        marker.color.g = 0.25
        marker.color.b = 0.20
        marker.color.a = 0.90
        self.marker_pub.publish(MarkerArray(markers=[marker]))


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = StaticTargetPublisher()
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
