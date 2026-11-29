#!/usr/bin/env python3
"""发布一个匀速直线运动的目标位姿，用于不带二维码的移动目标对接仿真。

与 hybrid_target_bridge 输出同样的三个话题（pose / twist / markers），
直接喂给 odom_docking_controller，验证移动直线目标对接（LineEstimator 链路），
把二维码定位这条链路排除掉。

目标运动模型：固定方向 target_world_yaw、恒定速度 target_speed 的匀速直线。

相机装在自车上（订阅 /ego/pose，用自车实时位姿 + 安装偏置算相机位姿），
所以对接时相机离目标很近、噪声小；接近阶段（2~3 m）噪声才是厘米级，
这与真实对接一致。「感知输出」的噪声按真实 ArUco 特性建模：

  1. 随距离增大：深度方向 std ≈ depth_noise_base + depth_noise_quad * r^2，
     横向方向 std ≈ lateral_noise_base + lateral_noise_ang * r；
  2. 各向异性：深度（光轴）噪声远大于横向噪声；
  3. 时间相关：噪声是 Ornstein-Uhlenbeck（AR(1)）过程（低频漂移），
     再叠加一个更慢的偏置随机游走，而不是逐帧独立白噪。

噪声在 camera_link 帧里加（x=深度、y=横向），再转回 odom 发布。
真值路径 / 量测路径以 LINE_STRIP 画在 RViz 里，直观确认直线与噪声量级。

速度（twist）给真值：真实链路里速度由位置差分反推，这里先保持干净基线，
避免把位置噪声二阶放大进速度估计。
"""

import math
import random

import rclpy
from geometry_msgs.msg import Point, PoseStamped, TwistStamped
from rclpy.node import Node
from visualization_msgs.msg import Marker, MarkerArray


def rotate(x, y, angle):
    c = math.cos(angle)
    s = math.sin(angle)
    return c * x - s * y, s * x + c * y


def yaw_from_quaternion(q):
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


class OrnsteinUhlenbeck:
    """一阶 AR(1) 相关噪声：给定 dt 与平稳 std，产出低频相关的漂移。"""

    def __init__(self, rng, tau):
        self.rng = rng
        self.tau = max(1e-3, float(tau))
        self.state = 0.0
        self._init = False

    def step(self, dt, std):
        std = max(0.0, float(std))
        if not self._init:
            self.state = self.rng.gauss(0.0, std)
            self._init = True
            return self.state
        rho = math.exp(-dt / self.tau)
        innov = std * math.sqrt(max(0.0, 1.0 - rho * rho))
        self.state = rho * self.state + self.rng.gauss(0.0, innov)
        return self.state


class MovingTargetPublisher(Node):
    def __init__(self):
        super().__init__('moving_target_publisher')

        self.x0 = float(self.declare_parameter('target_x0', 2.5).value)
        self.y0 = float(self.declare_parameter('target_y0', 0.0).value)
        self.yaw = float(self.declare_parameter('target_world_yaw', 0.0).value)
        self.speed = float(self.declare_parameter('target_speed', 0.15).value)

        # 相机在自车上的安装偏置（与 hybrid_target_bridge 默认一致）：
        # 相对自车中心前向 camera_x、横向 camera_y、朝向 camera_yaw。
        self.camera_x = float(self.declare_parameter('camera_x', 0.35).value)
        self.camera_y = float(self.declare_parameter('camera_y', 0.0).value)
        self.camera_yaw = float(self.declare_parameter('camera_yaw', 0.0).value)
        self.ego_pose_topic = str(
            self.declare_parameter('ego_pose_topic', '/ego/pose').value)

        # 距离相关噪声模型：std(r) = base + quad/ang * r^(1|2)。
        self.depth_noise_base = float(
            self.declare_parameter('depth_noise_base', 0.003).value)
        self.depth_noise_quad = float(
            self.declare_parameter('depth_noise_quad', 0.002).value)
        self.lateral_noise_base = float(
            self.declare_parameter('lateral_noise_base', 0.0005).value)
        self.lateral_noise_ang = float(
            self.declare_parameter('lateral_noise_ang', 0.001).value)
        self.yaw_noise = float(self.declare_parameter('yaw_noise', 0.04).value)

        # 时间相关：快噪声相关时间 / 慢偏置相关时间 / 偏置幅值比例。
        self.noise_tau = float(self.declare_parameter('noise_tau', 0.20).value)
        self.bias_tau = float(self.declare_parameter('bias_tau', 3.0).value)
        self.bias_scale = float(self.declare_parameter('bias_scale', 0.5).value)
        # 全局噪声倍率：0 = 干净，1 = 标称，2 = 加倍。
        self.noise_scale = float(self.declare_parameter('noise_scale', 1.0).value)

        seed = int(self.declare_parameter('noise_seed', 1).value)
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
        path_max = int(self.declare_parameter('path_max_points', 600).value)
        publish_hz = float(self.declare_parameter('publish_hz', 30.0).value)

        # seed < 0：用系统熵，每次运行噪声不同；否则固定 seed 可复现。
        self.rng = random.Random(None if seed < 0 else seed)

        self.pose_pub = self.create_publisher(PoseStamped, self.pose_topic, 5)
        self.twist_pub = self.create_publisher(
            TwistStamped, self.twist_topic, 5)
        self.marker_pub = self.create_publisher(
            MarkerArray, self.marker_topic, 5)
        self.timer = self.create_timer(1.0 / publish_hz, self.on_timer)
        self.create_subscription(
            PoseStamped, self.ego_pose_topic, self.on_ego_pose, 20)

        self._t0 = self.get_clock().now()
        self._last_t = 0.0
        self._ego_pose = None      # (x, y, yaw)，自车位姿；未收到前用原点
        self._path = []            # 真值路径 (x, y)
        self._meas_path = []       # 量测（带噪）路径 (x, y)
        self._path_max = max(2, path_max)

        # 每个通道一个 OU：快噪声 + 慢偏置。
        self._ou_depth = OrnsteinUhlenbeck(self.rng, self.noise_tau)
        self._ou_lateral = OrnsteinUhlenbeck(self.rng, self.noise_tau)
        self._ou_yaw = OrnsteinUhlenbeck(self.rng, self.noise_tau)
        self._bias_depth = OrnsteinUhlenbeck(self.rng, self.bias_tau)
        self._bias_lateral = OrnsteinUhlenbeck(self.rng, self.bias_tau)
        self._bias_yaw = OrnsteinUhlenbeck(self.rng, self.bias_tau)

        self.get_logger().info(
            f'移动目标: x0={self.x0:.3f} y0={self.y0:.3f} yaw={self.yaw:.3f} '
            f'speed={self.speed:.3f} seed={seed}')
        self.get_logger().info(
            f'相机(随自车): offset=({self.camera_x:.3f},{self.camera_y:.3f}) '
            f'yaw={self.camera_yaw:.3f}  ego_topic={self.ego_pose_topic}')
        self.get_logger().info(
            f'噪声(scale={self.noise_scale:.2f}, tau={self.noise_tau:.2f}s, '
            f'bias_tau={self.bias_tau:.1f}s): 深度std=base+{self.depth_noise_quad}*r^2, '
            f'横向std=base+{self.lateral_noise_ang}*r, 航向std={self.yaw_noise:.3f}rad')

    def on_ego_pose(self, msg):
        p = msg.pose.position
        if not all(math.isfinite(v) for v in (p.x, p.y)):
            return
        self._ego_pose = (
            p.x, p.y, yaw_from_quaternion(msg.pose.orientation))

    def _camera_world(self):
        # 相机世界位姿 = 自车世界位姿 * 安装偏置（ego 未收到时退化到原点）。
        if self._ego_pose is None:
            ex, ey, eyaw = 0.0, 0.0, 0.0
        else:
            ex, ey, eyaw = self._ego_pose
        ox, oy = rotate(self.camera_x, self.camera_y, eyaw)
        return ex + ox, ey + oy, eyaw + self.camera_yaw

    def on_timer(self):
        now = self.get_clock().now()
        t = (now - self._t0).nanoseconds / 1e9
        dt = t - self._last_t
        self._last_t = t
        if dt <= 0.0:
            dt = 1.0 / 30.0

        # 真值：匀速直线。
        xt = self.x0 + self.speed * math.cos(self.yaw) * t
        yt = self.y0 + self.speed * math.sin(self.yaw) * t
        yaw_true = self.yaw

        # 转到 camera_link 帧：depth=光轴方向（前），lateral=横向（左）。
        cwx, cwy, cwyaw = self._camera_world()
        dx = xt - cwx
        dy = yt - cwy
        depth, lateral = rotate(dx, dy, -cwyaw)

        # 距离相关 std（相机帧内）。
        r = max(1e-3, abs(depth))
        depth_std = self.depth_noise_base + self.depth_noise_quad * r * r
        lateral_std = self.lateral_noise_base + self.lateral_noise_ang * r
        s = self.noise_scale

        # 快相关噪声 + 慢偏置，量级随距离变化。
        depth_meas = depth + s * (
            self._ou_depth.step(dt, depth_std)
            + self._bias_depth.step(dt, self.bias_scale * depth_std))
        lateral_meas = lateral + s * (
            self._ou_lateral.step(dt, lateral_std)
            + self._bias_lateral.step(dt, self.bias_scale * lateral_std))
        yaw_meas = yaw_true + s * (
            self._ou_yaw.step(dt, self.yaw_noise)
            + self._bias_yaw.step(dt, self.bias_scale * self.yaw_noise))
        yaw_meas = math.atan2(math.sin(yaw_meas), math.cos(yaw_meas))

        # 转回 odom。
        dx_meas, dy_meas = rotate(depth_meas, lateral_meas, cwyaw)
        x_meas = cwx + dx_meas
        y_meas = cwy + dy_meas

        pose = PoseStamped()
        pose.header.stamp = now.to_msg()
        pose.header.frame_id = self.frame_id
        pose.pose.position.x = x_meas
        pose.pose.position.y = y_meas
        pose.pose.position.z = 0.0
        pose.pose.orientation.z = math.sin(yaw_meas / 2.0)
        pose.pose.orientation.w = math.cos(yaw_meas / 2.0)
        self.pose_pub.publish(pose)

        twist = TwistStamped()
        twist.header = pose.header
        twist.twist.linear.x = self.speed * math.cos(self.yaw)
        twist.twist.linear.y = self.speed * math.sin(self.yaw)
        self.twist_pub.publish(twist)

        self._publish_marker(now, xt, yt, yaw_true, x_meas, y_meas)

    def _publish_marker(self, now, xt, yt, yaw_true, x_meas, y_meas):
        markers = MarkerArray()

        cube = Marker()
        cube.header.stamp = now.to_msg()
        cube.header.frame_id = self.frame_id
        cube.ns = 'target'
        cube.id = 0
        cube.type = Marker.CUBE
        cube.action = Marker.ADD
        cube.pose.position.x = xt
        cube.pose.position.y = yt
        cube.pose.position.z = self.height / 2.0
        cube.pose.orientation.z = math.sin(yaw_true / 2.0)
        cube.pose.orientation.w = math.cos(yaw_true / 2.0)
        cube.scale.x = self.length
        cube.scale.y = self.width
        cube.scale.z = self.height
        cube.color.r = 0.90
        cube.color.g = 0.25
        cube.color.b = 0.20
        cube.color.a = 0.90
        markers.markers.append(cube)

        # 真值路径线：直观确认目标走的是直线。
        self._path.append((xt, yt))
        if len(self._path) > self._path_max:
            self._path = self._path[-self._path_max:]
        if len(self._path) >= 2:
            path = Marker()
            path.header = cube.header
            path.ns = 'target_path'
            path.id = 1
            path.type = Marker.LINE_STRIP
            path.action = Marker.ADD
            path.scale.x = 0.02
            path.color.r = 0.90
            path.color.g = 0.55
            path.color.b = 0.10
            path.color.a = 0.70
            for px, py in self._path:
                path.points.append(Point(x=px, y=py, z=0.02))
            markers.markers.append(path)

        # 量测（带噪）路径线：直接看到噪声的大小与漂移。
        self._meas_path.append((x_meas, y_meas))
        if len(self._meas_path) > self._path_max:
            self._meas_path = self._meas_path[-self._path_max:]
        if len(self._meas_path) >= 2:
            mpath = Marker()
            mpath.header = cube.header
            mpath.ns = 'target_meas'
            mpath.id = 2
            mpath.type = Marker.LINE_STRIP
            mpath.action = Marker.ADD
            mpath.scale.x = 0.012
            mpath.color.r = 0.20
            mpath.color.g = 0.70
            mpath.color.b = 0.95
            mpath.color.a = 0.90
            for px, py in self._meas_path:
                mpath.points.append(Point(x=px, y=py, z=0.03))
            markers.markers.append(mpath)

        self.marker_pub.publish(markers)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = MovingTargetPublisher()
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
