"""ROS interface for the same mission and learned control as the desktop."""

import math
from pathlib import Path

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
from nav_msgs.msg import Path as ROSPath
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

from .facility import START
from .mission import Mission, wrap
from .policy_node import yaw_from_q


class MissionNode(Node):
    def __init__(self):
        super().__init__("cleaning_mission")
        mode = self.declare_parameter("local_policy", "ppo").value
        self.task = Mission(Path(get_package_share_directory("cleaning_slam")), mode)
        self.scan = self.odom = self.reference = None
        self.cmd = self.create_publisher(Twist, "/cmd_vel", 10)
        self.status = self.create_publisher(String, "/mission/status", 10)
        self.route = self.create_publisher(ROSPath, "/mission/route", 10)
        self.targets = self.create_publisher(MarkerArray, "/mission/targets", 10)
        self.create_subscription(
            LaserScan, "/scan", self.on_scan, qos_profile_sensor_data
        )
        self.create_subscription(
            Odometry, "/odom", self.on_odom, qos_profile_sensor_data
        )
        self.last_state = None
        self.create_timer(0.1, self.run)

    def on_scan(self, msg):
        self.scan = (self.get_clock().now(), msg)

    def on_odom(self, msg):
        p = msg.pose.pose.position
        yaw = yaw_from_q(msg.pose.pose.orientation)
        if not all(math.isfinite(v) for v in (p.x, p.y, yaw)):
            self.odom = None
            return
        if self.reference is None:
            # Gazebo's wheel odometry can start at (0,0) or at the spawn.
            self.reference = (p.x, p.y, yaw)
            self.started = self.get_clock().now()
        self.odom = (self.get_clock().now(), msg)

    def point(self, x, y):
        x0, y0, a = self.reference
        dx, dy = x - START[0], y - START[1]
        pose = PoseStamped()
        pose.header.frame_id = "odom"
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x = float(x0 + math.cos(a) * dx - math.sin(a) * dy)
        pose.pose.position.y = float(y0 + math.sin(a) * dx + math.cos(a) * dy)
        pose.pose.position.z = 0.04
        pose.pose.orientation.w = 1.0
        return pose

    def rviz(self, p):
        path = ROSPath()
        path.header.frame_id = "odom"
        path.header.stamp = self.get_clock().now().to_msg()
        path.poses = [self.point(*q) for q in [p, *self.task.route]]
        self.route.publish(path)
        markers = MarkerArray()
        for i, job in enumerate(self.task.jobs):
            m = Marker()
            msg = self.point(*job)
            m.header = msg.header
            m.pose = msg.pose
            m.id = i
            m.ns = "mission"
            m.type = Marker.CYLINDER
            m.scale.x = m.scale.y = 0.33
            m.scale.z = 0.04
            m.color.a = 0.85
            if i < self.task.index or self.task.state == "DOCKED":
                m.color.g = 0.97
            elif i == self.task.index:
                m.color.r = 1.0
                m.color.g = 0.55
            else:
                m.color.b = 1.0
                m.color.g = 0.7
            markers.markers.append(m)
        self.targets.publish(markers)

    def run(self):
        now = self.get_clock().now()
        if any(
            item is None or not 0 <= (now - item[0]).nanoseconds <= 500000000
            for item in (self.odom, self.scan)
        ):
            self.cmd.publish(Twist())
            self.get_logger().warn(
                "Holding for /scan and /odom", throttle_duration_sec=3.0
            )
            return
        if (now - self.started).nanoseconds > 240e9 and not self.task.done:
            self.task.state = "TIME LIMIT"
        scan = self.scan[1]
        od = self.odom[1]
        angles = scan.angle_min + np.arange(len(scan.ranges)) * scan.angle_increment
        if abs(scan.angle_increment) * len(angles) < 6:
            self.cmd.publish(Twist())
            return
        x0, y0, a = self.reference
        p = od.pose.pose.position
        dx = p.x - x0
        dy = p.y - y0
        x = START[0] + math.cos(a) * dx + math.sin(a) * dy
        y = START[1] - math.sin(a) * dx + math.cos(a) * dy
        yaw = wrap(yaw_from_q(od.pose.pose.orientation) - a)
        speeds = od.twist.twist
        v, w = self.task.command(
            (x, y, yaw),
            speeds.linear.x,
            speeds.angular.z,
            np.asarray(scan.ranges),
            angles,
        )
        cmd = Twist()
        cmd.linear.x = v
        cmd.angular.z = w
        self.cmd.publish(cmd)
        msg = f"{self.task.state} | {self.task.index} spots | {self.task.length:.2f} m"
        self.status.publish(String(data=msg))
        if self.last_state != self.task.state:
            self.get_logger().info(msg)
            self.last_state = self.task.state
        self.rviz((x, y))


def main(args=None):
    rclpy.init(args=args)
    node = MissionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.cmd.publish(Twist())
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
