import math

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import OccupancyGrid as ROSOccupancyGrid
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from tf2_ros import TransformBroadcaster

from .occupancy_slam import CleaningRobotSLAM, Pose2D, SlamConfig


def wrap_angle(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def calculate_map_to_odom(map_base, odom_base):
    """
    Calculate T_map_odom = T_map_base * inverse(T_odom_base).

    map_base: robot pose estimated by SLAM in map coordinates.
    odom_base: robot pose reported by odometry in odom coordinates.
    """
    theta = wrap_angle(map_base.theta - odom_base.theta)

    c = math.cos(theta)
    s = math.sin(theta)

    x = map_base.x - (c * odom_base.x - s * odom_base.y)
    y = map_base.y - (s * odom_base.x + c * odom_base.y)

    return Pose2D(x, y, theta)


class SlamNode(Node):
    def __init__(self):
        super().__init__("occupancy_slam_node")

        self.declare_parameter("publish_tf", True)

        cfg = SlamConfig(
            resolution=0.05,
            width_m=15.0,
            height_m=15.0,
            origin_x=-7.5,
            origin_y=-7.5,
        )

        self.slam = CleaningRobotSLAM(cfg)

        self.latest_odom = None

        self.scan_sub = self.create_subscription(
            LaserScan,
            "/scan",
            self.scan_callback,
            qos_profile_sensor_data,
        )

        self.odom_sub = self.create_subscription(
            Odometry,
            "/odom",
            self.odom_callback,
            qos_profile_sensor_data,
        )

        self.map_pub = self.create_publisher(
            ROSOccupancyGrid,
            "/map",
            10,
        )

        self.tf_broadcaster = TransformBroadcaster(self)

        self.get_logger().info("Occupancy SLAM started. Waiting for /odom and /scan.")

    def odom_callback(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation

        yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )

        self.latest_odom = Pose2D(
            x=p.x,
            y=p.y,
            theta=yaw,
        )

    def scan_callback(self, msg):

        if self.latest_odom is None:
            self.get_logger().warn(
                "Waiting for first /odom message.",
                throttle_duration_sec=2.0,
            )
            return

        n = len(msg.ranges)

        if n == 0:
            return

        angles = msg.angle_min + np.arange(n, dtype=float) * msg.angle_increment

        ranges = np.asarray(msg.ranges, dtype=float).copy()

        # Skip invalid returns. Only positive infinity indicates clear space.
        ranges[ranges < msg.range_min] = np.nan

        self.slam.update(
            self.latest_odom,
            ranges,
            angles,
        )

        self.publish_map(msg.header.stamp)

        if self.get_parameter("publish_tf").value:
            self.publish_tf(msg.header.stamp)

    def publish_map(self, stamp):

        probs = self.slam.get_map_probability()

        height, width = probs.shape

        out = ROSOccupancyGrid()

        out.header.stamp = stamp
        out.header.frame_id = "map"

        out.info.resolution = self.slam.cfg.resolution
        out.info.width = width
        out.info.height = height

        out.info.origin.position.x = float(self.slam.map.origin[0])
        out.info.origin.position.y = float(self.slam.map.origin[1])
        out.info.origin.orientation.w = 1.0

        data = np.full(
            probs.shape,
            -1,
            dtype=np.int8,
        )

        data[probs > 0.65] = 100
        data[probs < 0.35] = 0

        out.data = data.flatten(order="C").tolist()

        self.map_pub.publish(out)

    def publish_tf(self, stamp):

        if self.latest_odom is None:
            return

        map_base = self.slam.get_pose()

        map_odom = calculate_map_to_odom(
            map_base,
            self.latest_odom,
        )

        transform = TransformStamped()

        transform.header.stamp = stamp
        transform.header.frame_id = "map"
        transform.child_frame_id = "odom"

        transform.transform.translation.x = map_odom.x
        transform.transform.translation.y = map_odom.y
        transform.transform.translation.z = 0.0

        transform.transform.rotation.x = 0.0
        transform.transform.rotation.y = 0.0
        transform.transform.rotation.z = math.sin(map_odom.theta / 2.0)
        transform.transform.rotation.w = math.cos(map_odom.theta / 2.0)

        # The simulator bridges odometry as a message. Publish the matching TF
        # here as well so RViz can transform the fixed LiDAR link into map.
        base = TransformStamped()
        base.header.stamp = stamp
        base.header.frame_id = "odom"
        base.child_frame_id = "base_footprint"
        base.transform.translation.x = self.latest_odom.x
        base.transform.translation.y = self.latest_odom.y
        base.transform.rotation.z = math.sin(self.latest_odom.theta / 2.0)
        base.transform.rotation.w = math.cos(self.latest_odom.theta / 2.0)
        self.tf_broadcaster.sendTransform([transform, base])


def main(args=None):

    rclpy.init(args=args)
    node = SlamNode()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
