import math

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan


class DriveDistance(Node):
    def __init__(self):
        super().__init__("drive_distance")

        self.declare_parameter("target_distance", 1.5)
        self.declare_parameter("linear_speed", 0.20)
        self.declare_parameter("tolerance", 0.05)
        self.declare_parameter("obstacle_distance", 0.60)
        self.declare_parameter("front_angle_range", 35.0)
        self.declare_parameter("scan_timeout", 1.20)

        self.target = float(self.get_parameter("target_distance").value)
        self.speed = float(self.get_parameter("linear_speed").value)
        self.tolerance = float(self.get_parameter("tolerance").value)
        self.stop_distance = float(self.get_parameter("obstacle_distance").value)
        self.front_angle = math.radians(
            float(self.get_parameter("front_angle_range").value)
        )
        self.scan_timeout = float(self.get_parameter("scan_timeout").value)

        self.start = None
        self.current = None

        self.last_scan_time = None
        self.min_front = float("inf")

        self.obstacle = False
        self.reached = False

        self.cmd_pub = self.create_publisher(
            Twist,
            "/cmd_vel",
            10,
        )

        self.odom_sub = self.create_subscription(
            Odometry,
            "/odom",
            self.odom_callback,
            qos_profile_sensor_data,
        )

        self.scan_sub = self.create_subscription(
            LaserScan,
            "/scan",
            self.scan_callback,
            qos_profile_sensor_data,
        )

        self.timer = self.create_timer(
            0.05,
            self.control_loop,
        )

        self.get_logger().info(
            "Distance test started. Waiting for odometry and fresh laser data."
        )

    def odom_callback(self, msg):

        p = msg.pose.pose.position

        self.current = (p.x, p.y)

        if self.start is None:
            self.start = self.current

            self.get_logger().info("Start odometry received.")

    def scan_callback(self, msg):

        self.last_scan_time = self.get_clock().now()

        values = []

        for i, distance in enumerate(msg.ranges):
            angle = msg.angle_min + i * msg.angle_increment

            if abs(angle) > self.front_angle:
                continue

            if math.isfinite(distance) and msg.range_min <= distance <= msg.range_max:
                values.append(float(distance))

        self.min_front = min(values) if values else float("inf")

        self.obstacle = self.min_front < self.stop_distance

    def publish_stop(self):

        self.cmd_pub.publish(Twist())

    def control_loop(self):

        if self.reached:
            return

        if self.start is None or self.current is None:
            self.publish_stop()
            return

        scan_fresh = False

        if self.last_scan_time is not None:
            age = (self.get_clock().now() - self.last_scan_time).nanoseconds / 1e9

            scan_fresh = age <= self.scan_timeout

        # Fail safe: no fresh scan means no movement.
        if not scan_fresh:
            self.publish_stop()

            self.get_logger().warn(
                "No fresh /scan data: commanding STOP.",
                throttle_duration_sec=1.0,
            )

            return

        travelled = math.hypot(
            self.current[0] - self.start[0],
            self.current[1] - self.start[1],
        )

        if self.obstacle:
            self.publish_stop()

            self.get_logger().warn(
                f"Obstacle at {self.min_front:.2f} m: STOP.",
                throttle_duration_sec=1.0,
            )

        elif travelled < self.target - self.tolerance:
            cmd = Twist()
            cmd.linear.x = self.speed

            self.cmd_pub.publish(cmd)

        else:
            self.reached = True
            self.publish_stop()
            self.timer.cancel()

            self.get_logger().info(
                f"Target distance reached: {travelled:.2f} m. Timer stopped."
            )


def main(args=None):

    rclpy.init(args=args)
    node = DriveDistance()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        # Publish stop only while the ROS context is still valid.
        if rclpy.ok():
            try:
                node.publish_stop()
            except Exception:
                pass

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
