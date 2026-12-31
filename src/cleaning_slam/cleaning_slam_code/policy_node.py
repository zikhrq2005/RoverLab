"""Common ROS 2 sensor, inference and recovery pipeline for PPO and DDQN."""

import math
import os
from pathlib import Path

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

from .policy import Policy


def yaw_from_q(q):
    return math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z),
    )


class PolicyNode(Node):
    def __init__(self, kind):
        super().__init__(f"{kind}_policy_node")
        default_model = (
            Path(get_package_share_directory("cleaning_slam"))
            / "models"
            / f"{kind}_robot.npz"
        )

        self.declare_parameter("model", str(default_model))
        self.declare_parameter("goal_x", 2.0)
        self.declare_parameter("goal_y", 2.0)
        self.declare_parameter("max_range", 5.0)
        self.declare_parameter("max_v", 0.30)
        self.declare_parameter("max_w", 1.0)
        self.declare_parameter("sensor_timeout", 1.5)
        self.declare_parameter("goal_tolerance", 0.30)
        self.declare_parameter("emergency_distance", 0.30)
        self.declare_parameter("scan_topic", "/scan")
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("cmd_topic", "/cmd_vel")

        self.max_range = float(self.get_parameter("max_range").value)
        self.max_v = float(self.get_parameter("max_v").value)
        self.max_w = float(self.get_parameter("max_w").value)
        self.sensor_timeout = float(self.get_parameter("sensor_timeout").value)
        self.goal_tolerance = float(self.get_parameter("goal_tolerance").value)
        self.emergency_distance = float(self.get_parameter("emergency_distance").value)

        if min(self.max_range, self.max_v, self.max_w) <= 0:
            raise ValueError("max_range, max_v and max_w must be positive")
        if min(self.sensor_timeout, self.goal_tolerance, self.emergency_distance) <= 0:
            raise ValueError(
                "sensor_timeout, goal_tolerance and emergency_distance must be positive"
            )

        model_path = os.path.expanduser(str(self.get_parameter("model").value))
        self.policy = Policy(kind, model_path)

        self.scan = None
        self.odom = None
        self.last_scan_time = None
        self.last_odom_time = None

        self.progress_anchor = None
        self.progress_anchor_time = None
        self.escape_until = None
        self.escape_dir = 1.0

        self.pub = self.create_publisher(
            Twist, self.get_parameter("cmd_topic").value, 10
        )
        self.create_subscription(
            LaserScan,
            self.get_parameter("scan_topic").value,
            self.scan_cb,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            Odometry,
            self.get_parameter("odom_topic").value,
            self.odom_cb,
            qos_profile_sensor_data,
        )

        self.timer = self.create_timer(0.10, self.control)

        self.get_logger().info(
            f"{kind.upper()} model loaded: {model_path}. "
            f"Goal=({self.get_parameter('goal_x').value:.2f}, "
            f"{self.get_parameter('goal_y').value:.2f}); "
            f"sensor_timeout={self.sensor_timeout:.2f}s"
        )

    def publish_stop(self):
        self.pub.publish(Twist())

    def scan_cb(self, msg):
        self.scan = msg
        self.last_scan_time = self.get_clock().now()

    def odom_cb(self, msg):
        self.odom = msg
        self.last_odom_time = self.get_clock().now()

    def sensor_ages(self):
        now = self.get_clock().now()
        scan_age = float("inf")
        odom_age = float("inf")

        if self.last_scan_time is not None:
            scan_age = (now - self.last_scan_time).nanoseconds / 1e9
        if self.last_odom_time is not None:
            odom_age = (now - self.last_odom_time).nanoseconds / 1e9

        return scan_age, odom_age

    def sensors_fresh(self):
        scan_age, odom_age = self.sensor_ages()
        return (
            self.scan is not None
            and self.odom is not None
            and 0 <= scan_age <= self.sensor_timeout
            and 0 <= odom_age <= self.sensor_timeout
        )

    def observation(self):
        if self.scan is None or self.odom is None:
            return None

        scan = self.scan
        ranges = np.asarray(scan.ranges, dtype=np.float32)

        if (
            len(ranges) < 24
            or not math.isfinite(scan.angle_increment)
            or abs(scan.angle_increment) * len(ranges) < 6.0
            or not math.isfinite(scan.angle_min)
            or np.any(np.isnan(ranges))
            or np.any(ranges < 0.0)
        ):
            self.get_logger().error(
                "Invalid scan. Expected full angular coverage without NaN.",
                throttle_duration_sec=2.0,
            )
            return None

        angles = (
            scan.angle_min
            + np.arange(len(ranges), dtype=np.float32) * scan.angle_increment
        )

        ranges = np.nan_to_num(
            ranges,
            nan=self.max_range,
            posinf=self.max_range,
            neginf=0.0,
        )
        ranges = np.clip(ranges, 0.0, self.max_range)

        # Keep the same 24-beam, robot-relative observation used in training.
        samples = np.linspace(-math.pi, math.pi, 24, endpoint=False)
        beams = []
        for angle in samples:
            delta = np.arctan2(np.sin(angles - angle), np.cos(angles - angle))
            idx = int(np.argmin(np.abs(delta)))
            beams.append(float(ranges[idx] / self.max_range))

        position = self.odom.pose.pose.position
        yaw = yaw_from_q(self.odom.pose.pose.orientation)

        goal_x = float(self.get_parameter("goal_x").value)
        goal_y = float(self.get_parameter("goal_y").value)
        dx = goal_x - position.x
        dy = goal_y - position.y
        distance = math.hypot(dx, dy)

        heading = math.atan2(dy, dx) - yaw
        heading = math.atan2(math.sin(heading), math.cos(heading))

        velocity = self.odom.twist.twist.linear.x
        angular_velocity = self.odom.twist.twist.angular.z

        extra = [
            min(distance / 8.0, 1.0),
            math.sin(heading),
            math.cos(heading),
            float(np.clip(velocity / self.max_v, -1.0, 1.0)),
            float(np.clip(angular_velocity / self.max_w, -1.0, 1.0)),
        ]

        obs = np.asarray(beams + extra, dtype=np.float32)
        if obs.shape != (29,) or not np.all(np.isfinite(obs)):
            self.get_logger().error(
                "Invalid policy observation; publishing STOP.",
                throttle_duration_sec=2.0,
            )
            return None

        return obs, distance

    def front_obstacle_distance(self):
        scan = self.scan
        if scan is None:
            return None

        ranges = np.asarray(scan.ranges, dtype=np.float32)
        angles = (
            scan.angle_min
            + np.arange(len(ranges), dtype=np.float32) * scan.angle_increment
        )
        angles = np.arctan2(np.sin(angles), np.cos(angles))
        mask = (
            (np.abs(angles) < 0.30)
            & np.isfinite(ranges)
            & (ranges >= 0.0)
            & (ranges <= scan.range_max)
        )
        front = ranges[mask]
        return float(np.min(front)) if front.size else None

    def best_turn_direction(self):
        """Return +1.0 (left) or -1.0 (right) toward clearer space."""
        scan = self.scan
        if scan is None:
            return 1.0

        ranges = np.asarray(scan.ranges, dtype=np.float32)
        angles = (
            scan.angle_min
            + np.arange(len(ranges), dtype=np.float32) * scan.angle_increment
        )
        angles = np.arctan2(np.sin(angles), np.cos(angles))
        ranges = np.minimum(ranges, self.max_range)
        valid = np.isfinite(ranges) & (ranges >= 0.0)
        left = ranges[valid & (angles > 0.25) & (angles < 1.57)]
        right = ranges[valid & (angles < -0.25) & (angles > -1.57)]

        left_clear = float(np.mean(left)) if left.size else 0.0
        right_clear = float(np.mean(right)) if right.size else 0.0
        return 1.0 if left_clear >= right_clear else -1.0

    def control(self):
        if not self.sensors_fresh():
            scan_age, odom_age = self.sensor_ages()
            self.publish_stop()
            self.get_logger().warn(
                f"STOP: waiting for fresh sensors "
                f"(scan_age={scan_age:.2f}s, odom_age={odom_age:.2f}s, "
                f"timeout={self.sensor_timeout:.2f}s). "
                "Check /scan and /odom publishers and QoS.",
                throttle_duration_sec=2.0,
            )
            return

        result = self.observation()
        if result is None:
            self.publish_stop()
            return

        obs, distance = result
        if distance < self.goal_tolerance:
            self.progress_anchor = None
            self.escape_until = None
            self.publish_stop()
            self.get_logger().info(
                f"STOP: goal reached (distance={distance:.3f} m). "
                "Change goal_x/goal_y to move toward another goal.",
                throttle_duration_sec=3.0,
            )
            return

        front_distance = self.front_obstacle_distance()
        now = self.get_clock().now()

        # Non-freezing emergency turn: block forward motion, rotate toward open side.
        if front_distance is not None and front_distance < self.emergency_distance:
            cmd = Twist()
            cmd.linear.x = 0.0
            cmd.angular.z = float(0.6 * self.max_w * self.best_turn_direction())
            self.pub.publish(cmd)
            self.get_logger().warn(
                f"EMERGENCY TURN: front obstacle at {front_distance:.3f} m "
                f"(threshold={self.emergency_distance:.2f} m); turning clear.",
                throttle_duration_sec=1.0,
            )
            return

        # Detect forward/reverse wall oscillation and turn toward open space.
        pos = self.odom.pose.pose.position
        if self.progress_anchor is None:
            self.progress_anchor = (pos.x, pos.y)
            self.progress_anchor_time = now
        elif (now - self.progress_anchor_time).nanoseconds / 1e9 >= 3.0:
            moved = math.hypot(
                pos.x - self.progress_anchor[0],
                pos.y - self.progress_anchor[1],
            )
            if moved < 0.06 and front_distance is not None and front_distance < 0.85:
                self.escape_dir = self.best_turn_direction()
                self.escape_until = now + Duration(seconds=1.5)
            self.progress_anchor = (pos.x, pos.y)
            self.progress_anchor_time = now

        if self.escape_until is not None and now < self.escape_until:
            cmd = Twist()
            cmd.linear.x = 0.0
            cmd.angular.z = float(0.6 * self.max_w * self.escape_dir)
            self.pub.publish(cmd)
            self.get_logger().info(
                f"WALL ESCAPE TURN: dir={self.escape_dir:+.0f}, "
                f"cmd_vel=(0.000 m/s, {cmd.angular.z:.3f} rad/s), "
                f"front={front_distance if front_distance is not None else float('nan'):.2f} m",
                throttle_duration_sec=1.0,
            )
            return

        action = self.policy(obs)
        if not np.all(np.isfinite(action)):
            self.publish_stop()
            return
        # Block reversing into returns behind the robot as well.
        if action[0] < 0:
            scan = self.scan
            angles = scan.angle_min + np.arange(len(scan.ranges)) * scan.angle_increment
            rear = np.asarray(scan.ranges)[np.cos(angles) < -math.cos(0.40)]
            if not rear.size or np.min(rear) < self.emergency_distance + 0.08:
                self.publish_stop()
                return

        cmd = Twist()
        cmd.linear.x = float(action[0] * self.max_v)
        cmd.angular.z = float(action[1] * self.max_w)
        self.pub.publish(cmd)

        self.get_logger().info(
            f"{self.policy.kind.upper()} action=({action[0]:.3f}, {action[1]:.3f}), "
            f"goal_distance={distance:.2f} m, "
            f"cmd_vel=({cmd.linear.x:.3f} m/s, "
            f"{cmd.angular.z:.3f} rad/s), "
            f"front={front_distance if front_distance is not None else float('nan'):.2f} m",
            throttle_duration_sec=2.0,
        )


def run(kind, args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = PolicyNode(kind)
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    finally:
        if node is not None:
            if rclpy.ok():
                node.publish_stop()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def ddqn_main(args=None):
    run("ddqn", args)


def ppo_main(args=None):
    run("ppo", args)
