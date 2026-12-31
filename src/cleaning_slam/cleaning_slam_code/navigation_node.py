import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from .pathfinding import inflate, search


class NavigationNode(Node):
    def __init__(self):
        super().__init__("navigation_node")
        self.map_sub = self.create_subscription(
            OccupancyGrid, "/map", self.map_callback, 10
        )
        self.odom_sub = self.create_subscription(
            Odometry, "/odom", self.odom_callback, qos_profile_sensor_data
        )
        self.goal_sub = self.create_subscription(
            PoseStamped, "/goal_pose", self.goal_callback, 10
        )
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)

        self.declare_parameter("use_params", False)
        self.declare_parameter("goal_x", 0.0)
        self.declare_parameter("goal_y", 0.0)
        self.declare_parameter("algorithm", "theta")

        self.map_data = None
        self.current_pose = None
        self.waypoints = []
        self.path_calculated = False
        self.timer = self.create_timer(0.1, self.control_loop)
        self.get_logger().info("Navigation Node Started. Waiting for Map and Goal...")

    def map_callback(self, msg):
        self.map_data = msg

    def odom_callback(self, msg):
        self.current_pose = msg.pose.pose

    def get_yaw_from_quaternion(self, q):
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        return math.atan2(siny_cosp, cosy_cosp)

    def world_to_grid(self, x, y):
        if not self.map_data:
            return None
        res = self.map_data.info.resolution
        ox = self.map_data.info.origin.position.x
        oy = self.map_data.info.origin.position.y
        col = math.floor((x - ox) / res)
        row = math.floor((y - oy) / res)
        if not (
            0 <= col < self.map_data.info.width and 0 <= row < self.map_data.info.height
        ):
            return None
        return (row, col)

    def grid_to_world(self, row, col):
        res = self.map_data.info.resolution
        ox = self.map_data.info.origin.position.x
        oy = self.map_data.info.origin.position.y
        x = (col * res) + ox + (res / 2.0)
        y = (row * res) + oy + (res / 2.0)
        return (x, y)

    def goal_callback(self, msg):
        self.waypoints.clear()
        self.cmd_pub.publish(Twist())
        if not self.map_data or not self.current_pose:
            self.get_logger().warn("Missing map or odom data.")
            return

        width = self.map_data.info.width
        height = self.map_data.info.height
        resolution = self.map_data.info.resolution

        grid_data = np.array(self.map_data.data, dtype=np.int8).reshape((height, width))
        cells_to_inflate = math.ceil(0.25 / resolution)
        blocked = inflate(grid_data, cells_to_inflate)

        start_cell = self.world_to_grid(
            self.current_pose.position.x, self.current_pose.position.y
        )
        goal_cell = self.world_to_grid(msg.pose.position.x, msg.pose.position.y)

        if not start_cell or not goal_cell:
            self.get_logger().error("Invalid start or goal cell")
            return

        if blocked[start_cell] or blocked[goal_cell]:
            self.get_logger().warn("Start or goal lacks clearance in the current map.")
            return
        algo = self.get_parameter("algorithm").value
        self.get_logger().info(
            f"Calculating {algo.upper()} path from {start_cell} to {goal_cell}..."
        )

        # Start timer for metrics
        start_time = time.time()
        try:
            path_cells, nodes_expanded = search(
                blocked, start_cell, goal_cell, algorithm=algo
            )
            end_time = time.time()

            if not path_cells:
                self.get_logger().warn("No path found.")
                return

            self.waypoints = [self.grid_to_world(r, c) for r, c in path_cells]

            # Calculate total path length
            path_length = 0.0
            for i in range(1, len(self.waypoints)):
                p1 = self.waypoints[i - 1]
                p2 = self.waypoints[i]
                path_length += math.hypot(p2[0] - p1[0], p2[1] - p1[1])

            exec_time = end_time - start_time

            # Print report metrics
            self.get_logger().info(f"=== METRICS [{algo.upper()}] ===")
            self.get_logger().info(f"Path Length: {path_length:.3f} meters")
            self.get_logger().info(f"Execution Time: {exec_time:.5f} seconds")
            self.get_logger().info(f"Complexity (Nodes Expanded): {nodes_expanded}")
            self.get_logger().info("===============================")

        except ValueError as e:
            self.get_logger().error(f"Pathfinding error: {e}")

    def control_loop(self):
        if self.get_parameter("use_params").value and not self.path_calculated:
            if self.map_data and self.current_pose:
                goal_msg = PoseStamped()
                goal_msg.pose.position.x = self.get_parameter("goal_x").value
                goal_msg.pose.position.y = self.get_parameter("goal_y").value
                self.goal_callback(goal_msg)
                self.path_calculated = True
            return

        if not self.waypoints or not self.current_pose:
            return

        target_x, target_y = self.waypoints[0]
        current_x = self.current_pose.position.x
        current_y = self.current_pose.position.y
        current_yaw = self.get_yaw_from_quaternion(self.current_pose.orientation)

        dx = target_x - current_x
        dy = target_y - current_y
        distance = math.hypot(dx, dy)

        if distance < 0.20:
            self.waypoints.pop(0)
            if not self.waypoints:
                self.cmd_pub.publish(Twist())
                self.get_logger().info("Goal Reached!. Standing by.")
            return

        target_yaw = math.atan2(dy, dx)
        yaw_error = target_yaw - current_yaw
        yaw_error = math.atan2(math.sin(yaw_error), math.cos(yaw_error))

        msg = Twist()
        if abs(yaw_error) > 0.4:
            msg.angular.z = 0.6 if yaw_error > 0 else -0.6
        else:
            msg.linear.x = 0.25
            msg.angular.z = 1.2 * yaw_error
        self.cmd_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = NavigationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.cmd_pub.publish(Twist())
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
