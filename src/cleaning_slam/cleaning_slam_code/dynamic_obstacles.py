import math

import rclpy
from geometry_msgs.msg import Pose
from rclpy.node import Node
from ros_gz_interfaces.srv import SetEntityPose

from .facility import tracks


class DynamicObstacles(Node):
    def __init__(self):
        super().__init__("dynamic_obstacles")

        self.declare_parameter(
            "world_name",
            "cleaning_grid_world",
        )

        self.declare_parameter(
            "update_rate",
            5.0,
        )

        world = self.get_parameter("world_name").value

        self.update_rate = max(
            0.2,
            float(self.get_parameter("update_rate").value),
        )

        service_name = f"/world/{world}/set_pose"

        self.client = self.create_client(
            SetEntityPose,
            service_name,
        )

        self.t = 0.0

        self.timer = self.create_timer(
            1.0 / self.update_rate,
            self.tick,
        )

        self.get_logger().info(f"Waiting for Gazebo pose service: {service_name}")

    def tick(self):

        if not rclpy.ok():
            return

        if not self.client.service_is_ready():
            self.get_logger().warn(
                "Gazebo set_pose service not ready. Check ros_gz_bridge.",
                throttle_duration_sec=3.0,
            )

            return

        for name, (x, y, yaw, z) in tracks(self.t).items():
            request = SetEntityPose.Request()

            request.entity.name = name

            request.pose = Pose()

            request.pose.position.x = x
            request.pose.position.y = y
            request.pose.position.z = z

            request.pose.orientation.x = 0.0
            request.pose.orientation.y = 0.0
            request.pose.orientation.z = math.sin(yaw / 2.0)
            request.pose.orientation.w = math.cos(yaw / 2.0)

            future = self.client.call_async(request)

            future.add_done_callback(
                lambda f, model_name=name: self.done(f, model_name)
            )

        self.t += 1.0 / self.update_rate

    def done(self, future, name):

        if not rclpy.ok():
            return

        try:
            response = future.result()

            if not response.success:
                self.get_logger().warn(f"Gazebo did not move {name}.")

        except Exception as exc:
            self.get_logger().error(f"Pose update failed for {name}: {exc}")


def main(args=None):

    rclpy.init(args=args)
    node = DynamicObstacles()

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
