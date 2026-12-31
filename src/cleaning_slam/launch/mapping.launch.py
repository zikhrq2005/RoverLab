import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory("cleaning_slam")
    use_sim_time = LaunchConfiguration("use_sim_time")
    rviz_cfg = os.path.join(pkg, "rviz", "mapping.rviz")
    slam = Node(
        package="cleaning_slam",
        executable="slam_node",
        name="occupancy_slam_node",
        output="screen",
        parameters=[{"use_sim_time": use_sim_time}],
    )
    rviz = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        arguments=["-d", rviz_cfg] if os.path.exists(rviz_cfg) else [],
        parameters=[{"use_sim_time": use_sim_time}],
        output="screen",
    )
    return LaunchDescription(
        [DeclareLaunchArgument("use_sim_time", default_value="true"), slam, rviz]
    )
