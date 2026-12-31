import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition, LaunchConfigurationEquals
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg = get_package_share_directory("cleaning_slam")
    use_sim_time = LaunchConfiguration("use_sim_time")
    world = os.path.join(pkg, "worlds", "cleaning_room.sdf")
    urdf = os.path.join(pkg, "urdf", "cleaning_robot.urdf")
    if not os.path.isfile(urdf):
        raise RuntimeError(
            f"Missing robot description: {urdf}. Keep your existing cleaning_robot.urdf in the package urdf/ folder."
        )
    with open(urdf, encoding="utf-8") as f:
        robot_description = f.read()
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory("ros_gz_sim"), "launch", "gz_sim.launch.py"
            )
        ),
        launch_arguments={"gz_args": f"-r {world}"}.items(),
    )
    rsp = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        parameters=[
            {"robot_description": robot_description, "use_sim_time": use_sim_time}
        ],
        output="screen",
    )
    spawn = Node(
        package="ros_gz_sim",
        executable="create",
        arguments=[
            "-name",
            "cleaning_robot",
            "-topic",
            "robot_description",
            "-x",
            "-4.5",
            "-y",
            "-3.2",
            "-z",
            "0.12",
        ],
        output="screen",
    )
    bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        output="screen",
        arguments=[
            "/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
            "/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model",
            "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
            "/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
            "/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry",
            "/world/cleaning_grid_world/set_pose@ros_gz_interfaces/srv/SetEntityPose",
        ],
        parameters=[{"use_sim_time": use_sim_time}],
    )
    policies = [
        Node(
            package="cleaning_slam",
            executable=kind + "_node",
            condition=LaunchConfigurationEquals("controller", kind),
            parameters=[
                {
                    "use_sim_time": use_sim_time,
                    "goal_x": ParameterValue(
                        LaunchConfiguration("goal_x"), value_type=float
                    ),
                    "goal_y": ParameterValue(
                        LaunchConfiguration("goal_y"), value_type=float
                    ),
                }
            ],
            output="screen",
        )
        for kind in ("ppo", "ddqn")
    ]
    movers = Node(
        condition=IfCondition(LaunchConfiguration("moving")),
        package="cleaning_slam",
        executable="dynamic_obstacles",
        parameters=[
            {
                "use_sim_time": use_sim_time,
                "world_name": "cleaning_grid_world",
                "update_rate": 5.0,
            }
        ],
        output="screen",
    )
    return LaunchDescription(
        [
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            DeclareLaunchArgument(
                "controller",
                default_value="none",
                choices=["none", "ddqn", "ppo", "mission"],
            ),
            DeclareLaunchArgument("goal_x", default_value="2.0"),
            DeclareLaunchArgument("goal_y", default_value="2.0"),
            DeclareLaunchArgument("moving", default_value="true"),
            DeclareLaunchArgument(
                "local_policy", default_value="ppo", choices=["classic", "ppo", "ddqn"]
            ),
            DeclareLaunchArgument("mapping", default_value="false"),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(pkg, "launch", "mapping.launch.py")
                ),
                condition=IfCondition(LaunchConfiguration("mapping")),
                launch_arguments={"use_sim_time": use_sim_time}.items(),
            ),
            Node(
                package="cleaning_slam",
                executable="mission_node",
                condition=LaunchConfigurationEquals("controller", "mission"),
                parameters=[
                    {
                        "use_sim_time": use_sim_time,
                        "local_policy": LaunchConfiguration("local_policy"),
                    }
                ],
                output="screen",
            ),
            gazebo,
            rsp,
            spawn,
            bridge,
            movers,
            *policies,
        ]
    )
