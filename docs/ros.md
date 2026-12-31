# ROS 2 and Gazebo

Use this workflow for the original ROS 2 Jazzy and Gazebo project on Ubuntu 24.04. The ROS package and the Windows desktop adapter both read the same SDF and URDF. Gazebo uses its own sensor and drive plugins, timing and physics. MuJoCo results must be reported separately.

## Build

Start from the repository root on a machine with ROS 2 Jazzy Desktop, ROS–Gazebo integration, colcon and initialized rosdep. NumPy is sufficient for inference.

```bash
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install --packages-select cleaning_slam
source install/setup.bash
ros2 pkg executables cleaning_slam
```

Source the ROS and workspace setup files again in each new terminal. The installed package contains the models, world, URDF, launch descriptions and RViz config.

## Launch the four-spot mission

```bash
ros2 launch cleaning_slam simulation.launch.py controller:=mission local_policy:=ppo mapping:=true
```

Use `local_policy:=classic` for the route follower alone or `local_policy:=ddqn` for the discrete model. Add `moving:=false` to leave the movers parked. The mission assumes the provided spawn and zero initial yaw. It uses the first odometry sample as a reference to align the known facility with odometry. Restart the launch after resetting the world or moving the robot by hand. Keep `use_sim_time` enabled. The mission holds on stale sensors after 0.5 seconds.

Watch the task in RViz. The map, live scan, path and task markers should appear as messages arrive. Green indicates a completed stop, orange the active target and blue a pending stop. The target markers belong to RViz. The desktop adapter renders its own markers inside the 3D view.

```bash
ros2 topic echo /mission/status
ros2 topic echo /mission/route --once
ros2 topic echo /mission/targets --once
```

Only the mission node should command motion during this workflow. Stop the launch before trying the standalone controllers below.

## Run an original single-goal controller

```bash
ros2 launch cleaning_slam simulation.launch.py controller:=ddqn goal_x:=2.0 goal_y:=2.0
```

Stop the launch before trying another controller. To start PPO without the scripted movement node, use the following.

```bash
ros2 launch cleaning_slam simulation.launch.py controller:=ppo moving:=false
```

The robot spawns at world coordinates (−4.5, −3.2). The controller interprets goals in the **odometry frame**. Check the initial pose on `/odom` before choosing a destination. Disabling the mover leaves the objects in the world. Launching with the default `controller:=none` lets you run a separate controller after inspecting the sensors.

In another terminal, optionally start the occupancy map and RViz.

```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ros2 launch cleaning_slam mapping.launch.py
```

## Inspect the interfaces

| Interface | Type | Purpose |
| --- | --- | --- |
| /scan | sensor_msgs/msg/LaserScan | 72 simulated rays, 24 sampled for inference |
| /odom | nav_msgs/msg/Odometry | Pose, forward speed and yaw rate |
| /cmd_vel | geometry_msgs/msg/Twist | Linear x and angular z command |
| /map | nav_msgs/msg/OccupancyGrid | Fused transient and persistent occupancy |
| /clock | rosgraph_msgs/msg/Clock | Simulation time |
| /world/cleaning_grid_world/set_pose | ros_gz_interfaces/srv/SetEntityPose | Moves the person, cart and chair |

```bash
ros2 topic echo /odom --once
ros2 topic hz /scan
ros2 topic info /cmd_vel --verbose
ros2 service list
```

Use Ctrl+C to exit the rate monitor. If the robot remains stationary, check that simulation time advances, that scan and odometry arrive and that a single motion node publishes commands. Inspect the Gazebo rendering log for a missing GPU LiDAR stream. Avoid starting multiple publishers on `/cmd_vel`.

### Controller details

The standalone PPO and DDQN nodes share a 10 Hz loop that stops on missing or stale data (1.5 s timeout) or arrival within 0.30 m. A front return below 0.30 m triggers a turn. The node also checks reverse clearance and watches for lack of progress near a wall. These heuristics do not guarantee collision avoidance. Use in simulation only. To override a checkpoint, launch without a controller and run, for example, from the root of the repository after training.

```bash
ros2 run cleaning_slam ppo_node --ros-args -p use_sim_time:=true -p model:="$PWD/runs/ppo_robot.npz"
```

### Mapping and classical planning

The mapper uses odometry for pose, traces LiDAR rays into 5 cm cells and decays transient evidence. Repeated hits contribute to persistent occupancy. It publishes map-to-odom and odom-to-base transforms for RViz. Odometry drift remains possible because there is no active scan matching or loop closure.

The experimental grid planner consumes `/map`, `/odom` and a `/goal_pose` from RViz. Use `controller:=none` with mapping running. The planner needs a connected region of observed free space. It rejects unknown and inflated cells and follows a path computed at goal submission. It does not track future moving obstacles.

```bash
ros2 run cleaning_slam navigation_node --ros-args -p algorithm:=theta -p use_sim_time:=true
```

Use `astar` for four-connected search or `theta` for line-of-sight shortcuts. A separate `drive_distance` executable is available for isolated straight-line tests.

## Validation boundary

The package contents, Python syntax, XML, planning geometry, model inference and occupancy updates were checked outside ROS. Live bridge availability, TF timing, GPU rendering, RViz and Gazebo motion need a run in the target ROS environment.
