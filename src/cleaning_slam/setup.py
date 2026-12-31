import os
from glob import glob

from setuptools import setup

package_name = "cleaning_slam"

setup(
    name=package_name,
    version="2.0.0",
    packages=["cleaning_slam_code"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.py")),
        (os.path.join("share", package_name, "urdf"), glob("urdf/*")),
        (os.path.join("share", package_name, "worlds"), glob("worlds/*")),
        (os.path.join("share", package_name, "models"), glob("models/*.npz")),
        (os.path.join("share", package_name, "rviz"), glob("rviz/*")),
    ],
    install_requires=["setuptools", "numpy"],
    zip_safe=False,
    maintainer="RoverLab contributors",
    maintainer_email="maintainers@example.org",
    description="RoverLab indoor navigation and occupancy mapping",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "mission_node = cleaning_slam_code.mission_node:main",
            "navigation_node = cleaning_slam_code.navigation_node:main",
            "slam_node = cleaning_slam_code.slam_node:main",
            "drive_distance = cleaning_slam_code.drive_distance:main",
            "dynamic_obstacles = cleaning_slam_code.dynamic_obstacles:main",
            "ddqn_node = cleaning_slam_code.policy_node:ddqn_main",
            "ppo_node = cleaning_slam_code.policy_node:ppo_main",
        ],
    },
)
