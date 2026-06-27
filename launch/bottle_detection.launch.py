"""
bottle_detection.launch.py — Launch File for the Full Detection Pipeline
=========================================================================

What this file does
-------------------
This launch file starts both ROS2 nodes (bottle_detector_node and
depth_extractor_node) with parameters loaded from config/params.yaml.

Optionally, it can also start the Intel RealSense camera driver
(realsense2_camera) if you set the launch argument `start_camera:=true`.
By default this is disabled because the camera is usually launched separately
(e.g. as part of a larger robot launch file).

How to run
----------
  # Start only the detection nodes (camera already running separately):
  ros2 launch plastic_bottle_detection bottle_detection.launch.py

  # Start detection nodes AND the RealSense camera driver:
  ros2 launch plastic_bottle_detection bottle_detection.launch.py start_camera:=true

  # Override a parameter at launch time:
  ros2 launch plastic_bottle_detection bottle_detection.launch.py \
      start_camera:=true confidence_threshold:=0.7
"""

import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution

from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    """Build and return the LaunchDescription for this launch file.

    Returns
    -------
    LaunchDescription
        A ROS2 LaunchDescription object that tells `ros2 launch` which
        processes to start and with which arguments.
    """

    # ------------------------------------------------------------------
    # Locate the package's share directory.
    # get_package_share_directory() returns the path to the install/share
    # directory for our package, which contains params.yaml and launch files.
    # ------------------------------------------------------------------
    pkg_share = get_package_share_directory('plastic_bottle_detection')

    # Path to our YAML parameter file.
    params_file = os.path.join(pkg_share, 'config', 'params.yaml')

    # ------------------------------------------------------------------
    # Declare launch arguments.
    # These can be set by the user on the command line:
    #   ros2 launch ... start_camera:=true
    # ------------------------------------------------------------------
    start_camera_arg = DeclareLaunchArgument(
        'start_camera',
        default_value='false',
        description='Set to true to also launch the RealSense camera driver node. '
                    'Set to false (default) if you are launching the camera separately.'
    )

    # ------------------------------------------------------------------
    # Node 1: bottle_detector_node
    #   executable : the Python script name registered in CMakeLists.txt
    #   parameters : load from params.yaml; the 'bottle_detector' key in
    #                the YAML maps to this node's parameters namespace.
    # ------------------------------------------------------------------
    bottle_detector = Node(
        package='plastic_bottle_detection',
        executable='bottle_detector_node.py',
        name='bottle_detector',
        output='screen',         # print logs to the terminal
        emulate_tty=True,        # enable coloured log output
        parameters=[params_file]
    )

    # ------------------------------------------------------------------
    # Node 2: depth_extractor_node
    # ------------------------------------------------------------------
    depth_extractor = Node(
        package='plastic_bottle_detection',
        executable='depth_extractor_node.py',
        name='depth_extractor',
        output='screen',
        emulate_tty=True,
        parameters=[params_file]
    )

    # ------------------------------------------------------------------
    # Optional: RealSense camera driver
    # Only launched if the user passes start_camera:=true.
    # IncludeLaunchDescription() nests another launch file inside this one.
    # IfCondition() evaluates the LaunchConfiguration at runtime.
    # ------------------------------------------------------------------
    realsense_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                FindPackageShare('realsense2_camera'),
                'launch',
                'rs_launch.py'
            ])
        ]),
        # Enable the aligned depth stream (needed by depth_extractor_node).
        # These keyword arguments override the default parameters of rs_launch.py.
        launch_arguments={
            'align_depth.enable': 'true',
            'pointcloud.enable': 'false',     # we don't need a point cloud
        }.items(),
        # Only start this if start_camera:=true was passed.
        condition=IfCondition(LaunchConfiguration('start_camera'))
    )

    # ------------------------------------------------------------------
    # Print a helpful startup message so the operator knows what's running.
    # ------------------------------------------------------------------
    startup_log = LogInfo(
        msg=(
            '\n\n'
            '========================================================\n'
            '  Plastic Bottle Detection Pipeline\n'
            '  Ri-One @Home — Ritsumeikan University\n'
            '========================================================\n'
            '  Publishing detections  → /bottle_detection/detections\n'
            '  Publishing 3D results  → /bottle_detection/detections_3d\n'
            '  Publishing debug image → /bottle_detection/annotated_image\n'
            '========================================================\n\n'
        )
    )

    return LaunchDescription([
        start_camera_arg,
        startup_log,
        bottle_detector,
        depth_extractor,
        realsense_launch,
    ])
