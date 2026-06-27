cmake_minimum_required(VERSION 3.8)
project(plastic_bottle_detection)

# Find ament_cmake (the core ROS2 CMake helper)
find_package(ament_cmake REQUIRED)
# Find rosidl so we can generate Python (and C++) message bindings
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)

# ---------------------------------------------------------------------------
# 1.  Generate custom message types from the .msg files in msg/
#     rosidl_generate_interfaces() reads each .msg, .srv, or .action file and
#     produces the language-specific code (Python stubs, C++ headers, etc.)
# ---------------------------------------------------------------------------
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/Detection.msg"
  "msg/DetectionArray.msg"
  DEPENDENCIES std_msgs          # DetectionArray.msg uses std_msgs/Header
)

# ---------------------------------------------------------------------------
# 2.  Install the Python source files alongside rosidl-generated stubs.
#
#     rosidl installs generated Python message stubs to:
#       local/lib/python3.10/dist-packages/<pkg>/msg/
#     We install our own Python modules (utils.py, __init__.py) to:
#       local/lib/python3.10/dist-packages/<pkg>/
#     This puts everything in the SAME Python package so that both
#       from plastic_bottle_detection.msg import Detection
#       from plastic_bottle_detection.utils import pixel_to_3d
#     work correctly after `source install/setup.bash`.
#
#     We do NOT use ament_python_install_package() because
#     rosidl_generate_interfaces() already creates a Python install target
#     for the same package name — calling it twice causes a CMake error.
# ---------------------------------------------------------------------------
install(FILES
  plastic_bottle_detection/__init__.py
  plastic_bottle_detection/utils.py
  DESTINATION local/lib/python3.10/dist-packages/${PROJECT_NAME}
)

# ---------------------------------------------------------------------------
# 3.  Install entry-point scripts (the actual executables ros2 run will call)
# ---------------------------------------------------------------------------
install(PROGRAMS
  plastic_bottle_detection/bottle_detector_node.py
  plastic_bottle_detection/depth_extractor_node.py
  DESTINATION lib/${PROJECT_NAME}
)

# ---------------------------------------------------------------------------
# 4.  Install the launch file, config, and docs directories
# ---------------------------------------------------------------------------
install(DIRECTORY
  launch
  config
  docs
  DESTINATION share/${PROJECT_NAME}
)

# ---------------------------------------------------------------------------
# 5.  Testing boilerplate
# ---------------------------------------------------------------------------
if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
