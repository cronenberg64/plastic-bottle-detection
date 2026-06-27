# Plastic Bottle Detection

> **Detect plastic water bottles in real-time using YOLOv8 and an Intel RealSense
> depth camera, and publish their 3D positions as ROS2 topics.**

---

## System Requirements

| Requirement | Version |
|---|---|
| OS | Ubuntu 22.04 |
| ROS2 | Humble Hawksbill |
| Python | 3.10+ |
| Camera driver | `realsense2_camera` (ROS2 package) |
| Python packages | `ultralytics`, `opencv-python` |

---

## Installation

### 1. Install Python dependencies

```bash
pip install ultralytics opencv-python
```

> `ultralytics` provides YOLOv8.  The model weights (`yolov8n.pt`) are
> downloaded automatically the first time the node runs.

### 2. Clone into your ROS2 workspace

```bash
cd ~/ros2_ws/src
git clone https://github.com/ri-one-ritsumei/plastic-bottle-detection.git
```

### 3. Build the package

```bash
cd ~/ros2_ws
colcon build --packages-select plastic_bottle_detection
source install/setup.bash
```

> **Tip:** Add `source ~/ros2_ws/install/setup.bash` to your `~/.bashrc` so you
> don't have to run it every time you open a new terminal.

---

## Quick Start

### Start everything (camera + detection nodes)

```bash
ros2 launch plastic_bottle_detection bottle_detection.launch.py start_camera:=true
```

### Start detection nodes only (if RealSense is already running)

```bash
ros2 launch plastic_bottle_detection bottle_detection.launch.py
```

### Visualise detections

```bash
# Echo 3D detection results:
ros2 topic echo /bottle_detection/detections_3d

# View annotated image with bounding boxes:
ros2 run rqt_image_view rqt_image_view
# Then select /bottle_detection/annotated_image from the dropdown
```

---

## Published / Subscribed Topics

| Topic | Type | Direction | Description |
|---|---|---|---|
| `/camera/color/image_raw` | `sensor_msgs/Image` | **subscribed** | Raw RGB from RealSense |
| `/camera/aligned_depth_to_color/image_raw` | `sensor_msgs/Image` | **subscribed** | Aligned depth (16UC1, mm) |
| `/camera/color/camera_info` | `sensor_msgs/CameraInfo` | **subscribed** | Camera intrinsics (read once) |
| `/bottle_detection/detections` | `DetectionArray` | **published** | 2D bounding boxes + confidence |
| `/bottle_detection/annotated_image` | `sensor_msgs/Image` | **published** | Debug image with boxes drawn |
| `/bottle_detection/detections_3d` | `DetectionArray` | **published** | Detections + 3D positions (m) |

---

## Configuration

Edit `config/params.yaml` to change behaviour without modifying code:

```yaml
bottle_detector:
  ros__parameters:
    model_path: "yolov8n.pt"        # YOLO model weights
    confidence_threshold: 0.5       # Min confidence (0.0–1.0)
    target_class_name: "bottle"     # COCO class to detect
    publish_annotated: true         # Publish debug image

depth_extractor:
  ros__parameters:
    depth_patch_size: 5             # NxN patch for median depth
    max_depth_meters: 5.0           # Ignore detections beyond this
    min_depth_meters: 0.1           # Ignore detections closer than this
```