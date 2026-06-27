#!/usr/bin/env python3
"""
bottle_detector_node.py — Node 1: YOLOv8 Bottle Detection
===========================================================

What this file does
-------------------
This ROS2 node subscribes to the raw RGB image from an Intel RealSense camera,
runs YOLOv8 object detection on every frame, filters the results to keep only
"bottle" detections above a confidence threshold, and publishes the results as
a custom DetectionArray message.

It also optionally publishes an *annotated* image (with bounding boxes drawn)
to a separate topic so you can visualise what the detector sees in real-time
using tools like `rqt_image_view` or `rviz2`.

Inputs
------
  Subscribed topic : /camera/color/image_raw  (sensor_msgs/Image, BGR8)
    The raw colour image from the RealSense camera.

Outputs
-------
  Published topic  : /bottle_detection/detections       (DetectionArray)
    List of bottle detections (bounding boxes + confidence).
    The 3D position fields (center_*_3d) are left at 0.0 by this node —
    they are filled in by depth_extractor_node.

  Published topic  : /bottle_detection/annotated_image  (sensor_msgs/Image)
    The same frame with bounding boxes and labels drawn on top.
    Only published when the `publish_annotated` parameter is true.

Parameters (loaded from config/params.yaml)
-------------------------------------------
  model_path          (string)  : Path to the YOLO weights file.
                                  Default: "yolov8n.pt" (auto-downloaded).
  confidence_threshold (float)  : Minimum confidence to include a detection.
                                  Default: 0.5
  target_class_name   (string)  : Which COCO class to filter for.
                                  Default: "bottle"
  publish_annotated   (bool)    : Whether to publish the debug image.
                                  Default: True

How to run (after colcon build and sourcing the workspace)
-----------------------------------------------------------
  # Run the detector node alone:
  ros2 run plastic_bottle_detection bottle_detector_node.py

  # Run with a custom confidence threshold:
  ros2 run plastic_bottle_detection bottle_detector_node.py \
      --ros-args -p confidence_threshold:=0.7

  # Run using the full launch file (recommended):
  ros2 launch plastic_bottle_detection bottle_detection.launch.py

Dependencies
------------
  pip: ultralytics, opencv-python
  apt: ros-humble-cv-bridge, ros-humble-sensor-msgs
"""

import rclpy
from rclpy.node import Node

# cv_bridge converts between ROS2 sensor_msgs/Image and OpenCV (numpy) arrays.
# ROS2 uses its own binary image format; OpenCV uses numpy arrays.  Without
# cv_bridge you would have to manually decode the raw bytes yourself.
from cv_bridge import CvBridge, CvBridgeError

from sensor_msgs.msg import Image

# Import our custom message types (generated from msg/Detection.msg and
# msg/DetectionArray.msg by rosidl at build time).
# rosidl generates Python bindings under the same package name:
#   from <package_name>.msg import <MessageName>
from plastic_bottle_detection.msg import Detection, DetectionArray

import cv2
import numpy as np

# ultralytics provides the YOLOv8 implementation.  "YOLO" is the class we use.
from ultralytics import YOLO


class BottleDetectorNode(Node):
    """ROS2 node that runs YOLOv8 inference on a live camera stream.

    Lifecycle
    ---------
    1. __init__  : Declare parameters, load YOLO model, set up pub/sub.
    2. _image_callback : Called on every incoming camera frame.
    3. (node destroyed on Ctrl-C via rclpy.shutdown())
    """

    def __init__(self):
        """Initialise the node: declare parameters, load YOLO, create topics."""

        # Every ROS2 node must have a unique name.  This name appears in
        # `ros2 node list` and in the ROS2 graph visualiser (rqt_graph).
        super().__init__('bottle_detector_node')

        # ------------------------------------------------------------------
        # 1. Declare parameters
        #    declare_parameter() registers a parameter with ROS2's parameter
        #    system.  Values can be overridden at launch time via params.yaml
        #    or command-line arguments (--ros-args -p name:=value).
        #    Hardcoding values directly in the code is bad practice because it
        #    requires recompiling/editing to change behaviour.
        # ------------------------------------------------------------------
        self.declare_parameter('model_path', 'yolov8n.pt')
        self.declare_parameter('confidence_threshold', 0.5)
        self.declare_parameter('target_class_name', 'bottle')
        self.declare_parameter('publish_annotated', True)

        # Read the declared parameter values into Python variables.
        model_path = self.get_parameter('model_path').get_parameter_value().string_value
        self.conf_thresh = self.get_parameter('confidence_threshold').get_parameter_value().double_value
        self.target_class = self.get_parameter('target_class_name').get_parameter_value().string_value
        self.pub_annotated = self.get_parameter('publish_annotated').get_parameter_value().bool_value

        # ------------------------------------------------------------------
        # 2. Load the YOLO model
        #    YOLO('yolov8n.pt') will:
        #      a) Look for the file locally first.
        #      b) If not found, automatically download it from Ultralytics CDN.
        #    The "n" in yolov8n stands for "nano" — the smallest/fastest model.
        #    COCO has 80 classes (0-79).  Class 39 is "bottle".
        # ------------------------------------------------------------------
        self.get_logger().info(f'Loading YOLO model from: {model_path}')
        try:
            self.model = YOLO(model_path)
        except Exception as e:
            self.get_logger().error(f'Failed to load YOLO model "{model_path}": {e}')
            self.get_logger().error('Make sure ultralytics is installed: pip install ultralytics')
            raise

        # Log confirmation — tells the operator the model loaded correctly.
        num_classes = len(self.model.names)
        self.get_logger().info(
            f'Model loaded: {model_path} ({num_classes} classes). '
            f'Filtering for class: "{self.target_class}" '
            f'with confidence >= {self.conf_thresh}'
        )

        # ------------------------------------------------------------------
        # 3. cv_bridge instance
        #    One bridge object is created once and reused.  Creating it inside
        #    the callback would waste time on every frame.
        # ------------------------------------------------------------------
        self.bridge = CvBridge()

        # ------------------------------------------------------------------
        # 4. Create subscribers
        #    queue_size=10 means ROS2 will buffer up to 10 messages before
        #    dropping old ones.  For real-time video, a small queue prevents
        #    the node from processing stale frames.
        # ------------------------------------------------------------------
        self.image_sub = self.create_subscription(
            Image,
            '/camera/color/image_raw',
            self._image_callback,
            10  # QoS queue size
        )

        # ------------------------------------------------------------------
        # 5. Create publishers
        # ------------------------------------------------------------------
        self.detections_pub = self.create_publisher(
            DetectionArray,
            '/bottle_detection/detections',
            10
        )

        if self.pub_annotated:
            self.annotated_pub = self.create_publisher(
                Image,
                '/bottle_detection/annotated_image',
                10
            )

        self.get_logger().info('bottle_detector_node is ready and waiting for images.')

    def _image_callback(self, msg: Image):
        """Process one incoming camera frame and publish detections.

        This function is called automatically by rclpy every time a new image
        arrives on /camera/color/image_raw.

        Parameters
        ----------
        msg : sensor_msgs/Image
            The incoming ROS2 image message (BGR8 encoding from RealSense).
        """
        # ------------------------------------------------------------------
        # Step A: Convert ROS2 Image → OpenCV numpy array
        #   cv_bridge.imgmsg_to_cv2() decodes the ROS2 message bytes into a
        #   numpy array that OpenCV and YOLO can work with.
        #   'bgr8' tells cv_bridge what pixel format the data is in.
        #   (RealSense publishes BGR, not RGB — the channels are in a different
        #   order from what humans expect, but YOLO handles both.)
        # ------------------------------------------------------------------
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except CvBridgeError as e:
            self.get_logger().error(f'cv_bridge conversion failed: {e}')
            return

        # ------------------------------------------------------------------
        # Step B: Run YOLO inference
        #   model(frame) returns a list of Results objects (one per input image).
        #   verbose=False suppresses YOLO's built-in per-frame logging which
        #   would otherwise flood the terminal with lines like:
        #     "image 1/1 /path: 640x480 2 bottles, 15.3ms"
        # ------------------------------------------------------------------
        results = self.model(frame, verbose=False)

        # ------------------------------------------------------------------
        # Step C: Parse results and build the DetectionArray message
        # ------------------------------------------------------------------
        detection_array = DetectionArray()
        # Copy the header from the incoming image so downstream nodes know
        # WHEN this frame was captured (important for time synchronisation).
        detection_array.header = msg.header

        # results[0] contains detections for the first (and only) input image.
        # results[0].boxes is a Boxes object; iterating over it gives one Box
        # per detected object.
        for box in results[0].boxes:
            # box.cls is a tensor with one element: the integer class index.
            # model.names is a dict mapping class index → class name string.
            # e.g. model.names[39] == "bottle" for COCO-trained models.
            class_name = self.model.names[int(box.cls[0])]

            # Filter: only keep detections for the target class.
            if class_name != self.target_class:
                continue

            # box.conf is the confidence score tensor (one element).
            confidence = float(box.conf[0])

            # Filter: discard low-confidence detections.
            if confidence < self.conf_thresh:
                continue

            # box.xyxy gives the bounding box as [x1, y1, x2, y2] in pixels.
            # xyxy format:
            #   x1, y1 = top-left corner (smallest x and y)
            #   x2, y2 = bottom-right corner (largest x and y)
            # x increases rightward, y increases downward (standard image coords).
            coords = box.xyxy[0].cpu().numpy()  # move to CPU and convert to numpy
            x1, y1, x2, y2 = int(coords[0]), int(coords[1]), int(coords[2]), int(coords[3])

            # Build the Detection message for this single object.
            det = Detection()
            det.class_name = class_name
            det.confidence = confidence
            det.x1 = x1
            det.y1 = y1
            det.x2 = x2
            det.y2 = y2
            # 3D fields are left at 0.0 — depth_extractor_node populates them.
            det.center_x_3d = 0.0
            det.center_y_3d = 0.0
            det.center_z_3d = 0.0

            detection_array.detections.append(det)

        # Publish the collection of detections (may be empty — that's fine).
        self.detections_pub.publish(detection_array)

        if detection_array.detections:
            self.get_logger().debug(
                f'Published {len(detection_array.detections)} bottle detection(s).'
            )

        # ------------------------------------------------------------------
        # Step D: Optionally publish the annotated (debug) image
        # ------------------------------------------------------------------
        if self.pub_annotated:
            annotated_frame = self._draw_detections(frame, detection_array.detections)
            try:
                annotated_msg = self.bridge.cv2_to_imgmsg(annotated_frame, encoding='bgr8')
                # Preserve the original timestamp so viewers can sync frames.
                annotated_msg.header = msg.header
                self.annotated_pub.publish(annotated_msg)
            except CvBridgeError as e:
                self.get_logger().error(f'Failed to publish annotated image: {e}')

    def _draw_detections(self, frame: np.ndarray, detections) -> np.ndarray:
        """Draw bounding boxes and labels onto a copy of the frame.

        We draw on a *copy* so the original frame is not modified.  This is
        important because other parts of the code might still reference the
        original numpy array.

        Parameters
        ----------
        frame : np.ndarray
            Original BGR image (H×W×3 uint8).
        detections : list[Detection]
            List of Detection messages to visualise.

        Returns
        -------
        np.ndarray
            Annotated copy of the input frame (same shape and dtype).
        """
        annotated = frame.copy()

        for det in detections:
            # Draw a bright green rectangle for the bounding box.
            cv2.rectangle(
                annotated,
                (det.x1, det.y1),   # top-left corner
                (det.x2, det.y2),   # bottom-right corner
                (0, 255, 0),        # colour: BGR green
                2                   # line thickness in pixels
            )

            # Create a label string: "bottle 0.87"
            label = f'{det.class_name} {det.confidence:.2f}'

            # Put the label just above the bounding box.
            # cv2.putText() expects integer coordinates.
            label_y = max(det.y1 - 10, 20)   # don't go above the image top
            cv2.putText(
                annotated,
                label,
                (det.x1, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,          # font scale
                (0, 255, 0),  # colour: BGR green
                2,            # line thickness
                cv2.LINE_AA   # anti-aliased rendering for smooth text
            )

        return annotated


def main(args=None):
    """Entry point — called by `ros2 run plastic_bottle_detection bottle_detector_node.py`."""
    # rclpy.init() initialises the ROS2 Python client library.
    # It must be called before creating any nodes.
    rclpy.init(args=args)

    try:
        node = BottleDetectorNode()
        # rclpy.spin() blocks here and processes incoming messages by calling
        # the registered callbacks (e.g. _image_callback) as they arrive.
        # It returns only when the node is shut down (e.g. Ctrl-C).
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        # Log unexpected errors before shutting down.
        rclpy.logging.get_logger('bottle_detector_node').error(
            f'Unhandled exception: {e}'
        )
        raise
    finally:
        # Always clean up the node and shut down rclpy, even on error.
        # Without this, background threads may not terminate cleanly.
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
