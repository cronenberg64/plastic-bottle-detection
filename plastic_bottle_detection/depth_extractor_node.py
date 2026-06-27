#!/usr/bin/env python3
"""
depth_extractor_node.py — Node 2: 3D Position Extraction
=========================================================

What this file does
-------------------
This ROS2 node takes 2D bottle detections from bottle_detector_node and gives
each detection a *3D position* in the camera's coordinate frame.

It does this by:
  1. Subscribing to the bounding boxes produced by bottle_detector_node.
  2. Subscribing to the aligned depth image from the RealSense camera.
  3. *Synchronising* both streams in time so each detection is paired with the
     depth frame captured at (approximately) the same moment.
  4. For each detected bottle, reading the depth at the centre of the bounding
     box and using the camera's intrinsic parameters to convert the 2D pixel +
     depth into a real-world 3D (x, y, z) position in metres.

Inputs
------
  Subscribed topic : /bottle_detection/detections
                     (plastic_bottle_detection/DetectionArray)
    2D bounding box detections from bottle_detector_node.

  Subscribed topic : /camera/aligned_depth_to_color/image_raw
                     (sensor_msgs/Image, 16UC1 — depth in millimetres)
    Aligned depth image from the RealSense.
    "Aligned" means the depth has been warped to match the colour camera's
    viewpoint, so pixel (u, v) in the colour image corresponds to the exact
    same physical point as pixel (u, v) in this depth image.

  Subscribed topic : /camera/color/camera_info
                     (sensor_msgs/CameraInfo — read ONCE at startup)
    Contains the camera intrinsics (focal lengths and principal point) needed
    for 3D back-projection.

Outputs
-------
  Published topic  : /bottle_detection/detections_3d
                     (plastic_bottle_detection/DetectionArray)
    Same as the input detections but with center_x_3d, center_y_3d,
    center_z_3d populated in metres (in the camera frame).

Parameters (loaded from config/params.yaml)
-------------------------------------------
  depth_patch_size  (int)   : Size of the NxN patch for median depth sampling.
                              Default: 5
  max_depth_meters  (float) : Detections beyond this range are skipped.
                              Default: 5.0
  min_depth_meters  (float) : Detections closer than this are skipped.
                              Default: 0.1

How to run
----------
  # Run this node alone (bottle_detector_node must already be running):
  ros2 run plastic_bottle_detection depth_extractor_node.py

  # Or use the launch file to start everything at once:
  ros2 launch plastic_bottle_detection bottle_detection.launch.py

Dependencies
------------
  pip: numpy, opencv-python
  apt: ros-humble-cv-bridge, ros-humble-sensor-msgs, ros-humble-message-filters
"""

import rclpy
from rclpy.node import Node

# message_filters provides time-synchronisation helpers.
# Without synchronisation, you might pair a detection from frame N with the
# depth image from frame N+3, giving wrong 3D positions.
import message_filters

from cv_bridge import CvBridge, CvBridgeError

from sensor_msgs.msg import Image, CameraInfo

from plastic_bottle_detection.msg import DetectionArray, Detection

import numpy as np

# Import our shared utility functions (see utils.py for full documentation).
from plastic_bottle_detection.utils import pixel_to_3d, get_depth_at_point


class DepthExtractorNode(Node):
    """ROS2 node that enriches 2D detections with 3D camera-frame positions.

    Lifecycle
    ---------
    1. __init__    : Declare params, subscribe to camera_info (once), set up sync.
    2. _camera_info_callback : Fires once to capture intrinsics, then unsubscribes.
    3. _sync_callback        : Called for every synchronised (detections, depth) pair.
    """

    def __init__(self):
        """Initialise parameters, subscribers, publisher, and time synchroniser."""
        super().__init__('depth_extractor_node')

        # ------------------------------------------------------------------
        # 1. Declare parameters
        # ------------------------------------------------------------------
        self.declare_parameter('depth_patch_size', 5)
        self.declare_parameter('max_depth_meters', 5.0)
        self.declare_parameter('min_depth_meters', 0.1)

        self.patch_size  = self.get_parameter('depth_patch_size').get_parameter_value().integer_value
        self.max_depth   = self.get_parameter('max_depth_meters').get_parameter_value().double_value
        self.min_depth   = self.get_parameter('min_depth_meters').get_parameter_value().double_value

        # ------------------------------------------------------------------
        # 2. Camera intrinsics storage
        #    These values come from /camera/color/camera_info.
        #    The K matrix (3x3) is stored as a flat 9-element array:
        #      K = [fx,  0, cx,
        #            0, fy, cy,
        #            0,  0,  1]
        #    So:  fx = K[0], fy = K[4], cx = K[2], cy = K[5]
        #
        #    Meaning:
        #      fx, fy = focal lengths in pixels (how "zoomed in" the camera is)
        #      cx, cy = principal point (where the optical axis intersects the
        #               image plane — usually near the image centre)
        # ------------------------------------------------------------------
        self.fx = None
        self.fy = None
        self.cx_cam = None   # cx from camera (not to be confused with pixel cx)
        self.cy_cam = None
        self.intrinsics_received = False

        # ------------------------------------------------------------------
        # 3. cv_bridge instance (shared, not created per-callback)
        # ------------------------------------------------------------------
        self.bridge = CvBridge()

        # ------------------------------------------------------------------
        # 4. Subscribe to camera_info ONCE to grab the intrinsics.
        #    The intrinsics don't change during a session, so we read them
        #    once and then stop listening to save CPU.
        # ------------------------------------------------------------------
        self.camera_info_sub = self.create_subscription(
            CameraInfo,
            '/camera/color/camera_info',
            self._camera_info_callback,
            10
        )
        self.get_logger().info('Waiting for camera intrinsics from /camera/color/camera_info ...')

        # ------------------------------------------------------------------
        # 5. Set up approximate time synchronisation
        #
        #    Why approximate sync?
        #    ----------------------
        #    bottle_detector_node takes time to run YOLO inference on each
        #    frame, so the DetectionArray message it publishes has a DIFFERENT
        #    timestamp than when the frame was originally captured.  The aligned
        #    depth image is published with the original capture timestamp.
        #    Using *exact* time sync would never find a match.
        #
        #    ApproximateTimeSynchronizer groups messages whose timestamps are
        #    within `slop` seconds of each other.  A slop of 0.1 s (100 ms)
        #    works well for typical YOLO inference latency on CPU.
        # ------------------------------------------------------------------
        self.detection_sub = message_filters.Subscriber(
            self,
            DetectionArray,
            '/bottle_detection/detections'
        )
        self.depth_sub = message_filters.Subscriber(
            self,
            Image,
            '/camera/aligned_depth_to_color/image_raw'
        )

        # queue_size=10 : how many messages to keep buffered while waiting
        #                 for a matching message on the other topic.
        # slop=0.1      : tolerate up to 100 ms timestamp mismatch.
        # allow_headerless=False : both messages must have headers with stamps.
        self.sync = message_filters.ApproximateTimeSynchronizer(
            [self.detection_sub, self.depth_sub],
            queue_size=10,
            slop=0.1
        )
        self.sync.registerCallback(self._sync_callback)

        # ------------------------------------------------------------------
        # 6. Publisher for 3D-enriched detections
        # ------------------------------------------------------------------
        self.pub_3d = self.create_publisher(
            DetectionArray,
            '/bottle_detection/detections_3d',
            10
        )

        self.get_logger().info('depth_extractor_node ready.  Waiting for intrinsics before processing detections.')

    # ------------------------------------------------------------------
    # Camera info callback — runs ONCE, then we stop listening
    # ------------------------------------------------------------------

    def _camera_info_callback(self, msg: CameraInfo):
        """Extract camera intrinsics from the CameraInfo message.

        This callback fires every time a CameraInfo message arrives on
        /camera/color/camera_info.  After successfully extracting the
        intrinsics, we destroy the subscriber so this function is never
        called again — the intrinsics are constant for a given camera session.

        Parameters
        ----------
        msg : sensor_msgs/CameraInfo
            Camera calibration data.  msg.K is the 3x3 intrinsic matrix
            stored as a flat list of 9 floats in row-major order.
        """
        # Extract the four intrinsic values we need from the K matrix.
        # K is a 1D array of 9 values representing a 3×3 matrix in row-major
        # order: [K[0], K[1], K[2],   →  [fx,  0,  cx,
        #          K[3], K[4], K[5],       0,  fy,  cy,
        #          K[6], K[7], K[8]]       0,   0,   1]
        self.fx     = msg.k[0]   # horizontal focal length in pixels
        self.fy     = msg.k[4]   # vertical focal length in pixels
        self.cx_cam = msg.k[2]   # principal point x (column)
        self.cy_cam = msg.k[5]   # principal point y (row)

        self.intrinsics_received = True

        self.get_logger().info(
            f'Camera intrinsics received: '
            f'fx={self.fx:.2f}, fy={self.fy:.2f}, '
            f'cx={self.cx_cam:.2f}, cy={self.cy_cam:.2f}'
        )

        # Destroy the subscription — we no longer need camera_info updates.
        # This frees a small amount of CPU and avoids redundant callbacks.
        self.destroy_subscription(self.camera_info_sub)
        self.get_logger().info('camera_info subscription closed (intrinsics captured).')

    # ------------------------------------------------------------------
    # Synchronised callback — runs for every matched (detections, depth) pair
    # ------------------------------------------------------------------

    def _sync_callback(self, detection_array_msg: DetectionArray, depth_msg: Image):
        """Process a synchronised pair of (detections, depth image).

        Called by ApproximateTimeSynchronizer each time a DetectionArray and a
        depth Image message are found with close-enough timestamps.

        Parameters
        ----------
        detection_array_msg : DetectionArray
            2D bounding box detections from bottle_detector_node.
        depth_msg : sensor_msgs/Image
            The aligned depth frame (16UC1, values in millimetres).
        """
        # Guard: only process once we have the camera intrinsics.
        if not self.intrinsics_received:
            self.get_logger().warn('Dropping detection pair — intrinsics not yet received.')
            return

        # Guard: skip if no detections (empty array is still published by
        # bottle_detector_node to keep timestamps flowing).
        if not detection_array_msg.detections:
            # Publish the empty array anyway so downstream nodes stay in sync.
            self.pub_3d.publish(detection_array_msg)
            return

        # ------------------------------------------------------------------
        # Step A: Convert ROS depth image → numpy array
        #
        #   The RealSense publishes depth as 16-bit unsigned integers (uint16)
        #   where each value represents depth in MILLIMETRES.
        #   Maximum representable depth: 65535 mm ≈ 65.5 metres.
        #   passthrough encoding: cv_bridge leaves the data exactly as-is.
        # ------------------------------------------------------------------
        try:
            depth_image = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
        except CvBridgeError as e:
            self.get_logger().error(f'Failed to convert depth image: {e}')
            return

        # Ensure the array is uint16 as expected.
        if depth_image.dtype != np.uint16:
            self.get_logger().warn(
                f'Unexpected depth dtype: {depth_image.dtype}.  Expected uint16.'
            )
            depth_image = depth_image.astype(np.uint16)

        # ------------------------------------------------------------------
        # Step B: Build the 3D detection array
        #
        #   We copy the original message structure and populate 3D fields.
        # ------------------------------------------------------------------
        output_msg = DetectionArray()
        output_msg.header = detection_array_msg.header

        for det_in in detection_array_msg.detections:
            # ------------------------------------------------------------------
            # Step B1: Compute the bounding box centre pixel
            #
            #   The centre of the bottle in the image is roughly the midpoint
            #   of the bounding box.  This is where we sample depth.
            # ------------------------------------------------------------------
            u_center = int((det_in.x1 + det_in.x2) / 2.0)  # column (x-axis)
            v_center = int((det_in.y1 + det_in.y2) / 2.0)  # row    (y-axis)

            # ------------------------------------------------------------------
            # Step B2: Sample depth at the bounding box centre
            #
            #   get_depth_at_point() returns the MEDIAN depth over a small patch
            #   around (u_center, v_center).  The median is used instead of a
            #   single pixel because:
            #     - Depth sensors are noisy; individual pixels can be 0 (no
            #       reading) or wildly wrong due to surface properties.
            #     - Transparent and reflective surfaces (like plastic bottles!)
            #       scatter infrared poorly, causing many zero/missing pixels.
            #     - The median of a patch gives a robust estimate as long as
            #       more than half the pixels have valid readings.
            #
            #   The returned value is in MILLIMETRES (mm).
            # ------------------------------------------------------------------
            depth_mm = get_depth_at_point(
                depth_image,
                u=u_center,
                v=v_center,
                patch_size=self.patch_size
            )

            # Skip this detection if there is no depth reading at all.
            if depth_mm == 0.0:
                self.get_logger().warn(
                    f'No depth at centre ({u_center}, {v_center}) for detection '
                    f'"{det_in.class_name}".  Skipping (object may be transparent '
                    f'or out of sensor range).'
                )
                continue

            # ------------------------------------------------------------------
            # Step B3: Convert depth from millimetres → metres
            #
            #   All ROS2 conventions use SI units (metres).
            #   The RealSense depth image is in mm to preserve integer precision
            #   at short ranges (1 count = 1 mm precision vs 0.001 m).
            # ------------------------------------------------------------------
            depth_m = depth_mm / 1000.0

            # ------------------------------------------------------------------
            # Step B4: Apply depth range filters
            #
            #   Readings outside [min_depth, max_depth] are unreliable:
            #     - Below min_depth (e.g. < 0.1 m): the sensor is too close and
            #       the stereo baseline can't triangulate accurately.
            #     - Above max_depth (e.g. > 5.0 m): RealSense D435 accuracy
            #       degrades significantly beyond ~3-4 metres.
            # ------------------------------------------------------------------
            if depth_m < self.min_depth:
                self.get_logger().warn(
                    f'Detection too close ({depth_m:.2f} m < {self.min_depth} m).  Skipping.'
                )
                continue

            if depth_m > self.max_depth:
                self.get_logger().warn(
                    f'Detection too far ({depth_m:.2f} m > {self.max_depth} m).  Skipping.'
                )
                continue

            # ------------------------------------------------------------------
            # Step B5: Back-project 2D pixel + depth → 3D point
            #
            #   pixel_to_3d() implements the pinhole camera model (see utils.py
            #   for the full derivation and formula explanation).
            #
            #   Result is in the CAMERA OPTICAL FRAME:
            #     +x = right,  +y = down,  +z = forward (away from camera)
            #
            #   Example: a bottle 1.5 m straight ahead of the camera:
            #     u_center ≈ cx_cam, v_center ≈ cy_cam   (centre of image)
            #     → x ≈ 0.0, y ≈ 0.0, z ≈ 1.5
            # ------------------------------------------------------------------
            x_3d, y_3d, z_3d = pixel_to_3d(
                u=u_center,
                v=v_center,
                depth_m=depth_m,
                fx=self.fx,
                fy=self.fy,
                cx=self.cx_cam,
                cy=self.cy_cam
            )

            # ------------------------------------------------------------------
            # Step B6: Build the output Detection message
            #   Copy all 2D fields from the input and add the 3D position.
            # ------------------------------------------------------------------
            det_out = Detection()
            det_out.class_name  = det_in.class_name
            det_out.confidence  = det_in.confidence
            det_out.x1          = det_in.x1
            det_out.y1          = det_in.y1
            det_out.x2          = det_in.x2
            det_out.y2          = det_in.y2
            det_out.center_x_3d = float(x_3d)
            det_out.center_y_3d = float(y_3d)
            det_out.center_z_3d = float(z_3d)

            output_msg.detections.append(det_out)

            self.get_logger().info(
                f'Bottle detected at 3D pos: '
                f'x={x_3d:.3f} m, y={y_3d:.3f} m, z={z_3d:.3f} m '
                f'(conf={det_in.confidence:.2f})'
            )

        # Publish even if some detections were skipped (no depth).
        self.pub_3d.publish(output_msg)


def main(args=None):
    """Entry point — called by `ros2 run plastic_bottle_detection depth_extractor_node.py`."""
    rclpy.init(args=args)

    try:
        node = DepthExtractorNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        rclpy.logging.get_logger('depth_extractor_node').error(
            f'Unhandled exception: {e}'
        )
        raise
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
