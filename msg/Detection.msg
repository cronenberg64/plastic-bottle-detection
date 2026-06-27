# Detection.msg
#
# Represents a single object detection result produced by the bottle_detector_node
# and optionally enriched with a 3D position by the depth_extractor_node.
#
# Field descriptions
# ------------------
#   class_name   : Human-readable COCO class label (e.g. "bottle")
#   confidence   : Detection confidence in [0.0, 1.0] from YOLO
#   x1, y1       : Top-left corner of the bounding box in pixel coordinates
#   x2, y2       : Bottom-right corner of the bounding box in pixel coordinates
#                  (xyxy format — x increases rightward, y increases downward)
#   center_*_3d  : 3D position of the bottle centre in the CAMERA frame (metres).
#                  Set to 0.0 by bottle_detector_node; populated by depth_extractor_node.
#                  Camera frame convention: x=right, y=down, z=forward (optical axis).

string class_name
float32 confidence
int32 x1
int32 y1
int32 x2
int32 y2
float32 center_x_3d
float32 center_y_3d
float32 center_z_3d
