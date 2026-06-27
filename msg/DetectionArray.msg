# DetectionArray.msg
#
# A timestamped list of Detection messages.
#
# The header carries the stamp and frame_id of the SOURCE image so downstream
# nodes (e.g. depth_extractor_node) can correlate detections with the matching
# depth frame using approximate time synchronisation.

std_msgs/Header header
Detection[] detections
