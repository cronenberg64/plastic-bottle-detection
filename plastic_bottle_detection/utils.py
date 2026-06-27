"""
utils.py — Shared Utility Functions
====================================

What this file does
-------------------
Provides two reusable helper functions that are used by both ROS2 nodes:

  1. pixel_to_3d()   — Converts a 2D pixel coordinate + depth value into a
                       3D point in the camera coordinate frame using the
                       pinhole camera model.

  2. get_depth_at_point() — Safely reads a depth value from a depth image,
                            using a small patch around the target pixel and
                            returning the median to reduce noise.

Why a separate utils.py?
------------------------
Keeping shared logic in one place avoids duplication and makes it easy to
unit-test the math independently of ROS2.  Both nodes import from here.

How to run / test standalone
-----------------------------
  python3 utils.py       # runs the quick self-test at the bottom of the file

No ROS2 installation is needed to run this file on its own.

Inputs / Outputs
----------------
  pixel_to_3d()      : floats  →  (float, float, float)
  get_depth_at_point(): np.ndarray, ints  →  float or None
"""

import numpy as np


def pixel_to_3d(u: float, v: float, depth_m: float,
                fx: float, fy: float, cx: float, cy: float):
    """Convert a pixel coordinate + depth into a 3D point in the camera frame.

    This implements the **pinhole camera back-projection** (also called
    "de-projection").  The pinhole model describes how a 3D point (X, Y, Z)
    projects onto a 2D image pixel (u, v):

        u = fx * (X / Z) + cx        (horizontal projection)
        v = fy * (Y / Z) + cy        (vertical projection)

    Rearranging to solve for X, Y given u, v, Z:

        X = (u - cx) * Z / fx
        Y = (v - cy) * Z / fy
        Z = Z                         (depth is given directly)

    Camera coordinate frame convention (ROS optical frame):
        +X  →  right
        +Y  →  down
        +Z  →  forward (away from camera, along optical axis)

    Parameters
    ----------
    u : float
        Horizontal pixel coordinate (column), measured from the left edge.
    v : float
        Vertical pixel coordinate (row), measured from the top edge.
    depth_m : float
        Distance from the camera to the point along the optical axis, in metres.
    fx : float
        Horizontal focal length in pixels.  Comes from camera_info.K[0].
    fy : float
        Vertical focal length in pixels.  Comes from camera_info.K[4].
    cx : float
        Principal point x — the column where the optical axis hits the sensor.
        Comes from camera_info.K[2].
    cy : float
        Principal point y — the row where the optical axis hits the sensor.
        Comes from camera_info.K[5].

    Returns
    -------
    tuple[float, float, float]
        (x, y, z) in metres in the camera frame.
        Returns (0.0, 0.0, 0.0) if depth_m is zero or negative (invalid).

    Example
    -------
    >>> pixel_to_3d(320, 240, 1.0, 615.0, 615.0, 320.0, 240.0)
    (0.0, 0.0, 1.0)  # centre pixel at 1 m depth → on the optical axis
    """
    # Guard: a depth of zero means the sensor had no valid measurement at that
    # pixel.  Returning (0, 0, 0) lets callers detect this easily.
    if depth_m <= 0.0:
        return 0.0, 0.0, 0.0

    # Back-project using the pinhole model equations derived above.
    # Subtracting cx/cy shifts the pixel from image coordinates (origin at
    # top-left corner) to coordinates centred on the principal point, which is
    # where the pinhole model's origin lives.
    x = (u - cx) * depth_m / fx
    y = (v - cy) * depth_m / fy
    z = depth_m

    return float(x), float(y), float(z)


def get_depth_at_point(depth_image: np.ndarray, u: int, v: int,
                       patch_size: int = 5):
    """Sample the depth at pixel (u, v) using a median over a small patch.

    Why not just read depth_image[v, u] directly?
    ------------------------------------------------
    Depth sensors (including the RealSense) have noisy individual pixels.
    A single-pixel reading may be 0 (no return), a spike, or an outlier caused
    by surface properties (transparent bottles scatter IR poorly!).  Taking the
    median of an N×N neighbourhood is robust to such outliers — as long as
    *most* pixels in the patch have valid readings, the median will be a good
    estimate of the true depth.

    Note on indexing: NumPy arrays are indexed as [row, col] which maps to
    [v, u] in image coordinates (v = row = vertical = y-axis).

    Parameters
    ----------
    depth_image : np.ndarray
        A 2-D array of uint16 values representing depth in millimetres.
        This is what you get after converting the RealSense 16UC1 depth image
        with cv_bridge.
    u : int
        Horizontal pixel coordinate (column) of the target point.
    v : int
        Vertical pixel coordinate (row) of the target point.
    patch_size : int, optional
        Side length of the square sampling patch.  Default is 5 (a 5×5 patch).
        Must be a positive odd integer for symmetry, but even values also work.

    Returns
    -------
    float
        Median depth in millimetres from the valid (non-zero) pixels in the
        patch.  Returns 0.0 if all pixels in the patch are zero / invalid.

    Raises
    ------
    ValueError
        If patch_size is less than 1.
    """
    if patch_size < 1:
        raise ValueError(f"patch_size must be >= 1, got {patch_size}")

    height, width = depth_image.shape

    # Compute the half-width of the patch so we can clamp to image boundaries.
    half = patch_size // 2

    # Clamp the patch bounds so we don't read outside the image.
    # This handles edge cases where the bounding box centre is near a border.
    row_start = max(0, v - half)
    row_end   = min(height, v + half + 1)   # +1 because Python slicing is exclusive
    col_start = max(0, u - half)
    col_end   = min(width,  u + half + 1)

    # Extract the patch (a small sub-array of the depth image)
    patch = depth_image[row_start:row_end, col_start:col_end]

    # Filter out zero pixels — they represent pixels with no depth measurement.
    valid_depths = patch[patch > 0]

    if valid_depths.size == 0:
        # No valid depth readings in this patch.  The caller should handle this
        # by skipping the detection (e.g., transparent object, out of range).
        return 0.0

    # np.median returns a float64; we cast to plain float for consistency.
    return float(np.median(valid_depths))


# ---------------------------------------------------------------------------
# Quick self-test — run this file directly to verify the math.
# No ROS2 or camera required.
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    print("=== utils.py self-test ===\n")

    # Test 1: Centre pixel at 1 m depth with typical RealSense D435 intrinsics.
    # The centre pixel lies exactly on the optical axis, so x and y should be 0.
    fx, fy, cx, cy = 615.0, 615.0, 320.0, 240.0
    x, y, z = pixel_to_3d(320, 240, 1.0, fx, fy, cx, cy)
    print(f"Test 1 — Centre pixel at 1 m:  x={x:.4f}, y={y:.4f}, z={z:.4f}")
    assert x == 0.0 and y == 0.0 and z == 1.0, "Test 1 failed!"
    print("  PASS\n")

    # Test 2: Zero depth should return (0, 0, 0).
    x, y, z = pixel_to_3d(100, 100, 0.0, fx, fy, cx, cy)
    print(f"Test 2 — Zero depth:  x={x}, y={y}, z={z}")
    assert (x, y, z) == (0.0, 0.0, 0.0), "Test 2 failed!"
    print("  PASS\n")

    # Test 3: Depth sampling — create a fake 480x640 depth image.
    fake_depth = np.zeros((480, 640), dtype=np.uint16)
    # Place a 10x10 block of depth=1000 mm around pixel (320, 240)
    fake_depth[235:245, 315:325] = 1000
    depth_mm = get_depth_at_point(fake_depth, u=320, v=240, patch_size=5)
    print(f"Test 3 — Median depth in valid patch:  {depth_mm} mm")
    assert depth_mm == 1000.0, f"Test 3 failed! Got {depth_mm}"
    print("  PASS\n")

    # Test 4: All-zero patch should return 0.0.
    depth_mm_zero = get_depth_at_point(fake_depth, u=0, v=0, patch_size=5)
    print(f"Test 4 — All-zero patch:  {depth_mm_zero} mm")
    assert depth_mm_zero == 0.0, "Test 4 failed!"
    print("  PASS\n")

    print("All tests passed!")
