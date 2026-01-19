"""3D position reconstruction from 2D ball detections."""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from calibration.camera import CameraCalibration
from detection.apriltag import WorldPose
from detection.ball import BallDetection


@dataclass
class Position3D:
    """3D position with metadata."""

    position: np.ndarray  # (X, Y, Z) in world coordinates (meters)
    confidence: float  # Overall confidence
    depth_m: float  # Estimated depth from camera


class Reconstructor:
    """Reconstruct 3D ball positions from 2D detections."""

    def __init__(
        self,
        calibration: CameraCalibration,
        ball_diameter_m: float,
    ):
        """Initialize the reconstructor.

        Args:
            calibration: Camera calibration data
            ball_diameter_m: Real-world ball diameter in meters
        """
        self.calibration = calibration
        self.ball_diameter_m = ball_diameter_m
        self.ball_radius_m = ball_diameter_m / 2.0

    def reconstruct(
        self,
        ball_detection: BallDetection,
        world_pose: WorldPose,
    ) -> Position3D:
        """Reconstruct 3D ball position.

        Uses the known ball diameter to estimate depth from the apparent
        size in the image, then transforms to world coordinates.

        Args:
            ball_detection: 2D ball detection
            world_pose: Camera pose in world frame

        Returns:
            3D position in world coordinates
        """
        # Estimate depth from apparent size
        depth = self._estimate_depth(ball_detection.radius_px)

        # Get ray direction from pixel coordinates
        ray = self.calibration.pixel_to_ray(
            ball_detection.center[0],
            ball_detection.center[1],
        )

        # Scale ray by depth to get 3D position in camera frame
        position_camera = ray * depth

        # Transform to world coordinates
        position_world = world_pose.camera_to_world(position_camera)

        # Confidence combines detection confidence and depth reliability
        depth_confidence = self._compute_depth_confidence(
            ball_detection.radius_px
        )
        overall_confidence = ball_detection.confidence * depth_confidence

        return Position3D(
            position=position_world,
            confidence=overall_confidence,
            depth_m=depth,
        )

    def _estimate_depth(self, radius_px: float) -> float:
        """Estimate depth from apparent ball size.

        Using the pinhole camera model:
        depth = (focal_length × real_radius) / pixel_radius

        Args:
            radius_px: Ball radius in pixels

        Returns:
            Estimated depth in meters
        """
        if radius_px <= 0:
            return float("inf")

        # Use average focal length
        focal_length = self.calibration.focal_length

        # depth = f * r_real / r_pixel
        depth = (focal_length * self.ball_radius_m) / radius_px

        return depth

    def _compute_depth_confidence(self, radius_px: float) -> float:
        """Compute confidence in depth estimate.

        Larger apparent sizes give more reliable depth estimates.

        Args:
            radius_px: Ball radius in pixels

        Returns:
            Depth confidence (0-1)
        """
        # Confidence increases with apparent size
        # At 10 pixels radius: low confidence
        # At 50+ pixels radius: high confidence
        if radius_px <= 0:
            return 0.0

        # Sigmoid-like function
        confidence = 1.0 - np.exp(-radius_px / 30.0)
        return min(max(confidence, 0.0), 1.0)

    def estimate_expected_radius(
        self,
        depth_m: float,
    ) -> float:
        """Estimate expected ball radius in pixels at a given depth.

        Args:
            depth_m: Distance from camera in meters

        Returns:
            Expected radius in pixels
        """
        if depth_m <= 0:
            return float("inf")

        focal_length = self.calibration.focal_length
        return (focal_length * self.ball_radius_m) / depth_m

    def project_to_image(
        self,
        position_world: np.ndarray,
        world_pose: WorldPose,
    ) -> Optional[np.ndarray]:
        """Project a 3D world point to 2D image coordinates.

        Args:
            position_world: 3D position in world coordinates
            world_pose: Camera pose in world frame

        Returns:
            2D pixel coordinates (u, v), or None if behind camera
        """
        # Transform to camera coordinates
        position_camera = world_pose.world_to_camera(position_world)

        # Check if point is in front of camera
        if position_camera[2] <= 0:
            return None

        # Project to image plane
        u = (
            self.calibration.fx * position_camera[0] / position_camera[2]
            + self.calibration.cx
        )
        v = (
            self.calibration.fy * position_camera[1] / position_camera[2]
            + self.calibration.cy
        )

        return np.array([u, v])
