"""AprilTag detection and pose estimation."""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
from pupil_apriltags import Detector

from calibration.camera import CameraCalibration
from config import AprilTagConfig, DEFAULT_CONFIG


@dataclass
class TagDetection:
    """Single AprilTag detection result."""

    tag_id: int
    corners: np.ndarray  # 4x2 array of corner coordinates
    center: np.ndarray  # 2D center point
    decision_margin: float  # Detection confidence

    # Pose information (if computed)
    rotation_matrix: Optional[np.ndarray] = None  # 3x3 rotation matrix
    translation: Optional[np.ndarray] = None  # 3D translation vector
    pose_error: Optional[float] = None  # Pose estimation error


@dataclass
class WorldPose:
    """Camera pose in world coordinates."""

    rotation_matrix: np.ndarray  # 3x3 rotation matrix (world to camera)
    translation: np.ndarray  # Translation vector (camera position in world)
    num_tags_used: int  # Number of tags used for averaging
    tag_ids: List[int]  # IDs of tags used
    tag_positions: Optional[List[np.ndarray]] = None  # Tag positions in world coords

    def camera_to_world(self, point_camera: np.ndarray) -> np.ndarray:
        """Transform a point from camera frame to world frame.

        Args:
            point_camera: 3D point in camera coordinates

        Returns:
            3D point in world coordinates
        """
        point_camera = np.array(point_camera).flatten()
        # R @ p_world + t = p_camera
        # p_world = R^T @ (p_camera - t)
        return self.rotation_matrix.T @ (point_camera - self.translation)

    def world_to_camera(self, point_world: np.ndarray) -> np.ndarray:
        """Transform a point from world frame to camera frame.

        Args:
            point_world: 3D point in world coordinates

        Returns:
            3D point in camera coordinates
        """
        point_world = np.array(point_world).flatten()
        return self.rotation_matrix @ point_world + self.translation


def get_tag_orientation_matrix(tag_up_axis: str) -> np.ndarray:
    """Get rotation matrix to reorient tag frame based on which axis is "up".

    The AprilTag local frame has:
    - X: pointing right along the tag
    - Y: pointing up along the tag (toward the top of the tag pattern)
    - Z: pointing out of the tag face (toward the camera when viewed normally)

    This function returns a rotation matrix R such that when applied to the
    tag frame, the specified axis becomes aligned with world +Z (up).

    Args:
        tag_up_axis: Which tag axis is up. Options:
            "+z": Tag face up (lying flat, facing ceiling) - Z -> Z
            "-z": Tag face down (lying flat, facing floor) - -Z -> Z
            "+y": Tag top up (mounted on wall, right-side up) - Y -> Z
            "-y": Tag top down (mounted on wall, upside down) - -Y -> Z
            "+x": Tag right up (mounted on wall, rotated 90° CW) - X -> Z
            "-x": Tag right down (mounted on wall, rotated 90° CCW) - -X -> Z

    Returns:
        3x3 rotation matrix to apply to tag poses
    """
    # Define rotations that map the specified tag axis to +Z
    # These are rotations applied to the tag's local coordinate system
    rotations = {
        # Tag face pointing up - no rotation needed
        "+z": np.eye(3),
        # Tag face pointing down - rotate 180° around X
        "-z": np.array([
            [1, 0, 0],
            [0, -1, 0],
            [0, 0, -1]
        ], dtype=float),
        # Tag top pointing up - rotate -90° around X (Y -> Z)
        "+y": np.array([
            [1, 0, 0],
            [0, 0, -1],
            [0, 1, 0]
        ], dtype=float),
        # Tag top pointing down - rotate 90° around X (-Y -> Z)
        "-y": np.array([
            [1, 0, 0],
            [0, 0, 1],
            [0, -1, 0]
        ], dtype=float),
        # Tag right pointing up - rotate 90° around Y (X -> Z)
        "+x": np.array([
            [0, 0, 1],
            [0, 1, 0],
            [-1, 0, 0]
        ], dtype=float),
        # Tag right pointing down - rotate -90° around Y (-X -> Z)
        "-x": np.array([
            [0, 0, -1],
            [0, 1, 0],
            [1, 0, 0]
        ], dtype=float),
    }

    return rotations.get(tag_up_axis.lower(), np.eye(3))


class AprilTagDetector:
    """AprilTag detector with pose estimation."""

    def __init__(
        self,
        calibration: CameraCalibration,
        config: AprilTagConfig = DEFAULT_CONFIG.apriltag,
    ):
        """Initialize the AprilTag detector.

        Args:
            calibration: Camera calibration data
            config: AprilTag configuration
        """
        self.calibration = calibration
        self.config = config

        # Initialize pupil-apriltags detector
        self.detector = Detector(
            families=config.family,
            nthreads=4,
            quad_decimate=config.quad_decimate,
            quad_sigma=config.quad_sigma,
            refine_edges=config.refine_edges,
            decode_sharpening=config.decode_sharpening,
        )

        # Camera parameters for pose estimation
        self.camera_params = (
            calibration.fx,
            calibration.fy,
            calibration.cx,
            calibration.cy,
        )

    def detect(
        self,
        image: np.ndarray,
        estimate_pose: bool = True,
    ) -> List[TagDetection]:
        """Detect AprilTags in an image.

        Args:
            image: Input image (BGR or grayscale)
            estimate_pose: Whether to estimate tag pose

        Returns:
            List of detected tags
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # Detect tags
        detections = self.detector.detect(
            gray,
            estimate_tag_pose=estimate_pose,
            camera_params=self.camera_params if estimate_pose else None,
            tag_size=self.config.tag_size_m if estimate_pose else None,
        )

        # Convert to our format
        results = []
        for det in detections:
            # Filter by decision margin
            if det.decision_margin < self.config.min_decision_margin:
                continue

            tag = TagDetection(
                tag_id=det.tag_id,
                corners=np.array(det.corners),
                center=np.array(det.center),
                decision_margin=det.decision_margin,
            )

            if estimate_pose and det.pose_R is not None:
                tag.rotation_matrix = np.array(det.pose_R)
                tag.translation = np.array(det.pose_t).flatten()
                tag.pose_error = det.pose_err

            results.append(tag)

        return results

    def compute_world_pose(
        self,
        detections: List[TagDetection],
    ) -> Optional[WorldPose]:
        """Compute camera pose by averaging poses from multiple tags.

        All tags are assumed to lie in the same plane (Z=0 in world coordinates).
        The world origin is at the averaged position of all tag centers.

        The tag_up_axis configuration controls which tag axis is treated as "up"
        in the world coordinate system.

        Args:
            detections: List of tag detections with pose information

        Returns:
            WorldPose if at least one tag with pose is available, None otherwise
        """
        # Filter detections that have pose information
        valid_detections = [
            d for d in detections if d.rotation_matrix is not None
        ]

        if not valid_detections:
            return None

        # Get orientation correction matrix based on config
        orientation_correction = get_tag_orientation_matrix(self.config.tag_up_axis)

        # Apply orientation correction to all rotations
        corrected_rotations = []
        corrected_translations = []
        tag_positions_world = []

        for det in valid_detections:
            # Original pose: R_tag @ p_tag + t = p_camera
            # We want: R_world @ p_world + t = p_camera
            # Where p_world = orientation_correction @ p_tag
            # So: R_world = R_tag @ orientation_correction.T
            corrected_R = det.rotation_matrix @ orientation_correction.T
            corrected_rotations.append(corrected_R)
            corrected_translations.append(det.translation)

            # Tag position in world coords (origin of tag frame transformed)
            # The tag is at the origin in its local frame, so its world position
            # is found by inverting the camera pose
            # p_world = R^T @ (p_camera - t), where p_camera = 0 for the tag origin
            # Actually, the tag center in camera frame is at det.translation
            # So the camera is at world position: R^T @ (-t) = -R^T @ t
            # And the tag is at world origin... but we want tag positions relative
            # to the averaged world origin.
            tag_positions_world.append(det.translation.copy())

        if len(valid_detections) == 1:
            # Single tag - use its pose directly
            return WorldPose(
                rotation_matrix=corrected_rotations[0],
                translation=corrected_translations[0],
                num_tags_used=1,
                tag_ids=[valid_detections[0].tag_id],
                tag_positions=[np.array([0.0, 0.0, 0.0])],  # Single tag at origin
            )

        # Multiple tags - average the poses
        avg_rotation = self._average_rotations(corrected_rotations)
        avg_translation = np.mean(corrected_translations, axis=0)

        # Compute tag positions relative to the averaged world frame
        # Each tag's position in world = R^T @ (tag_translation_camera - avg_translation)
        # But since tag is at origin of its own frame in camera space at det.translation,
        # we need the relative offset from avg_translation
        tag_world_positions = []
        for i, det in enumerate(valid_detections):
            # Position of this tag in the averaged camera frame
            offset_camera = det.translation - avg_translation
            # Transform to world
            pos_world = avg_rotation.T @ offset_camera
            # Project to ground plane (Z=0 in corrected world frame)
            pos_world[2] = 0
            tag_world_positions.append(pos_world)

        return WorldPose(
            rotation_matrix=avg_rotation,
            translation=avg_translation,
            num_tags_used=len(valid_detections),
            tag_ids=[d.tag_id for d in valid_detections],
            tag_positions=tag_world_positions,
        )

    def _average_rotations(self, rotations: List[np.ndarray]) -> np.ndarray:
        """Average multiple rotation matrices.

        Uses SVD to project the average to SO(3).

        Args:
            rotations: List of 3x3 rotation matrices

        Returns:
            Averaged 3x3 rotation matrix
        """
        # Simple averaging followed by orthogonalization
        avg = np.mean(rotations, axis=0)

        # Project to nearest rotation matrix using SVD
        U, _, Vt = np.linalg.svd(avg)
        R = U @ Vt

        # Ensure proper rotation (det = 1, not -1)
        if np.linalg.det(R) < 0:
            U[:, -1] *= -1
            R = U @ Vt

        return R

    def draw_detections(
        self,
        image: np.ndarray,
        detections: List[TagDetection],
        draw_axes: bool = True,
        axis_length: float = 0.05,
    ) -> np.ndarray:
        """Draw detected tags on image.

        Args:
            image: Input image (BGR)
            detections: List of detected tags
            draw_axes: Whether to draw coordinate axes
            axis_length: Length of axes in meters

        Returns:
            Image with detections drawn
        """
        output = image.copy()

        for det in detections:
            # Draw corners
            corners = det.corners.astype(int)
            for i in range(4):
                pt1 = tuple(corners[i])
                pt2 = tuple(corners[(i + 1) % 4])
                cv2.line(output, pt1, pt2, (0, 255, 0), 2)

            # Draw center
            center = tuple(det.center.astype(int))
            cv2.circle(output, center, 5, (0, 0, 255), -1)

            # Draw tag ID
            cv2.putText(
                output,
                f"ID: {det.tag_id}",
                (center[0] + 10, center[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 0),
                2,
            )

            # Draw axes if pose is available
            if draw_axes and det.rotation_matrix is not None:
                rvec, _ = cv2.Rodrigues(det.rotation_matrix)
                tvec = det.translation.reshape(3, 1)
                cv2.drawFrameAxes(
                    output,
                    self.calibration.camera_matrix,
                    self.calibration.dist_coeffs,
                    rvec,
                    tvec,
                    axis_length,
                )

        return output
