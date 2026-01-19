"""Frame-by-frame ball tracking with 3D reconstruction."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

import cv2
import numpy as np

from calibration.camera import CameraCalibration
from config import Config, DEFAULT_CONFIG
from detection.apriltag import AprilTagDetector, WorldPose
from detection.ball import BallDetection, BallDetector
from tracking.reconstruction import Position3D, Reconstructor


@dataclass
class TrackingResult:
    """Result for a single frame."""

    frame_number: int
    time_s: float

    # Detection results
    ball_detection: Optional[BallDetection] = None
    world_pose: Optional[WorldPose] = None

    # 3D reconstruction
    position_3d: Optional[Position3D] = None

    # Flags
    tags_detected: int = 0
    ball_found: bool = False
    position_valid: bool = False


@dataclass
class TrackingSession:
    """Complete tracking session results."""

    video_path: str
    fps: float
    total_frames: int
    results: List[TrackingResult] = field(default_factory=list)

    @property
    def valid_positions(self) -> List[TrackingResult]:
        """Get results with valid 3D positions."""
        return [r for r in self.results if r.position_valid]

    @property
    def times(self) -> np.ndarray:
        """Get array of timestamps for valid positions."""
        return np.array([r.time_s for r in self.valid_positions])

    @property
    def positions(self) -> np.ndarray:
        """Get Nx3 array of valid 3D positions."""
        return np.array(
            [r.position_3d.position for r in self.valid_positions]
        )

    @property
    def confidences(self) -> np.ndarray:
        """Get array of confidences for valid positions."""
        return np.array(
            [r.position_3d.confidence for r in self.valid_positions]
        )

    @property
    def frame_indices(self) -> np.ndarray:
        """Get array of frame indices for valid positions."""
        return np.array([r.frame_number for r in self.valid_positions])


class BallTracker:
    """Track ball through video frames and reconstruct 3D trajectory."""

    def __init__(
        self,
        calibration: CameraCalibration,
        config: Config = DEFAULT_CONFIG,
    ):
        """Initialize the tracker.

        Args:
            calibration: Camera calibration data
            config: Configuration settings
        """
        self.calibration = calibration
        self.config = config

        # Initialize detectors
        self.tag_detector = AprilTagDetector(calibration, config.apriltag)
        self.ball_detector = BallDetector(config.ball)

        # Reconstructor will be initialized when ball diameter is known
        self._reconstructor: Optional[Reconstructor] = None

        # State for tracking
        self._last_world_pose: Optional[WorldPose] = None
        self._last_expected_radius: Optional[float] = None

    def process_video(
        self,
        video_path: str | Path,
        ball_diameter_m: float,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        flip_video: bool = False,
        start_frame: int = 0,
        end_frame: int = -1,
    ) -> TrackingSession:
        """Process a video file and track the ball.

        Args:
            video_path: Path to input video file
            ball_diameter_m: Real-world ball diameter in meters
            progress_callback: Optional callback(current_frame, total_frames)
            flip_video: Whether to flip video 180 degrees
            start_frame: First frame to process (0-indexed)
            end_frame: Last frame to process (-1 means end of video)

        Returns:
            TrackingSession with all results

        Raises:
            FileNotFoundError: If video file doesn't exist
            ValueError: If video cannot be opened
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        # Initialize reconstructor
        self._reconstructor = Reconstructor(self.calibration, ball_diameter_m)

        # Reset tracking state
        self.reset()
        self.ball_detector.reset_tracking()

        # Open video
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Failed to open video: {video_path}")

        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            # Resolve frame range
            actual_start = max(0, start_frame)
            actual_end = total_frames - 1 if end_frame < 0 else min(end_frame, total_frames - 1)
            frames_to_process = actual_end - actual_start + 1

            session = TrackingSession(
                video_path=str(video_path),
                fps=fps,
                total_frames=frames_to_process,
            )

            # Seek to start frame if needed
            if actual_start > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, actual_start)

            frame_number = actual_start
            processed_count = 0
            while frame_number <= actual_end:
                ret, frame = cap.read()
                if not ret:
                    break

                # Apply flip if needed
                if flip_video:
                    frame = cv2.flip(frame, -1)

                # Process frame
                result = self.process_frame(frame, frame_number, fps)
                session.results.append(result)

                # Progress callback
                if progress_callback is not None:
                    progress_callback(processed_count, frames_to_process)

                frame_number += 1
                processed_count += 1

            return session

        finally:
            cap.release()

    def process_frame(
        self,
        frame: np.ndarray,
        frame_number: int,
        fps: float,
    ) -> TrackingResult:
        """Process a single frame.

        Args:
            frame: BGR image
            frame_number: Frame index
            fps: Video frame rate

        Returns:
            TrackingResult for this frame
        """
        time_s = frame_number / fps

        result = TrackingResult(
            frame_number=frame_number,
            time_s=time_s,
        )

        # Detect AprilTags
        tag_detections = self.tag_detector.detect(frame)
        result.tags_detected = len(tag_detections)

        # Compute world pose
        world_pose = self.tag_detector.compute_world_pose(tag_detections)
        if world_pose is not None:
            result.world_pose = world_pose
            self._last_world_pose = world_pose
        elif self._last_world_pose is not None:
            # Use last known pose if no tags visible
            result.world_pose = self._last_world_pose

        # Detect ball
        ball_detection = self.ball_detector.detect(
            frame,
            expected_radius_px=self._last_expected_radius,
        )

        if ball_detection is not None:
            result.ball_detection = ball_detection
            result.ball_found = True
            self._last_expected_radius = ball_detection.radius_px

        # Reconstruct 3D position
        if (
            result.ball_detection is not None
            and result.world_pose is not None
            and self._reconstructor is not None
        ):
            position_3d = self._reconstructor.reconstruct(
                result.ball_detection,
                result.world_pose,
            )

            # Check confidence threshold
            if position_3d.confidence >= self.config.tracking.min_confidence:
                result.position_3d = position_3d
                result.position_valid = True

                # Update expected radius for next frame
                self._last_expected_radius = (
                    self._reconstructor.estimate_expected_radius(
                        position_3d.depth_m
                    )
                )

        return result

    def reset(self) -> None:
        """Reset tracker state for a new video."""
        self._last_world_pose = None
        self._last_expected_radius = None

    def visualize_frame(
        self,
        frame: np.ndarray,
        result: TrackingResult,
        show_tags: bool = True,
        show_ball: bool = True,
        show_info: bool = True,
    ) -> np.ndarray:
        """Create visualization of tracking result.

        Args:
            frame: Original BGR image
            result: Tracking result for this frame
            show_tags: Whether to show AprilTag detections
            show_ball: Whether to show ball detection
            show_info: Whether to show text information

        Returns:
            Annotated image
        """
        output = frame.copy()

        # Draw AprilTags
        if show_tags and result.world_pose is not None:
            # Re-detect tags for visualization (or store in result)
            tag_detections = self.tag_detector.detect(frame)
            output = self.tag_detector.draw_detections(output, tag_detections)

        # Draw ball
        if show_ball and result.ball_detection is not None:
            output = self.ball_detector.draw_detection(
                output,
                result.ball_detection,
            )

        # Draw info text
        if show_info:
            y_offset = 30
            line_height = 25

            # Frame info
            cv2.putText(
                output,
                f"Frame: {result.frame_number} | Time: {result.time_s:.3f}s",
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            y_offset += line_height

            # Tags info
            cv2.putText(
                output,
                f"Tags: {result.tags_detected}",
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0) if result.tags_detected > 0 else (0, 0, 255),
                2,
            )
            y_offset += line_height

            # Ball info
            if result.position_valid and result.position_3d is not None:
                pos = result.position_3d.position
                cv2.putText(
                    output,
                    f"Pos: ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}) m",
                    (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                )
                y_offset += line_height

                cv2.putText(
                    output,
                    f"Conf: {result.position_3d.confidence:.2f}",
                    (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                )
            elif result.ball_found:
                cv2.putText(
                    output,
                    "Ball found (no 3D pose)",
                    (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 165, 255),
                    2,
                )
            else:
                cv2.putText(
                    output,
                    "Ball not detected",
                    (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2,
                )

        return output
