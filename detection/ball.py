"""Yellow ball detection using HSV color filtering and contour analysis."""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple

import cv2
import numpy as np

from config import BallConfig, DEFAULT_CONFIG


class RejectionReason(Enum):
    """Reasons why a candidate was rejected."""
    ACCEPTED = "Accepted"
    AREA_TOO_SMALL = "Area too small"
    LOW_CIRCULARITY = "Low circularity"
    RADIUS_TOO_SMALL = "Radius too small"
    RADIUS_TOO_LARGE = "Radius too large"


@dataclass
class CandidateInfo:
    """Information about a detection candidate (accepted or rejected)."""
    center: Tuple[float, float]  # (x, y) in pixels
    radius_px: float
    area: float
    circularity: float
    confidence: float
    rejection_reason: RejectionReason
    contour: Optional[np.ndarray] = None


@dataclass
class DetectionDebugInfo:
    """Debug information from ball detection."""
    # Intermediate images
    hsv_mask: np.ndarray  # Binary mask after HSV filtering
    morphed_mask: np.ndarray  # Mask after morphological operations

    # All candidates with their status
    candidates: List[CandidateInfo] = field(default_factory=list)

    # Detection parameters used
    hsv_lower: Tuple[int, int, int] = (0, 0, 0)
    hsv_upper: Tuple[int, int, int] = (180, 255, 255)
    min_area: int = 100
    min_circularity: float = 0.7
    expected_radius: Optional[float] = None

    @property
    def accepted_candidates(self) -> List[CandidateInfo]:
        """Get only accepted candidates."""
        return [c for c in self.candidates if c.rejection_reason == RejectionReason.ACCEPTED]

    @property
    def rejected_candidates(self) -> List[CandidateInfo]:
        """Get only rejected candidates."""
        return [c for c in self.candidates if c.rejection_reason != RejectionReason.ACCEPTED]


@dataclass
class BallDetection:
    """Single ball detection result."""

    center: np.ndarray  # 2D center point (u, v) in pixels
    radius_px: float  # Radius in pixels
    confidence: float  # Detection confidence (0-1)
    contour: Optional[np.ndarray] = None  # Original contour points


class BallDetector:
    """Yellow ball detector using HSV color filtering."""

    def __init__(self, config: BallConfig = DEFAULT_CONFIG.ball):
        """Initialize the ball detector.

        Args:
            config: Ball detection configuration
        """
        self.config = config
        self._last_radius: Optional[float] = None
        self._last_center: Optional[np.ndarray] = None
        self._last_velocity: Optional[np.ndarray] = None
        self._prediction_frames: int = 0  # How many frames since last detection

    def detect(
        self,
        image: np.ndarray,
        expected_radius_px: Optional[float] = None,
    ) -> Optional[BallDetection]:
        """Detect the yellow ball in an image.

        Args:
            image: Input image (BGR)
            expected_radius_px: Expected ball radius in pixels (for filtering)

        Returns:
            BallDetection if found, None otherwise
        """
        h, w = image.shape[:2]

        # Apply slight Gaussian blur to reduce noise and motion blur artifacts
        blurred = cv2.GaussianBlur(image, (5, 5), 0)

        # Convert to HSV
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

        # Create yellow mask
        mask = cv2.inRange(
            hsv,
            np.array(self.config.hsv_lower),
            np.array(self.config.hsv_upper),
        )

        # Morphological operations to clean up the mask
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.config.morph_kernel_size, self.config.morph_kernel_size),
        )
        # Close small gaps first, then open to remove noise
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.dilate(mask, kernel, iterations=1)

        # Find contours
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        if not contours:
            self._prediction_frames += 1
            return None

        # Predict expected position based on last detection and velocity
        predicted_center = None
        if self._last_center is not None:
            predicted_center = self._last_center.copy()
            if self._last_velocity is not None and self._prediction_frames < 5:
                # Simple linear prediction
                predicted_center += self._last_velocity * (self._prediction_frames + 1)
            # Clamp to image bounds
            predicted_center[0] = np.clip(predicted_center[0], 0, w)
            predicted_center[1] = np.clip(predicted_center[1], 0, h)

        # Find the best candidate
        candidates = []
        for contour in contours:
            # Filter by area
            area = cv2.contourArea(contour)
            if area < self.config.min_contour_area:
                continue

            # Fit minimum enclosing circle
            (cx, cy), radius = cv2.minEnclosingCircle(contour)

            # Check circularity
            circularity = self._compute_circularity(contour, radius)
            if circularity < self.config.min_circularity:
                continue

            # Check radius against expected size if provided
            if expected_radius_px is not None:
                min_r = expected_radius_px * self.config.min_radius_ratio
                max_r = expected_radius_px * self.config.max_radius_ratio
                if not (min_r <= radius <= max_r):
                    continue

            # Compute confidence based on circularity and size match
            confidence = self._compute_confidence(
                circularity,
                radius,
                expected_radius_px,
            )

            # Boost confidence if close to predicted position
            if predicted_center is not None:
                dist = np.sqrt((cx - predicted_center[0])**2 + (cy - predicted_center[1])**2)
                # If within 2x radius of prediction, boost confidence
                max_dist = (expected_radius_px or radius) * 4
                if dist < max_dist:
                    proximity_bonus = 0.2 * (1 - dist / max_dist)
                    confidence = min(1.0, confidence + proximity_bonus)

            candidates.append(
                BallDetection(
                    center=np.array([cx, cy]),
                    radius_px=radius,
                    confidence=confidence,
                    contour=contour,
                )
            )

        if not candidates:
            self._prediction_frames += 1
            return None

        # Return the best candidate (highest confidence)
        best = max(candidates, key=lambda d: d.confidence)

        # Update tracking state
        if self._last_center is not None:
            self._last_velocity = best.center - self._last_center
        self._last_center = best.center.copy()
        self._last_radius = best.radius_px
        self._prediction_frames = 0

        return best

    def detect_all(
        self,
        image: np.ndarray,
        expected_radius_px: Optional[float] = None,
    ) -> List[BallDetection]:
        """Detect all yellow ball candidates in an image.

        Args:
            image: Input image (BGR)
            expected_radius_px: Expected ball radius in pixels (for filtering)

        Returns:
            List of all valid BallDetection candidates
        """
        # Convert to HSV
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # Create yellow mask
        mask = cv2.inRange(
            hsv,
            np.array(self.config.hsv_lower),
            np.array(self.config.hsv_upper),
        )

        # Morphological operations to clean up the mask
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.config.morph_kernel_size, self.config.morph_kernel_size),
        )
        mask = cv2.erode(mask, kernel, iterations=1)
        mask = cv2.dilate(mask, kernel, iterations=2)

        # Find contours
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.config.min_contour_area:
                continue

            (cx, cy), radius = cv2.minEnclosingCircle(contour)
            circularity = self._compute_circularity(contour, radius)

            if circularity < self.config.min_circularity:
                continue

            if expected_radius_px is not None:
                min_r = expected_radius_px * self.config.min_radius_ratio
                max_r = expected_radius_px * self.config.max_radius_ratio
                if not (min_r <= radius <= max_r):
                    continue

            confidence = self._compute_confidence(
                circularity,
                radius,
                expected_radius_px,
            )

            candidates.append(
                BallDetection(
                    center=np.array([cx, cy]),
                    radius_px=radius,
                    confidence=confidence,
                    contour=contour,
                )
            )

        return sorted(candidates, key=lambda d: d.confidence, reverse=True)

    def _compute_circularity(
        self,
        contour: np.ndarray,
        radius: float,
    ) -> float:
        """Compute circularity of a contour.

        Args:
            contour: Contour points
            radius: Radius of minimum enclosing circle

        Returns:
            Circularity score (0-1, 1 = perfect circle)
        """
        area = cv2.contourArea(contour)
        expected_area = np.pi * radius * radius

        if expected_area == 0:
            return 0.0

        return min(area / expected_area, 1.0)

    def _compute_confidence(
        self,
        circularity: float,
        radius: float,
        expected_radius_px: Optional[float],
    ) -> float:
        """Compute detection confidence.

        Args:
            circularity: Contour circularity
            radius: Detected radius
            expected_radius_px: Expected radius (if known)

        Returns:
            Confidence score (0-1)
        """
        # Base confidence from circularity
        confidence = circularity

        # Adjust based on size match if expected radius is known
        if expected_radius_px is not None and expected_radius_px > 0:
            size_ratio = min(radius, expected_radius_px) / max(
                radius, expected_radius_px
            )
            confidence *= size_ratio

        return confidence

    @property
    def last_radius(self) -> Optional[float]:
        """Get the last detected ball radius."""
        return self._last_radius

    def reset_tracking(self) -> None:
        """Reset tracking state for a new video."""
        self._last_radius = None
        self._last_center = None
        self._last_velocity = None
        self._prediction_frames = 0

    def get_mask(self, image: np.ndarray) -> np.ndarray:
        """Get the yellow color mask for debugging.

        Args:
            image: Input image (BGR)

        Returns:
            Binary mask image
        """
        # Apply same blur as detection
        blurred = cv2.GaussianBlur(image, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(
            hsv,
            np.array(self.config.hsv_lower),
            np.array(self.config.hsv_upper),
        )

        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.config.morph_kernel_size, self.config.morph_kernel_size),
        )
        # Use same morphology as detection
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.dilate(mask, kernel, iterations=1)

        return mask

    def draw_detection(
        self,
        image: np.ndarray,
        detection: BallDetection,
        color: Tuple[int, int, int] = (0, 255, 255),
    ) -> np.ndarray:
        """Draw a ball detection on an image.

        Args:
            image: Input image (BGR)
            detection: Ball detection to draw
            color: Circle color (BGR)

        Returns:
            Image with detection drawn
        """
        output = image.copy()

        center = tuple(detection.center.astype(int))
        radius = int(detection.radius_px)

        # Draw circle
        cv2.circle(output, center, radius, color, 2)

        # Draw center point
        cv2.circle(output, center, 3, (0, 0, 255), -1)

        # Draw confidence
        cv2.putText(
            output,
            f"conf: {detection.confidence:.2f}",
            (center[0] + radius + 5, center[1]),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
        )

        return output

    def detect_with_debug(
        self,
        image: np.ndarray,
        expected_radius_px: Optional[float] = None,
    ) -> Tuple[Optional[BallDetection], DetectionDebugInfo]:
        """Detect ball with full debug information.

        Args:
            image: Input image (BGR)
            expected_radius_px: Expected ball radius in pixels

        Returns:
            Tuple of (best detection or None, debug info)
        """
        # Apply same blur as detection
        blurred = cv2.GaussianBlur(image, (5, 5), 0)

        # Convert to HSV
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

        # Create raw HSV mask (before morphological operations)
        hsv_mask = cv2.inRange(
            hsv,
            np.array(self.config.hsv_lower),
            np.array(self.config.hsv_upper),
        )

        # Apply morphological operations (same as detect method)
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.config.morph_kernel_size, self.config.morph_kernel_size),
        )
        morphed_mask = cv2.morphologyEx(hsv_mask.copy(), cv2.MORPH_CLOSE, kernel, iterations=1)
        morphed_mask = cv2.morphologyEx(morphed_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        morphed_mask = cv2.dilate(morphed_mask, kernel, iterations=1)

        # Initialize debug info
        debug_info = DetectionDebugInfo(
            hsv_mask=hsv_mask,
            morphed_mask=morphed_mask,
            hsv_lower=self.config.hsv_lower,
            hsv_upper=self.config.hsv_upper,
            min_area=self.config.min_contour_area,
            min_circularity=self.config.min_circularity,
            expected_radius=expected_radius_px,
        )

        # Find contours
        contours, _ = cv2.findContours(
            morphed_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        accepted_detections = []

        for contour in contours:
            area = cv2.contourArea(contour)
            (cx, cy), radius = cv2.minEnclosingCircle(contour)

            # Calculate circularity
            circularity = self._compute_circularity(contour, radius) if radius > 0 else 0

            # Determine rejection reason
            rejection_reason = RejectionReason.ACCEPTED
            confidence = 0.0

            if area < self.config.min_contour_area:
                rejection_reason = RejectionReason.AREA_TOO_SMALL
            elif circularity < self.config.min_circularity:
                rejection_reason = RejectionReason.LOW_CIRCULARITY
            elif expected_radius_px is not None:
                min_r = expected_radius_px * self.config.min_radius_ratio
                max_r = expected_radius_px * self.config.max_radius_ratio
                if radius < min_r:
                    rejection_reason = RejectionReason.RADIUS_TOO_SMALL
                elif radius > max_r:
                    rejection_reason = RejectionReason.RADIUS_TOO_LARGE

            # Calculate confidence for accepted candidates
            if rejection_reason == RejectionReason.ACCEPTED:
                confidence = self._compute_confidence(
                    circularity, radius, expected_radius_px
                )

            candidate = CandidateInfo(
                center=(cx, cy),
                radius_px=radius,
                area=area,
                circularity=circularity,
                confidence=confidence,
                rejection_reason=rejection_reason,
                contour=contour,
            )
            debug_info.candidates.append(candidate)

            if rejection_reason == RejectionReason.ACCEPTED:
                accepted_detections.append(
                    BallDetection(
                        center=np.array([cx, cy]),
                        radius_px=radius,
                        confidence=confidence,
                        contour=contour,
                    )
                )

        # Return best detection
        if not accepted_detections:
            return None, debug_info

        best = max(accepted_detections, key=lambda d: d.confidence)
        self._last_radius = best.radius_px
        return best, debug_info

    def draw_debug_overlay(
        self,
        image: np.ndarray,
        debug_info: DetectionDebugInfo,
        show_rejected: bool = True,
    ) -> np.ndarray:
        """Draw debug overlay showing all candidates.

        Args:
            image: Input image (BGR)
            debug_info: Debug information from detect_with_debug
            show_rejected: Whether to show rejected candidates

        Returns:
            Image with debug overlay
        """
        output = image.copy()

        # Color scheme for different rejection reasons
        colors = {
            RejectionReason.ACCEPTED: (0, 255, 0),  # Green
            RejectionReason.AREA_TOO_SMALL: (128, 128, 128),  # Gray
            RejectionReason.LOW_CIRCULARITY: (0, 165, 255),  # Orange
            RejectionReason.RADIUS_TOO_SMALL: (255, 0, 255),  # Magenta
            RejectionReason.RADIUS_TOO_LARGE: (255, 0, 0),  # Blue
        }

        for candidate in debug_info.candidates:
            if not show_rejected and candidate.rejection_reason != RejectionReason.ACCEPTED:
                continue

            color = colors.get(candidate.rejection_reason, (255, 255, 255))
            center = (int(candidate.center[0]), int(candidate.center[1]))
            radius = max(int(candidate.radius_px), 5)

            # Draw circle
            thickness = 2 if candidate.rejection_reason == RejectionReason.ACCEPTED else 1
            cv2.circle(output, center, radius, color, thickness)

            # Draw center
            cv2.circle(output, center, 3, color, -1)

            # Draw label
            label = f"{candidate.rejection_reason.value}"
            if candidate.rejection_reason == RejectionReason.ACCEPTED:
                label = f"OK {candidate.confidence:.0%}"
            elif candidate.rejection_reason == RejectionReason.LOW_CIRCULARITY:
                label = f"circ={candidate.circularity:.2f}"
            elif candidate.rejection_reason == RejectionReason.AREA_TOO_SMALL:
                label = f"area={int(candidate.area)}"

            cv2.putText(
                output,
                label,
                (center[0] + radius + 3, center[1]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1,
            )

        return output
