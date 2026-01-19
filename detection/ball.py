"""Yellow ball detection using HSV color filtering and contour analysis."""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from config import BallConfig, DEFAULT_CONFIG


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

        if not contours:
            return None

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

            candidates.append(
                BallDetection(
                    center=np.array([cx, cy]),
                    radius_px=radius,
                    confidence=confidence,
                    contour=contour,
                )
            )

        if not candidates:
            return None

        # Return the best candidate (highest confidence)
        best = max(candidates, key=lambda d: d.confidence)
        self._last_radius = best.radius_px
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

    def get_mask(self, image: np.ndarray) -> np.ndarray:
        """Get the yellow color mask for debugging.

        Args:
            image: Input image (BGR)

        Returns:
            Binary mask image
        """
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(
            hsv,
            np.array(self.config.hsv_lower),
            np.array(self.config.hsv_upper),
        )

        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.config.morph_kernel_size, self.config.morph_kernel_size),
        )
        mask = cv2.erode(mask, kernel, iterations=1)
        mask = cv2.dilate(mask, kernel, iterations=2)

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
