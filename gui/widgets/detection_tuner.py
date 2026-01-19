"""Ball detection tuner widget with real-time debug visualization."""

from typing import Optional

import cv2
import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QComboBox,
    QCheckBox,
    QFrame,
    QSizePolicy,
    QScrollArea,
    QGridLayout,
)

from gui.theme import COLORS
from detection.ball import (
    BallDetector,
    DetectionDebugInfo,
    RejectionReason,
    CandidateInfo,
)
from config import BallConfig


class DebugViewLabel(QLabel):
    """Label widget for displaying debug images."""

    def __init__(self, title: str, parent: Optional[QWidget] = None):
        super().__init__(parent)

        self._title = title
        self._image_data = None  # Keep reference to prevent garbage collection
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(200, 150)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.setStyleSheet(f"""
            QLabel {{
                background-color: {COLORS["bg_tertiary"]};
                border: 1px solid {COLORS["border"]};
                border-radius: 4px;
            }}
        """)
        self.setText(title)

    def set_image(self, image: np.ndarray, is_mask: bool = False) -> None:
        """Set the display image.

        Args:
            image: Image to display (BGR or grayscale)
            is_mask: If True, image is a binary mask
        """
        if image is None:
            self.setText(self._title)
            self._image_data = None
            return

        try:
            # Convert to display format
            if len(image.shape) == 2:
                # Grayscale/mask
                if is_mask:
                    display = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                else:
                    display = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            else:
                display = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Make contiguous copy and store reference
            self._image_data = np.ascontiguousarray(display).copy()

            h, w = self._image_data.shape[:2]
            ch = 3
            bytes_per_line = ch * w

            # Create QImage and immediately copy it to avoid memory issues
            qt_image = QImage(
                self._image_data.data, w, h, bytes_per_line, QImage.Format.Format_RGB888
            ).copy()  # .copy() creates a deep copy, making Qt own the data

            # Scale to fit
            scaled = QPixmap.fromImage(qt_image).scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.setPixmap(scaled)
        except Exception as e:
            self.setText(f"Error: {e}")


class CandidateListWidget(QWidget):
    """Widget showing list of detection candidates with their status."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        # Header
        header = QLabel("Detection Candidates")
        header.setStyleSheet(f"""
            font-weight: 600;
            color: {COLORS['text_primary']};
            padding: 4px;
        """)
        layout.addWidget(header)

        # Scroll area for candidates
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet(f"""
            QScrollArea {{
                border: 1px solid {COLORS["border"]};
                border-radius: 4px;
                background-color: {COLORS["bg_tertiary"]};
            }}
        """)

        self._content = QWidget()
        self._content_layout = QVBoxLayout(self._content)
        self._content_layout.setContentsMargins(4, 4, 4, 4)
        self._content_layout.setSpacing(2)
        self._content_layout.addStretch()

        scroll.setWidget(self._content)
        layout.addWidget(scroll, 1)

        # Legend
        legend = QLabel(
            "<span style='color:#00ff00'>Green=OK</span> | "
            "<span style='color:#808080'>Gray=Small</span> | "
            "<span style='color:#ffa500'>Orange=Shape</span> | "
            "<span style='color:#ff00ff'>Magenta=Radius</span>"
        )
        legend.setStyleSheet(f"font-size: 10px; color: {COLORS['text_muted']};")
        legend.setWordWrap(True)
        layout.addWidget(legend)

    def set_candidates(self, candidates: list[CandidateInfo]) -> None:
        """Update the candidate list."""
        # Clear existing
        while self._content_layout.count() > 1:
            item = self._content_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        if not candidates:
            no_data = QLabel("No contours found")
            no_data.setStyleSheet(f"color: {COLORS['text_muted']}; font-style: italic;")
            self._content_layout.insertWidget(0, no_data)
            return

        # Color mapping
        colors = {
            RejectionReason.ACCEPTED: "#00ff00",
            RejectionReason.AREA_TOO_SMALL: "#808080",
            RejectionReason.LOW_CIRCULARITY: "#ffa500",
            RejectionReason.RADIUS_TOO_SMALL: "#ff00ff",
            RejectionReason.RADIUS_TOO_LARGE: "#0088ff",
        }

        # Sort: accepted first, then by area
        sorted_candidates = sorted(
            candidates,
            key=lambda c: (c.rejection_reason != RejectionReason.ACCEPTED, -c.area),
        )

        for i, candidate in enumerate(sorted_candidates):
            color = colors.get(candidate.rejection_reason, "#ffffff")

            if candidate.rejection_reason == RejectionReason.ACCEPTED:
                text = f"#{i+1} ACCEPTED - conf={candidate.confidence:.0%}"
            else:
                text = f"#{i+1} {candidate.rejection_reason.value}"

            details = f"area={int(candidate.area)}, r={candidate.radius_px:.1f}, circ={candidate.circularity:.2f}"

            label = QLabel(f"<span style='color:{color}'>{text}</span><br>"
                          f"<span style='color:{COLORS['text_muted']}; font-size:10px'>{details}</span>")
            label.setStyleSheet(f"""
                padding: 4px;
                background-color: {COLORS["bg_card"]};
                border-radius: 3px;
            """)
            self._content_layout.insertWidget(i, label)


class DetectionTunerWidget(QWidget):
    """Widget for tuning ball detection parameters with real-time feedback."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)

        self._current_frame: Optional[np.ndarray] = None
        self._debug_info: Optional[DetectionDebugInfo] = None
        self._config: BallConfig = BallConfig()

        self._setup_ui()

    def _setup_ui(self) -> None:
        """Setup the user interface."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        # Title and controls
        header = QHBoxLayout()

        title = QLabel("Detection Tuner")
        title.setStyleSheet(f"font-size: 14px; font-weight: 600; color: {COLORS['text_primary']};")
        header.addWidget(title)

        header.addStretch()

        # View mode selector
        view_label = QLabel("View:")
        view_label.setStyleSheet(f"color: {COLORS['text_secondary']};")
        header.addWidget(view_label)

        self._view_mode = QComboBox()
        self._view_mode.addItems([
            "All Views",
            "HSV Mask",
            "Morphed Mask",
            "Candidates",
            "Final Result",
        ])
        self._view_mode.currentIndexChanged.connect(self._on_view_changed)
        self._view_mode.setFixedWidth(120)
        header.addWidget(self._view_mode)

        # Show rejected checkbox
        self._show_rejected = QCheckBox("Show Rejected")
        self._show_rejected.setChecked(True)
        self._show_rejected.stateChanged.connect(self._refresh_display)
        header.addWidget(self._show_rejected)

        layout.addLayout(header)

        # Main content - grid of debug views
        self._view_container = QWidget()
        self._grid_layout = QGridLayout(self._view_container)
        self._grid_layout.setContentsMargins(0, 0, 0, 0)
        self._grid_layout.setSpacing(8)

        # Create debug view labels
        self._original_view = DebugViewLabel("Original")
        self._hsv_mask_view = DebugViewLabel("HSV Mask")
        self._morphed_view = DebugViewLabel("After Morph")
        self._candidates_view = DebugViewLabel("All Candidates")
        self._result_view = DebugViewLabel("Final Detection")

        # Candidate list
        self._candidate_list = CandidateListWidget()

        # Default: all views in 2x3 grid
        self._setup_all_views_layout()

        layout.addWidget(self._view_container, 1)

        # Stats bar
        self._stats_label = QLabel("Load a frame to begin tuning")
        self._stats_label.setStyleSheet(f"""
            color: {COLORS['text_secondary']};
            padding: 4px 8px;
            background-color: {COLORS['bg_card']};
            border-radius: 4px;
            font-family: 'Menlo', 'Monaco', 'Courier New';
        """)
        layout.addWidget(self._stats_label)

    def _setup_all_views_layout(self) -> None:
        """Setup grid layout showing all views."""
        # Clear existing
        for i in reversed(range(self._grid_layout.count())):
            item = self._grid_layout.takeAt(i)
            if item.widget():
                item.widget().setParent(None)

        # 2x3 grid
        self._grid_layout.addWidget(self._original_view, 0, 0)
        self._grid_layout.addWidget(self._hsv_mask_view, 0, 1)
        self._grid_layout.addWidget(self._morphed_view, 0, 2)
        self._grid_layout.addWidget(self._candidates_view, 1, 0)
        self._grid_layout.addWidget(self._result_view, 1, 1)
        self._grid_layout.addWidget(self._candidate_list, 1, 2)

        # Make all visible
        self._original_view.show()
        self._hsv_mask_view.show()
        self._morphed_view.show()
        self._candidates_view.show()
        self._result_view.show()
        self._candidate_list.show()

    def _setup_single_view_layout(self, widget: QWidget) -> None:
        """Setup layout showing single view."""
        for i in reversed(range(self._grid_layout.count())):
            item = self._grid_layout.takeAt(i)
            if item.widget():
                item.widget().setParent(None)

        self._grid_layout.addWidget(widget, 0, 0)
        widget.show()

    def _on_view_changed(self, index: int) -> None:
        """Handle view mode change."""
        if index == 0:  # All Views
            self._setup_all_views_layout()
        elif index == 1:  # HSV Mask
            self._setup_single_view_layout(self._hsv_mask_view)
        elif index == 2:  # Morphed Mask
            self._setup_single_view_layout(self._morphed_view)
        elif index == 3:  # Candidates
            self._setup_single_view_layout(self._candidates_view)
        elif index == 4:  # Final Result
            self._setup_single_view_layout(self._result_view)

        self._refresh_display()

    def set_config(self, config: BallConfig) -> None:
        """Update the ball detection config."""
        self._config = config
        if self._current_frame is not None:
            self._run_detection()

    def set_frame(self, frame: np.ndarray) -> None:
        """Set the current frame to analyze."""
        self._current_frame = frame.copy()
        self._run_detection()

    def _run_detection(self) -> None:
        """Run detection with current config and update views."""
        if self._current_frame is None:
            return

        try:
            detector = BallDetector(self._config)
            detection, self._debug_info = detector.detect_with_debug(self._current_frame)

            self._refresh_display()

            # Update stats
            if self._debug_info:
                h, w = self._current_frame.shape[:2]
                n_total = len(self._debug_info.candidates)
                n_accepted = len(self._debug_info.accepted_candidates)
                n_rejected = len(self._debug_info.rejected_candidates)

                stats = f"{w}×{h} | Contours: {n_total} | Accepted: {n_accepted} | Rejected: {n_rejected}"
                if detection:
                    stats += f" | Best conf: {detection.confidence:.0%}"
                self._stats_label.setText(stats)
        except Exception as e:
            self._stats_label.setText(f"Detection error: {e}")

    def _refresh_display(self) -> None:
        """Refresh all debug views."""
        if self._current_frame is None or self._debug_info is None:
            return

        try:
            frame = self._current_frame.copy()
            debug = self._debug_info
            show_rejected = self._show_rejected.isChecked()

            # Original with overlay
            detector = BallDetector(self._config)
            original_overlay = detector.draw_debug_overlay(frame.copy(), debug, show_rejected)
            self._original_view.set_image(original_overlay)

            # HSV mask - colorize for visibility
            hsv_colored = np.zeros((*debug.hsv_mask.shape, 3), dtype=np.uint8)
            hsv_colored[debug.hsv_mask > 0] = [0, 255, 255]  # Yellow where mask is active
            self._hsv_mask_view.set_image(hsv_colored.copy())

            # Morphed mask - colorize
            morph_colored = np.zeros((*debug.morphed_mask.shape, 3), dtype=np.uint8)
            morph_colored[debug.morphed_mask > 0] = [0, 255, 0]  # Green
            self._morphed_view.set_image(morph_colored.copy())

            # Candidates view - all contours drawn
            candidates_img = frame.copy()
            for candidate in debug.candidates:
                if not show_rejected and candidate.rejection_reason != RejectionReason.ACCEPTED:
                    continue

                color = self._get_candidate_color(candidate.rejection_reason)
                if candidate.contour is not None:
                    cv2.drawContours(candidates_img, [candidate.contour], -1, color, 2)

            self._candidates_view.set_image(candidates_img)

            # Final result - only accepted detection
            result_img = frame.copy()
            accepted = debug.accepted_candidates
            if accepted:
                best = max(accepted, key=lambda c: c.confidence)
                center = (int(best.center[0]), int(best.center[1]))
                radius = int(best.radius_px)
                cv2.circle(result_img, center, radius, (0, 255, 0), 3)
                cv2.circle(result_img, center, 5, (0, 255, 0), -1)
                cv2.putText(
                    result_img,
                    f"{best.confidence:.0%}",
                    (center[0] + radius + 5, center[1]),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 0),
                    2,
                )
            else:
                # Draw "NO DETECTION" text
                h, w = result_img.shape[:2]
                cv2.putText(
                    result_img,
                    "NO DETECTION",
                    (w // 2 - 100, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 0, 255),
                    2,
                )

            self._result_view.set_image(result_img)

            # Update candidate list
            self._candidate_list.set_candidates(debug.candidates)
        except Exception as e:
            print(f"Refresh display error: {e}")

    def _get_candidate_color(self, reason: RejectionReason) -> tuple:
        """Get BGR color for rejection reason."""
        colors = {
            RejectionReason.ACCEPTED: (0, 255, 0),  # Green
            RejectionReason.AREA_TOO_SMALL: (128, 128, 128),  # Gray
            RejectionReason.LOW_CIRCULARITY: (0, 165, 255),  # Orange
            RejectionReason.RADIUS_TOO_SMALL: (255, 0, 255),  # Magenta
            RejectionReason.RADIUS_TOO_LARGE: (255, 128, 0),  # Blue-ish
        }
        return colors.get(reason, (255, 255, 255))
