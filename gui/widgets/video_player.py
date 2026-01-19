"""Video player widget with frame-by-frame controls and visualization overlays."""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QSize
from PyQt6.QtGui import QImage, QPixmap, QPainter, QColor, QPen, QFont
from PyQt6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QFrame,
    QSizePolicy,
    QFileDialog,
)

from gui.theme import COLORS


@dataclass
class FrameAnnotations:
    """Annotations to overlay on a video frame."""

    # Ball detection
    ball_center: Optional[tuple] = None  # (x, y)
    ball_radius: Optional[float] = None
    ball_confidence: Optional[float] = None

    # AprilTag detections
    tag_corners: Optional[list] = None  # List of 4x2 arrays
    tag_ids: Optional[list] = None
    tag_centers: Optional[list] = None

    # 3D position info
    position_3d: Optional[tuple] = None  # (x, y, z)
    depth_m: Optional[float] = None

    # Trajectory points (for visualization)
    trajectory_points_2d: Optional[list] = None  # List of (x, y) points

    # Debug info
    debug_mask: Optional[np.ndarray] = None


class VideoPlayerWidget(QWidget):
    """Modern video player with detection visualization."""

    # Signals
    frame_changed = pyqtSignal(int)  # Emitted when frame changes
    video_loaded = pyqtSignal(str, float, int)  # path, fps, frame_count
    playback_started = pyqtSignal()
    playback_stopped = pyqtSignal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)

        self._video_path: Optional[str] = None
        self._cap: Optional[cv2.VideoCapture] = None
        self._current_frame: Optional[np.ndarray] = None
        self._current_frame_idx: int = 0
        self._total_frames: int = 0
        self._fps: float = 30.0
        self._is_playing: bool = False
        self._playback_speed: float = 1.0

        # Visualization options
        self._show_ball: bool = True
        self._show_tags: bool = True
        self._show_trajectory: bool = True
        self._show_debug_mask: bool = False
        self._show_grid: bool = False
        self._show_info_overlay: bool = True

        # Current annotations
        self._annotations: Optional[FrameAnnotations] = None

        # Callback for frame processing
        self._frame_processor: Optional[Callable] = None

        self._setup_ui()
        self._setup_timer()

    def _setup_ui(self) -> None:
        """Setup the user interface."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        # Video display area
        self._video_label = QLabel()
        self._video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._video_label.setMinimumSize(640, 480)
        self._video_label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self._video_label.setStyleSheet(f"""
            QLabel {{
                background-color: {COLORS["bg_tertiary"]};
                border-radius: 8px;
                border: 1px solid {COLORS["border"]};
            }}
        """)

        # Placeholder text
        self._video_label.setText("Drop video here or click 'Load Video'")

        layout.addWidget(self._video_label, 1)

        # Timeline slider
        timeline_layout = QHBoxLayout()
        timeline_layout.setSpacing(12)

        self._time_label = QLabel("00:00.000")
        self._time_label.setStyleSheet(f"color: {COLORS['text_secondary']}; font-family: monospace;")
        self._time_label.setFixedWidth(80)

        self._timeline_slider = QSlider(Qt.Orientation.Horizontal)
        self._timeline_slider.setMinimum(0)
        self._timeline_slider.setMaximum(100)
        self._timeline_slider.setValue(0)
        self._timeline_slider.valueChanged.connect(self._on_slider_changed)
        self._timeline_slider.sliderPressed.connect(self._on_slider_pressed)
        self._timeline_slider.sliderReleased.connect(self._on_slider_released)

        self._duration_label = QLabel("00:00.000")
        self._duration_label.setStyleSheet(f"color: {COLORS['text_secondary']}; font-family: monospace;")
        self._duration_label.setFixedWidth(80)
        self._duration_label.setAlignment(Qt.AlignmentFlag.AlignRight)

        timeline_layout.addWidget(self._time_label)
        timeline_layout.addWidget(self._timeline_slider, 1)
        timeline_layout.addWidget(self._duration_label)

        layout.addLayout(timeline_layout)

        # Control buttons
        controls_layout = QHBoxLayout()
        controls_layout.setSpacing(8)

        # Load button
        self._load_btn = QPushButton("📁 Load Video")
        self._load_btn.setProperty("class", "secondary")
        self._load_btn.clicked.connect(self._load_video_dialog)
        controls_layout.addWidget(self._load_btn)

        controls_layout.addStretch()

        # Frame navigation
        self._prev_frame_btn = QPushButton("⏮")
        self._prev_frame_btn.setProperty("class", "icon")
        self._prev_frame_btn.setToolTip("Previous frame (←)")
        self._prev_frame_btn.clicked.connect(self.prev_frame)

        self._play_btn = QPushButton("▶")
        self._play_btn.setFixedSize(48, 48)
        self._play_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {COLORS["accent"]};
                border-radius: 24px;
                font-size: 18px;
            }}
            QPushButton:hover {{
                background-color: {COLORS["accent_hover"]};
            }}
        """)
        self._play_btn.clicked.connect(self.toggle_playback)

        self._next_frame_btn = QPushButton("⏭")
        self._next_frame_btn.setProperty("class", "icon")
        self._next_frame_btn.setToolTip("Next frame (→)")
        self._next_frame_btn.clicked.connect(self.next_frame)

        controls_layout.addWidget(self._prev_frame_btn)
        controls_layout.addWidget(self._play_btn)
        controls_layout.addWidget(self._next_frame_btn)

        controls_layout.addStretch()

        # Speed control
        speed_label = QLabel("Speed:")
        speed_label.setStyleSheet(f"color: {COLORS['text_secondary']};")
        self._speed_spin = QSpinBox()
        self._speed_spin.setRange(1, 100)
        self._speed_spin.setValue(100)
        self._speed_spin.setSuffix("%")
        self._speed_spin.setFixedWidth(80)
        self._speed_spin.valueChanged.connect(self._on_speed_changed)

        controls_layout.addWidget(speed_label)
        controls_layout.addWidget(self._speed_spin)

        # Frame counter
        self._frame_label = QLabel("Frame: 0 / 0")
        self._frame_label.setStyleSheet(f"color: {COLORS['text_secondary']}; font-family: monospace;")
        self._frame_label.setFixedWidth(140)
        self._frame_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        controls_layout.addWidget(self._frame_label)

        layout.addLayout(controls_layout)

    def _setup_timer(self) -> None:
        """Setup playback timer."""
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._on_timer_tick)

    def _load_video_dialog(self) -> None:
        """Open file dialog to load video."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Video File",
            "",
            "Video Files (*.mp4 *.avi *.mov *.mkv *.webm);;All Files (*)",
        )
        if path:
            self.load_video(path)

    def load_video(self, path: str) -> bool:
        """Load a video file.

        Args:
            path: Path to video file

        Returns:
            True if loaded successfully
        """
        if self._cap is not None:
            self._cap.release()

        self._cap = cv2.VideoCapture(path)
        if not self._cap.isOpened():
            return False

        self._video_path = path
        self._fps = self._cap.get(cv2.CAP_PROP_FPS)
        self._total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._current_frame_idx = 0

        # Update UI
        self._timeline_slider.setMaximum(max(0, self._total_frames - 1))
        self._timeline_slider.setValue(0)
        self._update_time_labels()

        # Load first frame
        self._seek_frame(0)

        # Emit signal
        self.video_loaded.emit(path, self._fps, self._total_frames)

        return True

    def _seek_frame(self, frame_idx: int) -> None:
        """Seek to specific frame."""
        if self._cap is None:
            return

        frame_idx = max(0, min(frame_idx, self._total_frames - 1))
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)

        ret, frame = self._cap.read()
        if ret:
            self._current_frame = frame
            self._current_frame_idx = frame_idx

            # Process frame if callback is set
            if self._frame_processor is not None:
                self._annotations = self._frame_processor(frame, frame_idx)

            self._display_frame()
            self._update_time_labels()
            self.frame_changed.emit(frame_idx)

    def _display_frame(self) -> None:
        """Display current frame with annotations."""
        if self._current_frame is None:
            return

        # Create display frame
        display = self._current_frame.copy()

        # Draw annotations
        if self._annotations is not None:
            display = self._draw_annotations(display, self._annotations)

        # Draw info overlay
        if self._show_info_overlay:
            display = self._draw_info_overlay(display)

        # Convert to Qt format
        rgb_frame = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        bytes_per_line = ch * w

        qt_image = QImage(
            rgb_frame.data, w, h, bytes_per_line, QImage.Format.Format_RGB888
        )

        # Scale to fit label while maintaining aspect ratio
        label_size = self._video_label.size()
        scaled_pixmap = QPixmap.fromImage(qt_image).scaled(
            label_size,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )

        self._video_label.setPixmap(scaled_pixmap)

    def _draw_annotations(
        self, frame: np.ndarray, annotations: FrameAnnotations
    ) -> np.ndarray:
        """Draw detection annotations on frame."""
        output = frame.copy()

        # Draw trajectory history
        if self._show_trajectory and annotations.trajectory_points_2d:
            points = annotations.trajectory_points_2d
            for i in range(1, len(points)):
                alpha = i / len(points)
                color = (
                    int(79 * alpha),
                    int(70 * alpha),
                    int(229 * alpha),
                )
                cv2.line(
                    output,
                    tuple(map(int, points[i - 1])),
                    tuple(map(int, points[i])),
                    color,
                    2,
                )

        # Draw AprilTags
        if self._show_tags and annotations.tag_corners:
            for i, corners in enumerate(annotations.tag_corners):
                corners = np.array(corners, dtype=np.int32)

                # Draw tag outline
                cv2.polylines(output, [corners], True, (0, 255, 0), 2)

                # Draw corner points
                for j, corner in enumerate(corners):
                    color = (255, 0, 0) if j == 0 else (0, 255, 0)
                    cv2.circle(output, tuple(corner), 4, color, -1)

                # Draw tag ID
                if annotations.tag_ids and i < len(annotations.tag_ids):
                    center = np.mean(corners, axis=0).astype(int)
                    cv2.putText(
                        output,
                        f"ID:{annotations.tag_ids[i]}",
                        tuple(center + [5, -10]),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 0),
                        2,
                    )

        # Draw ball detection
        if self._show_ball and annotations.ball_center:
            center = tuple(map(int, annotations.ball_center))
            radius = int(annotations.ball_radius or 20)

            # Outer glow
            cv2.circle(output, center, radius + 4, (79, 70, 229), 2)

            # Main circle
            cv2.circle(output, center, radius, (0, 255, 255), 2)

            # Center crosshair
            cv2.line(
                output,
                (center[0] - 8, center[1]),
                (center[0] + 8, center[1]),
                (0, 255, 255),
                1,
            )
            cv2.line(
                output,
                (center[0], center[1] - 8),
                (center[0], center[1] + 8),
                (0, 255, 255),
                1,
            )

            # Confidence badge
            if annotations.ball_confidence:
                conf_text = f"{annotations.ball_confidence:.0%}"
                cv2.putText(
                    output,
                    conf_text,
                    (center[0] + radius + 5, center[1] + 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 255),
                    1,
                )

        return output

    def _draw_info_overlay(self, frame: np.ndarray) -> np.ndarray:
        """Draw information overlay on frame."""
        output = frame.copy()
        h, w = output.shape[:2]

        # Semi-transparent background for info
        overlay = output.copy()
        cv2.rectangle(overlay, (10, 10), (250, 90), (26, 26, 46), -1)
        cv2.addWeighted(overlay, 0.7, output, 0.3, 0, output)

        # Frame info
        y = 30
        cv2.putText(
            output,
            f"Frame: {self._current_frame_idx + 1}/{self._total_frames}",
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (248, 250, 252),
            1,
        )

        y += 20
        time_s = self._current_frame_idx / self._fps if self._fps > 0 else 0
        cv2.putText(
            output,
            f"Time: {time_s:.3f}s",
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (248, 250, 252),
            1,
        )

        # 3D position if available
        if self._annotations and self._annotations.position_3d:
            y += 20
            pos = self._annotations.position_3d
            cv2.putText(
                output,
                f"Pos: ({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f})m",
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1,
            )

        return output

    def _update_time_labels(self) -> None:
        """Update time display labels."""
        if self._fps <= 0:
            return

        current_time = self._current_frame_idx / self._fps
        total_time = self._total_frames / self._fps

        self._time_label.setText(self._format_time(current_time))
        self._duration_label.setText(self._format_time(total_time))
        self._frame_label.setText(
            f"Frame: {self._current_frame_idx + 1} / {self._total_frames}"
        )

    def _format_time(self, seconds: float) -> str:
        """Format time as MM:SS.mmm."""
        mins = int(seconds // 60)
        secs = seconds % 60
        return f"{mins:02d}:{secs:06.3f}"

    def _on_slider_changed(self, value: int) -> None:
        """Handle slider value change."""
        if not self._is_playing:
            self._seek_frame(value)

    def _on_slider_pressed(self) -> None:
        """Handle slider press - pause playback."""
        if self._is_playing:
            self._timer.stop()

    def _on_slider_released(self) -> None:
        """Handle slider release - resume if was playing."""
        if self._is_playing:
            self._timer.start()

    def _on_speed_changed(self, value: int) -> None:
        """Handle speed change."""
        self._playback_speed = value / 100.0
        if self._is_playing:
            self._update_timer_interval()

    def _update_timer_interval(self) -> None:
        """Update timer interval based on FPS and speed."""
        if self._fps > 0:
            interval = int(1000 / (self._fps * self._playback_speed))
            self._timer.setInterval(max(1, interval))

    def _on_timer_tick(self) -> None:
        """Handle playback timer tick."""
        next_frame = self._current_frame_idx + 1
        if next_frame >= self._total_frames:
            self.stop_playback()
            return

        self._seek_frame(next_frame)
        self._timeline_slider.blockSignals(True)
        self._timeline_slider.setValue(next_frame)
        self._timeline_slider.blockSignals(False)

    def toggle_playback(self) -> None:
        """Toggle play/pause."""
        if self._is_playing:
            self.stop_playback()
        else:
            self.start_playback()

    def start_playback(self) -> None:
        """Start video playback."""
        if self._cap is None:
            return

        self._is_playing = True
        self._play_btn.setText("⏸")
        self._update_timer_interval()
        self._timer.start()
        self.playback_started.emit()

    def stop_playback(self) -> None:
        """Stop video playback."""
        self._is_playing = False
        self._play_btn.setText("▶")
        self._timer.stop()
        self.playback_stopped.emit()

    def next_frame(self) -> None:
        """Go to next frame."""
        self._seek_frame(self._current_frame_idx + 1)
        self._timeline_slider.setValue(self._current_frame_idx)

    def prev_frame(self) -> None:
        """Go to previous frame."""
        self._seek_frame(self._current_frame_idx - 1)
        self._timeline_slider.setValue(self._current_frame_idx)

    def set_frame_processor(self, processor: Callable) -> None:
        """Set callback for frame processing.

        Args:
            processor: Function(frame, frame_idx) -> FrameAnnotations
        """
        self._frame_processor = processor

    def set_annotations(self, annotations: FrameAnnotations) -> None:
        """Set annotations for current frame."""
        self._annotations = annotations
        self._display_frame()

    def refresh_display(self) -> None:
        """Refresh the current frame display."""
        self._display_frame()

    @property
    def current_frame(self) -> Optional[np.ndarray]:
        """Get current frame."""
        return self._current_frame

    @property
    def current_frame_idx(self) -> int:
        """Get current frame index."""
        return self._current_frame_idx

    @property
    def fps(self) -> float:
        """Get video FPS."""
        return self._fps

    @property
    def total_frames(self) -> int:
        """Get total frame count."""
        return self._total_frames

    @property
    def video_path(self) -> Optional[str]:
        """Get loaded video path."""
        return self._video_path

    def set_show_ball(self, show: bool) -> None:
        self._show_ball = show
        self._display_frame()

    def set_show_tags(self, show: bool) -> None:
        self._show_tags = show
        self._display_frame()

    def set_show_trajectory(self, show: bool) -> None:
        self._show_trajectory = show
        self._display_frame()

    def set_show_info_overlay(self, show: bool) -> None:
        self._show_info_overlay = show
        self._display_frame()

    def closeEvent(self, event) -> None:
        """Clean up on close."""
        if self._cap is not None:
            self._cap.release()
        super().closeEvent(event)
