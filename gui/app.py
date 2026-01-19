"""Main application window for ball trajectory tracking GUI."""

import sys
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QSplitter,
    QTabWidget,
    QMessageBox,
    QStatusBar,
)

from gui.theme import DARK_STYLESHEET, COLORS
from gui.widgets.video_player import VideoPlayerWidget, FrameAnnotations
from gui.widgets.parameter_panel import ParameterPanel
from gui.widgets.visualization_3d import Trajectory3DWidget
from gui.widgets.log_panel import LogPanel, ProcessingStatus
from gui.widgets.results_panel import ResultsPanel
from gui.widgets.detection_tuner import DetectionTunerWidget

from calibration.camera import CameraCalibration
from config import Config
from detection.apriltag import AprilTagDetector, TagDetection
from detection.ball import BallDetector, BallDetection
from tracking.reconstruction import Reconstructor
from tracking.tracker import BallTracker, TrackingSession
from physics.parabola import ParabolaFitter, FittedTrajectory
from physics.trajectory import TrajectoryAnalyzer, TrajectoryAnalysis
from output.json_export import TrajectoryExporter


class ProcessingWorker(QThread):
    """Background worker for video processing."""

    progress = pyqtSignal(int, int, str)  # current, total, message
    frame_processed = pyqtSignal(int, object)  # frame_idx, result
    finished = pyqtSignal(object)  # TrackingSession
    error = pyqtSignal(str)

    def __init__(
        self,
        video_path: str,
        calibration: CameraCalibration,
        config: Config,
    ):
        super().__init__()

        self.video_path = video_path
        self.calibration = calibration
        self.config = config
        self._cancelled = False

    def run(self) -> None:
        """Run the processing."""
        try:
            tracker = BallTracker(self.calibration, self.config)

            # Get video info
            cap = cv2.VideoCapture(self.video_path)
            if not cap.isOpened():
                self.error.emit(f"Failed to open video: {self.video_path}")
                return

            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()

            # Process with progress
            def progress_callback(current: int, total: int) -> None:
                if self._cancelled:
                    raise InterruptedError("Processing cancelled")
                self.progress.emit(current, total, f"Processing frame {current}/{total}")

            session = tracker.process_video(
                self.video_path,
                self.config.ball.diameter_m,
                progress_callback=progress_callback,
            )

            if not self._cancelled:
                self.finished.emit(session)

        except InterruptedError:
            pass
        except Exception as e:
            self.error.emit(str(e))

    def cancel(self) -> None:
        """Cancel processing."""
        self._cancelled = True


class MainWindow(QMainWindow):
    """Main application window."""

    def __init__(self):
        super().__init__()

        self._calibration: Optional[CameraCalibration] = None
        self._session: Optional[TrackingSession] = None
        self._trajectory: Optional[FittedTrajectory] = None
        self._analysis: Optional[TrajectoryAnalysis] = None
        self._worker: Optional[ProcessingWorker] = None

        # Detection cache for visualization
        self._detection_cache: Dict[int, FrameAnnotations] = {}
        self._trajectory_history: List[tuple] = []

        self._setup_ui()
        self._connect_signals()

    def _setup_ui(self) -> None:
        """Setup the user interface."""
        self.setWindowTitle("Shot-Fit - Ball Trajectory Tracker")
        self.setMinimumSize(1400, 900)
        self.resize(1600, 1000)

        # Apply dark theme
        self.setStyleSheet(DARK_STYLESHEET)

        # Central widget
        central = QWidget()
        self.setCentralWidget(central)

        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(8)

        # Left panel - Parameters
        self._param_panel = ParameterPanel()
        self._param_panel.setFixedWidth(320)
        main_layout.addWidget(self._param_panel)

        # Center - Main content
        center_layout = QVBoxLayout()
        center_layout.setSpacing(8)

        # Video player
        self._video_player = VideoPlayerWidget()
        center_layout.addWidget(self._video_player, 2)

        # Processing status
        self._status_widget = ProcessingStatus()
        center_layout.addWidget(self._status_widget)

        main_layout.addLayout(center_layout, 1)

        # Right panel - Tabs for detection tuner, 3D view, results, and log
        right_tabs = QTabWidget()
        right_tabs.setFixedWidth(500)

        # Detection tuner tab (first for easy access during tuning)
        self._detection_tuner = DetectionTunerWidget()
        right_tabs.addTab(self._detection_tuner, "Tuner")

        # 3D visualization tab
        self._trajectory_3d = Trajectory3DWidget()
        right_tabs.addTab(self._trajectory_3d, "3D View")

        # Results tab
        self._results_panel = ResultsPanel()
        right_tabs.addTab(self._results_panel, "Results")

        # Log tab
        self._log_panel = LogPanel()
        right_tabs.addTab(self._log_panel, "Log")

        main_layout.addWidget(right_tabs)

        # Status bar
        self._status_bar = QStatusBar()
        self._status_bar.setStyleSheet(f"""
            QStatusBar {{
                background-color: {COLORS["bg_secondary"]};
                border-top: 1px solid {COLORS["border"]};
                padding: 4px;
            }}
        """)
        self.setStatusBar(self._status_bar)
        self._status_bar.showMessage("Ready - Load a video to begin")

    def _connect_signals(self) -> None:
        """Connect widget signals."""
        # Video player
        self._video_player.video_loaded.connect(self._on_video_loaded)
        self._video_player.frame_changed.connect(self._on_frame_changed)

        # Parameters
        self._param_panel.calibration_loaded.connect(self._on_calibration_loaded)
        self._param_panel.parameters_changed.connect(self._on_params_changed)
        self._param_panel.process_requested.connect(self._start_processing)

        # Processing status
        self._status_widget.cancelled.connect(self._cancel_processing)

        # Results
        self._results_panel.export_requested.connect(self._export_results)

    def _on_video_loaded(self, path: str, fps: float, frame_count: int) -> None:
        """Handle video loaded."""
        self._log_panel.info(f"Loaded video: {Path(path).name}")
        self._log_panel.info(f"  FPS: {fps:.2f}, Frames: {frame_count}")
        self._status_bar.showMessage(f"Video loaded: {Path(path).name}")

        # Clear previous results
        self._detection_cache.clear()
        self._trajectory_history.clear()
        self._session = None
        self._trajectory = None
        self._analysis = None
        self._trajectory_3d.clear()
        self._results_panel.clear()

        # Set frame processor for live preview
        self._video_player.set_frame_processor(self._process_frame_preview)

    def _on_calibration_loaded(self, path: str) -> None:
        """Handle calibration loaded."""
        try:
            self._calibration = CameraCalibration.from_file(path)
            self._log_panel.success(f"Loaded calibration: {Path(path).name}")
            self._log_panel.info(f"  Focal length: {self._calibration.focal_length:.1f} px")
            if self._calibration.image_size:
                self._log_panel.info(f"  Image size: {self._calibration.image_size[0]}x{self._calibration.image_size[1]}")
            self._status_bar.showMessage("Calibration loaded successfully")
        except Exception as e:
            self._log_panel.error(f"Failed to load calibration: {e}")
            self._calibration = None

    def _on_params_changed(self) -> None:
        """Handle parameter change."""
        # Update video player visualization settings
        self._video_player.set_show_ball(self._param_panel.show_ball)
        self._video_player.set_show_tags(self._param_panel.show_tags)
        self._video_player.set_show_trajectory(self._param_panel.show_trajectory)
        self._video_player.set_show_info_overlay(self._param_panel.show_info)

        # Clear cache to force re-detection with new params
        self._detection_cache.clear()

        # Update detection tuner with new config
        self._detection_tuner.set_config(self._param_panel.config.ball)

        # Refresh display
        self._video_player.refresh_display()

    def _on_frame_changed(self, frame_idx: int) -> None:
        """Handle frame change."""
        # Update 3D view current time marker
        if self._trajectory is not None and self._video_player.fps > 0:
            time = frame_idx / self._video_player.fps
            self._trajectory_3d.set_current_time(time)

        # Update detection tuner with current frame
        current_frame = self._video_player.current_frame
        if current_frame is not None:
            self._detection_tuner.set_frame(current_frame)

    def _process_frame_preview(
        self, frame: np.ndarray, frame_idx: int
    ) -> Optional[FrameAnnotations]:
        """Process frame for preview (detection only, no 3D reconstruction)."""
        # Check cache
        if frame_idx in self._detection_cache:
            return self._detection_cache[frame_idx]

        if self._calibration is None:
            return None

        config = self._param_panel.config
        annotations = FrameAnnotations()

        try:
            # Detect AprilTags
            tag_detector = AprilTagDetector(self._calibration, config.apriltag)
            tag_detections = tag_detector.detect(frame)

            if tag_detections:
                annotations.tag_corners = [d.corners for d in tag_detections]
                annotations.tag_ids = [d.tag_id for d in tag_detections]
                annotations.tag_centers = [d.center for d in tag_detections]

            # Detect ball
            ball_detector = BallDetector(config.ball)
            ball_detection = ball_detector.detect(frame)

            if ball_detection is not None:
                annotations.ball_center = tuple(ball_detection.center)
                annotations.ball_radius = ball_detection.radius_px
                annotations.ball_confidence = ball_detection.confidence

                # Add to trajectory history (for 2D trail)
                self._trajectory_history.append(
                    (frame_idx, tuple(ball_detection.center))
                )

                # Keep last 30 points
                if len(self._trajectory_history) > 30:
                    self._trajectory_history = self._trajectory_history[-30:]

                # Set trajectory points for visualization
                annotations.trajectory_points_2d = [
                    pt for _, pt in self._trajectory_history
                ]

            # Cache result
            self._detection_cache[frame_idx] = annotations

        except Exception as e:
            self._log_panel.debug(f"Preview error frame {frame_idx}: {e}")

        return annotations

    def _start_processing(self) -> None:
        """Start full video processing."""
        # Validate inputs
        if self._video_player.video_path is None:
            QMessageBox.warning(self, "No Video", "Please load a video first.")
            return

        if self._calibration is None:
            QMessageBox.warning(
                self, "No Calibration", "Please load a camera calibration file."
            )
            return

        if self._worker is not None and self._worker.isRunning():
            return

        self._log_panel.info("Starting video processing...")
        self._status_widget.start_processing("Processing video...")

        # Create worker
        self._worker = ProcessingWorker(
            self._video_player.video_path,
            self._calibration,
            self._param_panel.config,
        )

        self._worker.progress.connect(self._on_processing_progress)
        self._worker.finished.connect(self._on_processing_finished)
        self._worker.error.connect(self._on_processing_error)

        self._worker.start()

    def _cancel_processing(self) -> None:
        """Cancel current processing."""
        if self._worker is not None:
            self._worker.cancel()
            self._log_panel.warning("Processing cancelled")
            self._status_widget.finish_processing(False, "Cancelled")

    def _on_processing_progress(
        self, current: int, total: int, message: str
    ) -> None:
        """Handle processing progress update."""
        self._status_widget.update_progress(current, total, message)
        self._log_panel.set_progress(current, total, message)

    def _on_processing_finished(self, session: TrackingSession) -> None:
        """Handle processing completion."""
        self._session = session
        self._log_panel.hide_progress()

        valid_count = len(session.valid_positions)
        total_count = len(session.results)

        self._log_panel.success(f"Processing complete!")
        self._log_panel.info(f"  Valid detections: {valid_count}/{total_count}")

        if valid_count < 5:
            self._status_widget.finish_processing(
                False, f"Not enough points ({valid_count})"
            )
            self._log_panel.error("Not enough valid positions for trajectory fitting")
            return

        # Fit trajectory
        self._log_panel.info("Fitting trajectory...")
        config = self._param_panel.config
        fitter = ParabolaFitter(config.physics)

        self._trajectory = fitter.fit_with_outlier_rejection(
            session.times,
            session.positions,
            session.confidences,
        )

        if self._trajectory is None:
            self._status_widget.finish_processing(False, "Fitting failed")
            self._log_panel.error("Trajectory fitting failed")
            return

        self._log_panel.info(f"  R² = {self._trajectory.r_squared:.6f}")
        self._log_panel.info(f"  RMS = {self._trajectory.residual_rms * 1000:.2f} mm")
        self._log_panel.info(f"  Gravity = {self._trajectory.gravity:.3f} m/s²")

        # Analyze trajectory
        analyzer = TrajectoryAnalyzer()
        self._analysis = analyzer.analyze(self._trajectory)

        self._log_panel.info(f"  Launch speed = {self._analysis.launch_speed_mps:.2f} m/s")
        self._log_panel.info(f"  Launch angle = {self._analysis.launch_angle_deg:.1f}°")

        # Update visualizations
        self._trajectory_3d.set_raw_positions(
            session.positions, session.confidences
        )
        self._trajectory_3d.set_fitted_trajectory(self._trajectory)

        self._results_panel.set_results(self._trajectory, self._analysis)

        self._status_widget.finish_processing(True, "Complete")
        self._status_bar.showMessage(
            f"Trajectory fitted: R²={self._trajectory.r_squared:.4f}, "
            f"Speed={self._analysis.launch_speed_mps:.1f} m/s"
        )

    def _on_processing_error(self, error_msg: str) -> None:
        """Handle processing error."""
        self._log_panel.error(f"Processing error: {error_msg}")
        self._status_widget.finish_processing(False, "Error")
        self._log_panel.hide_progress()

    def _export_results(self, path: str) -> None:
        """Export results to file."""
        if self._session is None or self._trajectory is None:
            return

        if path.startswith("video:"):
            # Export annotated video
            video_path = path[6:]
            self._export_annotated_video(video_path)
        else:
            # Export JSON
            try:
                exporter = TrajectoryExporter()
                config = self._param_panel.config
                exporter.export(
                    path,
                    self._session,
                    self._trajectory,
                    self._analysis,
                    ball_diameter_m=config.ball.diameter_m,
                    tag_size_m=config.apriltag.tag_size_m,
                )
                self._log_panel.success(f"Exported to: {path}")
            except Exception as e:
                self._log_panel.error(f"Export failed: {e}")

    def _export_annotated_video(self, output_path: str) -> None:
        """Export video with annotations."""
        if self._video_player.video_path is None:
            return

        self._log_panel.info("Exporting annotated video...")

        try:
            cap = cv2.VideoCapture(self._video_player.video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

            frame_idx = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Get annotations
                annotations = self._detection_cache.get(frame_idx)
                if annotations is not None:
                    frame = self._draw_export_annotations(frame, annotations)

                writer.write(frame)
                frame_idx += 1

                if frame_idx % 30 == 0:
                    self._log_panel.set_progress(
                        frame_idx, total, f"Exporting frame {frame_idx}/{total}"
                    )

            cap.release()
            writer.release()
            self._log_panel.hide_progress()
            self._log_panel.success(f"Video exported to: {output_path}")

        except Exception as e:
            self._log_panel.error(f"Video export failed: {e}")

    def _draw_export_annotations(
        self, frame: np.ndarray, annotations: FrameAnnotations
    ) -> np.ndarray:
        """Draw annotations for export."""
        output = frame.copy()

        # Draw trajectory
        if annotations.trajectory_points_2d:
            points = annotations.trajectory_points_2d
            for i in range(1, len(points)):
                cv2.line(
                    output,
                    tuple(map(int, points[i - 1])),
                    tuple(map(int, points[i])),
                    (229, 70, 79),
                    2,
                )

        # Draw tags
        if annotations.tag_corners:
            for corners in annotations.tag_corners:
                corners = np.array(corners, dtype=np.int32)
                cv2.polylines(output, [corners], True, (0, 255, 0), 2)

        # Draw ball
        if annotations.ball_center:
            center = tuple(map(int, annotations.ball_center))
            radius = int(annotations.ball_radius or 20)
            cv2.circle(output, center, radius, (0, 255, 255), 2)
            cv2.circle(output, center, 3, (0, 0, 255), -1)

        return output

    def closeEvent(self, event) -> None:
        """Handle window close."""
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait()
        super().closeEvent(event)


def run_app() -> int:
    """Run the GUI application."""
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    window = MainWindow()
    window.show()

    return app.exec()


if __name__ == "__main__":
    sys.exit(run_app())
