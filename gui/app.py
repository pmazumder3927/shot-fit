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
    QSizePolicy,
    QFileDialog,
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
from physics.aerodynamics import AeroParams, AeroSimulator, AeroFitter, AeroFittedTrajectory
from physics.launcher import LauncherParams, LauncherModel, InitialState
from physics.calibration import CalibrationManager, CalibrationState
from output.json_export import TrajectoryExporter
from utils.video_metadata import detect_slowmo_factor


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
        flip_video: bool = False,
        start_frame: int = 0,
        end_frame: int = -1,
        auto_align_gravity: bool = True,
    ):
        super().__init__()

        self.video_path = video_path
        self.calibration = calibration
        self.config = config
        self.flip_video = flip_video
        self.start_frame = start_frame
        self.end_frame = end_frame
        self.auto_align_gravity = auto_align_gravity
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
                flip_video=self.flip_video,
                start_frame=self.start_frame,
                end_frame=self.end_frame,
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
        self._aero_trajectory: Optional[AeroFittedTrajectory] = None
        self._worker: Optional[ProcessingWorker] = None
        self._gravity_rotation: Optional[np.ndarray] = None  # Rotation matrix for gravity alignment
        self._stored_tag_positions: Optional[List[np.ndarray]] = None  # Tag positions from processing
        self._stored_tag_ids: Optional[List[int]] = None  # Tag IDs from processing

        # Detection cache for visualization
        self._detection_cache: Dict[int, FrameAnnotations] = {}
        self._trajectory_history: List[tuple] = []

        self._setup_ui()
        self._connect_signals()

    def _setup_ui(self) -> None:
        """Setup the user interface."""
        self.setWindowTitle("Shot-Fit - Ball Trajectory Tracker")
        self.setMinimumSize(1200, 800)
        self.resize(1600, 1000)

        # Apply dark theme
        self.setStyleSheet(DARK_STYLESHEET)

        # Central widget with splitter for resizable panels
        central = QWidget()
        self.setCentralWidget(central)

        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # Main splitter for three panels
        self._main_splitter = QSplitter(Qt.Orientation.Horizontal)
        self._main_splitter.setHandleWidth(6)
        self._main_splitter.setStyleSheet(f"""
            QSplitter::handle {{
                background-color: {COLORS["border"]};
            }}
            QSplitter::handle:hover {{
                background-color: {COLORS["accent"]};
            }}
        """)

        # Left panel - Parameters (resizable)
        self._param_panel = ParameterPanel()
        self._param_panel.setMinimumWidth(280)
        self._param_panel.setMaximumWidth(600)
        self._main_splitter.addWidget(self._param_panel)

        # Center - Main content (video + status)
        center_widget = QWidget()
        center_layout = QVBoxLayout(center_widget)
        center_layout.setContentsMargins(8, 8, 8, 8)
        center_layout.setSpacing(8)

        # Video player
        self._video_player = VideoPlayerWidget()
        center_layout.addWidget(self._video_player, 2)

        # Processing status
        self._status_widget = ProcessingStatus()
        center_layout.addWidget(self._status_widget)

        self._main_splitter.addWidget(center_widget)

        # Right panel - Tabs for detection tuner, 3D view, results, and log
        right_tabs = QTabWidget()
        right_tabs.setMinimumWidth(350)
        right_tabs.setMaximumWidth(800)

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

        self._main_splitter.addWidget(right_tabs)

        # Set initial splitter sizes (left: 320, center: stretch, right: 450)
        self._main_splitter.setSizes([320, 800, 450])
        self._main_splitter.setStretchFactor(0, 0)  # Left doesn't stretch
        self._main_splitter.setStretchFactor(1, 1)  # Center stretches
        self._main_splitter.setStretchFactor(2, 0)  # Right doesn't stretch

        main_layout.addWidget(self._main_splitter)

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
        self._video_player.color_picked.connect(self._on_color_picked)

        # Parameters
        self._param_panel.calibration_loaded.connect(self._on_calibration_loaded)
        self._param_panel.parameters_changed.connect(self._on_params_changed)
        self._param_panel.process_requested.connect(self._start_processing)
        self._param_panel.simulate_requested.connect(self._simulate_trajectory)
        self._param_panel.joint_calibration_requested.connect(self._run_joint_calibration)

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
        self._aero_trajectory = None
        self._gravity_rotation = None
        self._stored_tag_positions = None
        self._stored_tag_ids = None
        self._trajectory_3d.clear()
        self._results_panel.clear()

        # Update frame range controls in parameter panel
        self._param_panel.set_video_frame_count(frame_count)

        # Auto-detect slow-motion factor
        slowmo_factor, detection_method = detect_slowmo_factor(path)
        if slowmo_factor > 1.1:
            self._param_panel.set_slowmo_factor(slowmo_factor)
            self._log_panel.success(f"  Detected slow-mo: {slowmo_factor:.1f}x")
            if detection_method:
                self._log_panel.debug(f"    ({detection_method})")
        else:
            # Reset to 1.0 for non-slow-mo videos
            self._param_panel.set_slowmo_factor(1.0)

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
        # Clear cache FIRST to force re-detection with new params
        # (must happen before set_flip_video which triggers a re-seek)
        self._detection_cache.clear()
        self._trajectory_history.clear()

        # Update video player visualization settings
        self._video_player.set_flip_video(self._param_panel.flip_video)
        self._video_player.set_show_ball(self._param_panel.show_ball)
        self._video_player.set_show_tags(self._param_panel.show_tags)
        self._video_player.set_show_trajectory(self._param_panel.show_trajectory)
        self._video_player.set_show_info_overlay(self._param_panel.show_info)

        # Update detection tuner with new config
        self._detection_tuner.set_config(self._param_panel.config.ball)

        # Note: Don't re-compute tag positions here - they were computed during processing
        # and stored along with the gravity rotation. Re-computing would cause mismatch.

        # Refresh display
        self._video_player.refresh_display()

    def _on_frame_changed(self, frame_idx: int) -> None:
        """Handle frame change."""
        # Update 3D view current time marker and highlight current detection
        if self._trajectory is not None and self._video_player.fps > 0:
            # Apply slow-mo correction: real_time = playback_time / slowmo_factor
            slowmo_factor = self._param_panel.config.physics.slowmo_factor
            time = (frame_idx / self._video_player.fps) / slowmo_factor
            self._trajectory_3d.set_current_time(time)

        # Highlight the corresponding point in 3D view
        self._trajectory_3d.highlight_frame(frame_idx)

        # Update detection tuner with current frame
        current_frame = self._video_player.current_frame
        if current_frame is not None:
            self._detection_tuner.set_frame(current_frame)

    def _on_color_picked(
        self,
        h_center: int,
        s_center: int,
        v_center: int,
        h_range: int,
        s_range: int,
        v_range: int,
        mode: str,
    ) -> None:
        """Handle color picked from video click.

        Args:
            h_center, s_center, v_center: HSV center values
            h_range, s_range, v_range: HSV ranges
            mode: "add" (expand), "subtract" (shrink), or "reset" (replace)
        """
        self._param_panel.set_hsv_from_color(
            h_center, s_center, v_center, h_range, s_range, v_range, mode
        )

        mode_desc = {"add": "expanded", "subtract": "shrunk", "reset": "set to"}[mode]
        self._log_panel.info(
            f"HSV filter {mode_desc}: H={h_center} (±{h_range}), "
            f"S={s_center} (±{s_range}), V={v_center} (±{v_range})"
        )
        self._status_bar.showMessage(f"HSV filter {mode_desc} from clicked color")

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

        # Get frame range
        start_frame = self._param_panel.start_frame
        end_frame = self._param_panel.end_frame

        if end_frame == -1:
            self._log_panel.info("Starting video processing (full video)...")
        else:
            self._log_panel.info(f"Starting video processing (frames {start_frame}-{end_frame})...")
        self._status_widget.start_processing("Processing video...")

        # Create worker
        self._worker = ProcessingWorker(
            self._video_player.video_path,
            self._calibration,
            self._param_panel.config,
            flip_video=self._param_panel.flip_video,
            start_frame=start_frame,
            end_frame=end_frame,
            auto_align_gravity=self._param_panel.auto_align_gravity,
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

        # Apply slow-mo correction to timestamps
        # real_time = playback_time / slowmo_factor
        slowmo_factor = config.physics.slowmo_factor
        times = session.times / slowmo_factor

        if slowmo_factor != 1.0:
            self._log_panel.info(f"  Slow-mo factor: {slowmo_factor}x (scaling timestamps)")

        # Check if gravity alignment is enabled
        auto_align = self._worker.auto_align_gravity if self._worker else True
        positions_for_display = session.positions

        if auto_align:
            # Use gravity-aligned fitting
            result = fitter.fit_with_gravity_alignment(
                times,
                session.positions,
                session.confidences,
            )

            if result is None:
                self._status_widget.finish_processing(False, "Fitting failed")
                self._log_panel.error("Trajectory fitting failed")
                return

            self._trajectory, rotated_positions, rotation_matrix = result
            positions_for_display = rotated_positions
            self._gravity_rotation = rotation_matrix

            # Log detected gravity direction and rotation info
            grav_dir = self._trajectory.gravity_direction
            self._log_panel.info(
                f"  Detected gravity direction: ({grav_dir[0]:.3f}, {grav_dir[1]:.3f}, {grav_dir[2]:.3f})"
            )

            # Log rotation angle
            trace = np.trace(rotation_matrix)
            angle_rad = np.arccos(np.clip((trace - 1) / 2, -1, 1))
            angle_deg = np.degrees(angle_rad)
            self._log_panel.info(f"  Coordinate rotation: {angle_deg:.1f}°")
        else:
            # Use standard fitting
            self._gravity_rotation = None
            self._trajectory = fitter.fit_with_outlier_rejection(
                times,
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

        # Log initial velocity for debugging trajectory shape
        v0 = self._trajectory.initial_velocity
        speed = np.linalg.norm(v0)
        self._log_panel.debug(
            f"  Initial velocity: ({v0[0]:.2f}, {v0[1]:.2f}, {v0[2]:.2f}) m/s, |v|={speed:.2f} m/s"
        )

        # Analyze trajectory
        analyzer = TrajectoryAnalyzer()
        self._analysis = analyzer.analyze(self._trajectory)

        self._log_panel.info(f"  Launch speed = {self._analysis.launch_speed_mps:.2f} m/s")
        self._log_panel.info(f"  Launch angle = {self._analysis.launch_angle_deg:.1f}°")

        # Optional aerodynamic fitting
        self._aero_trajectory = None
        if self._param_panel.use_aero_model:
            self._log_panel.info("Fitting aerodynamic model...")

            aero_config = config.aero
            base_aero = AeroParams(
                diameter_m=config.ball.diameter_m,
                mass_kg=aero_config.ball_mass_kg,
                drag_coefficient=aero_config.default_drag_coefficient,
                magnus_coefficient=aero_config.default_magnus_coefficient,
                gravity=config.physics.gravity,
            )

            aero_fitter = AeroFitter(config.physics, base_aero)
            self._aero_trajectory = aero_fitter.fit(
                times,
                positions_for_display,
                fit_spin=aero_config.fit_spin,
                fit_drag=aero_config.fit_drag,
                fit_magnus=aero_config.fit_magnus,
            )

            if self._aero_trajectory is not None:
                self._log_panel.info(f"  Cd = {self._aero_trajectory.drag_coefficient:.3f}")
                self._log_panel.info(f"  Cm = {self._aero_trajectory.magnus_coefficient:.3f}")
                self._log_panel.info(f"  Spin = {self._aero_trajectory.spin_magnitude_rpm:.0f} RPM")
                self._log_panel.info(f"  RMS = {self._aero_trajectory.residual_rms * 1000:.2f} mm")
                if self._aero_trajectory.vacuum_residual_rms:
                    improvement = (1 - self._aero_trajectory.residual_rms / self._aero_trajectory.vacuum_residual_rms) * 100
                    self._log_panel.info(f"  Improvement: {improvement:.1f}%")
            else:
                self._log_panel.warning("  Aerodynamic fitting failed")

        # Update visualizations with (possibly rotated) positions
        self._trajectory_3d.set_raw_positions(
            positions_for_display, session.confidences, session.frame_indices
        )
        self._trajectory_3d.set_fitted_trajectory(self._trajectory)

        # Get tag positions for 3D visualization (force recompute with current rotation)
        self._update_tag_3d_positions(force_recompute=True)

        self._results_panel.set_results(self._trajectory, self._analysis)
        if self._aero_trajectory is not None:
            self._results_panel.set_aero_results(self._aero_trajectory)
            self._trajectory_3d.set_aero_trajectory(self._aero_trajectory)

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

    def _update_tag_3d_positions(self, force_recompute: bool = False) -> None:
        """Update AprilTag positions in 3D view.

        Args:
            force_recompute: If True, re-detect tags from video. If False, use stored positions.
        """
        # Use stored positions if available and not forcing recompute
        if not force_recompute and self._stored_tag_positions is not None:
            self._trajectory_3d.set_tag_positions(
                self._stored_tag_positions,
                self._stored_tag_ids
            )
            return

        if self._video_player.video_path is None or self._calibration is None:
            return

        try:
            # Read first frame to detect tags
            cap = cv2.VideoCapture(self._video_player.video_path)
            ret, frame = cap.read()
            cap.release()

            if not ret:
                return

            # Apply flip if enabled (use worker setting if available, else panel)
            flip_video = self._worker.flip_video if self._worker else self._param_panel.flip_video
            if flip_video:
                frame = cv2.flip(frame, -1)

            # Detect tags and compute world pose
            config = self._param_panel.config
            tag_detector = AprilTagDetector(self._calibration, config.apriltag)
            detections = tag_detector.detect(frame)

            if not detections:
                self._log_panel.debug("No AprilTags detected for 3D visualization")
                self._stored_tag_positions = None
                self._stored_tag_ids = None
                return

            world_pose = tag_detector.compute_world_pose(detections)

            if world_pose and world_pose.tag_positions:
                tag_positions = list(world_pose.tag_positions)

                # Apply gravity rotation if present
                if self._gravity_rotation is not None:
                    tag_positions = [
                        self._gravity_rotation @ pos for pos in tag_positions
                    ]

                # Store for later use
                self._stored_tag_positions = tag_positions
                self._stored_tag_ids = world_pose.tag_ids

                self._trajectory_3d.set_tag_positions(
                    tag_positions,
                    world_pose.tag_ids
                )
                self._log_panel.info(
                    f"  Tags in 3D view: {len(tag_positions)} "
                    f"(IDs: {world_pose.tag_ids})"
                )

        except Exception as e:
            self._log_panel.debug(f"Failed to get tag positions: {e}")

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
                launcher_settings = self._param_panel.get_launcher_settings()
                exporter.export(
                    path,
                    self._session,
                    self._trajectory,
                    self._analysis,
                    ball_diameter_m=config.ball.diameter_m,
                    tag_size_m=config.apriltag.tag_size_m,
                    slowmo_factor=config.physics.slowmo_factor,
                    aero_trajectory=self._aero_trajectory,
                    launcher_settings=launcher_settings,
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
            flip_video = self._param_panel.flip_video
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Apply flip if needed
                if flip_video:
                    frame = cv2.flip(frame, -1)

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

    def _simulate_trajectory(self) -> None:
        """Simulate trajectory from launcher settings."""
        # Get launcher settings
        rpm = self._param_panel.flywheel_rpm
        pitch = self._param_panel.hood_pitch_deg

        if rpm is None or pitch is None:
            self._log_panel.warning("Set flywheel RPM and hood pitch to simulate trajectory")
            return

        config = self._param_panel.config

        self._log_panel.info(f"Simulating trajectory: RPM={rpm:.0f}, Pitch={pitch:.1f}deg")

        # Check if we have calibration data
        calibration = self._param_panel.launcher_calibration

        if calibration is not None:
            self._log_panel.info("  Using calibrated parameters")
            launcher_params = calibration.launcher
            aero_params = calibration.aero
        else:
            # Use defaults from config
            launcher_params = LauncherParams(
                flywheel_diameter_m=config.launcher.flywheel_diameter_m,
                velocity_efficiency=config.launcher.default_velocity_efficiency,
                spin_transfer=config.launcher.default_spin_transfer,
                exit_height_m=config.launcher.exit_height_m,
            )
            aero_params = AeroParams(
                diameter_m=config.ball.diameter_m,
                mass_kg=config.aero.ball_mass_kg,
                drag_coefficient=config.aero.default_drag_coefficient,
                magnus_coefficient=config.aero.default_magnus_coefficient,
                gravity=config.physics.gravity,
            )

        launcher = LauncherModel(
            launcher_params,
            ball_diameter_m=config.ball.diameter_m,
            ball_mass_kg=config.aero.ball_mass_kg,
        )

        # Get launch state
        launch_state = launcher.predict(rpm, pitch, azimuth_deg=0.0)

        self._log_panel.info(f"  Launch speed: {launch_state.speed:.2f} m/s")
        self._log_panel.info(f"  Launch angle: {launch_state.pitch_deg:.1f} deg")
        self._log_panel.info(f"  Spin rate: {launch_state.spin_rpm:.0f} RPM")
        self._log_panel.debug(f"  Cd={aero_params.drag_coefficient:.3f}, Cm={aero_params.magnus_coefficient:.3f}")

        # Simulate trajectory
        simulator = AeroSimulator(aero_params)

        try:
            times, positions = simulator.simulate(
                launch_state.position,
                launch_state.velocity,
                launch_state.spin,
                t_span=(0, 3.0),  # 3 seconds max
                max_step=0.01,
            )

            # Filter to only show until ball hits ground (z < 0)
            above_ground = positions[:, 2] >= 0
            if not np.all(above_ground):
                # Find first ground crossing
                first_below = np.argmax(~above_ground)
                if first_below > 0:
                    positions = positions[:first_below + 1]
                    times = times[:first_below + 1]

            self._log_panel.success(f"  Simulated {len(times)} points, {times[-1]:.2f}s flight")
            self._log_panel.info(f"  Landing at: ({positions[-1, 0]:.2f}, {positions[-1, 1]:.2f}, {positions[-1, 2]:.2f}) m")

            # Display in 3D view
            self._trajectory_3d.set_simulated_trajectory(positions)

            # Calculate simulated range
            sim_range = np.sqrt(positions[-1, 0]**2 + positions[-1, 1]**2)

            # Get actual range if we have trajectory analysis
            actual_range = None
            if self._analysis is not None and self._analysis.horizontal_range_m is not None:
                actual_range = self._analysis.horizontal_range_m

            # Update results panel with simulation comparison
            self._results_panel.set_simulation_comparison(
                sim_speed=launch_state.speed,
                sim_angle=launch_state.pitch_deg,
                sim_range=sim_range,
                actual_range=actual_range,
            )

        except Exception as e:
            self._log_panel.error(f"Simulation failed: {e}")

    def _run_joint_calibration(self) -> None:
        """Run joint calibration on multiple trajectory JSONs."""
        # Ask user to select trajectory JSON files
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Trajectory JSONs for Calibration",
            "",
            "JSON Files (*.json);;All Files (*)",
        )

        if not files:
            return

        if len(files) < 2:
            self._log_panel.warning("Need at least 2 trajectory files for joint calibration")
            return

        self._log_panel.info(f"Running joint calibration on {len(files)} trajectories...")

        # Get config for ball parameters
        config = self._param_panel.config

        # Create calibration manager
        manager = CalibrationManager()
        manager.state.aero.diameter_m = config.ball.diameter_m
        manager.state.aero.mass_kg = config.aero.ball_mass_kg
        manager.state.launcher.flywheel_diameter_m = config.launcher.flywheel_diameter_m

        # Load trajectory JSONs
        loaded = 0
        shots_without_rpm = []
        for json_path in files:
            record = manager.add_from_json(json_path)
            if record is not None:
                if record.flywheel_rpm is not None:
                    self._log_panel.info(f"  Loaded: {record.shot_id} (RPM={record.flywheel_rpm:.0f})")
                    loaded += 1
                else:
                    shots_without_rpm.append(record.shot_id)
                    self._log_panel.warning(f"  {record.shot_id}: Missing flywheel_rpm in launcher_settings")
            else:
                self._log_panel.error(f"  Failed to load: {Path(json_path).name}")

        if shots_without_rpm:
            self._log_panel.error(
                f"Joint calibration requires flywheel_rpm in launcher_settings. "
                f"Missing in: {', '.join(shots_without_rpm)}"
            )
            return

        if loaded < 2:
            self._log_panel.error("Need at least 2 shots with launcher settings")
            return

        # Run joint calibration
        try:
            state = manager.fit_joint(verbose=False)

            self._log_panel.success("Joint calibration complete!")
            self._log_panel.info(f"  Drag coefficient (Cd): {state.aero.drag_coefficient:.4f}")
            self._log_panel.info(f"  Magnus coefficient (Cm): {state.aero.magnus_coefficient:.4f}")
            self._log_panel.info(f"  Velocity efficiency (eta): {state.launcher.velocity_efficiency:.4f}")
            self._log_panel.info(f"  Global RMS: {state.global_residual_rms_m * 1000:.2f} mm")

            # Show per-shot quality
            for shot_id, shot in state.shots.items():
                if shot.residual_rms_m is not None:
                    self._log_panel.debug(
                        f"    {shot_id}: RMS={shot.residual_rms_m * 1000:.2f}mm, "
                        f"R²={shot.r_squared:.6f}"
                    )

            # Ask user where to save
            save_path, _ = QFileDialog.getSaveFileName(
                self,
                "Save Calibration",
                "launcher_calibration.json",
                "JSON Files (*.json)",
            )

            if save_path:
                manager.save(save_path)
                self._log_panel.success(f"Saved calibration to: {Path(save_path).name}")

                # Offer to load the calibration
                reply = QMessageBox.question(
                    self,
                    "Load Calibration?",
                    "Do you want to load the new calibration for simulation?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                )
                if reply == QMessageBox.StandardButton.Yes:
                    self._param_panel._launcher_calibration = state
                    self._param_panel._launcher_calibration_path = save_path
                    self._param_panel._launcher_calib_label.setText(Path(save_path).name)
                    self._param_panel._launcher_calib_label.setStyleSheet(
                        f"color: {COLORS['success']}; font-size: 10px;"
                    )
                    self._param_panel._default_cd.setValue(state.aero.drag_coefficient)
                    self._param_panel._default_cm.setValue(state.aero.magnus_coefficient)
                    self._log_panel.success("Calibration loaded")

        except ValueError as e:
            self._log_panel.error(f"Calibration failed: {e}")
        except Exception as e:
            self._log_panel.error(f"Calibration error: {e}")
            import traceback
            self._log_panel.debug(traceback.format_exc())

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
