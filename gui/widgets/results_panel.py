"""Results panel for displaying trajectory analysis and export options."""

from typing import Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QGroupBox,
    QGridLayout,
    QFileDialog,
    QScrollArea,
    QFrame,
)

from gui.theme import COLORS
from physics.parabola import FittedTrajectory
from physics.trajectory import TrajectoryAnalysis


class StatCard(QWidget):
    """Card widget for displaying a single statistic."""

    def __init__(
        self,
        label: str,
        value: str = "--",
        unit: str = "",
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)

        self._setup_ui(label, value, unit)

    def _setup_ui(self, label: str, value: str, unit: str) -> None:
        """Setup the user interface."""
        self.setStyleSheet(f"""
            QWidget {{
                background-color: {COLORS["bg_card"]};
                border-radius: 8px;
                padding: 4px;
            }}
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(4)

        # Label
        self._label = QLabel(label)
        self._label.setStyleSheet(f"""
            color: {COLORS["text_muted"]};
            font-size: 11px;
            font-weight: 500;
        """)
        layout.addWidget(self._label)

        # Value row
        value_row = QHBoxLayout()
        value_row.setSpacing(4)

        self._value = QLabel(value)
        self._value.setStyleSheet(f"""
            color: {COLORS["text_primary"]};
            font-size: 20px;
            font-weight: 600;
        """)
        value_row.addWidget(self._value)

        if unit:
            self._unit = QLabel(unit)
            self._unit.setStyleSheet(f"""
                color: {COLORS["text_secondary"]};
                font-size: 12px;
            """)
            value_row.addWidget(self._unit)

        value_row.addStretch()
        layout.addLayout(value_row)

    def set_value(self, value: str) -> None:
        """Update the displayed value."""
        self._value.setText(value)

    def set_highlight(self, highlight: bool) -> None:
        """Set highlight state."""
        if highlight:
            self._value.setStyleSheet(f"""
                color: {COLORS["accent_light"]};
                font-size: 20px;
                font-weight: 600;
            """)
        else:
            self._value.setStyleSheet(f"""
                color: {COLORS["text_primary"]};
                font-size: 20px;
                font-weight: 600;
            """)


class ResultsPanel(QWidget):
    """Panel for displaying trajectory analysis results."""

    export_requested = pyqtSignal(str)  # Export path

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)

        self._trajectory: Optional[FittedTrajectory] = None
        self._analysis: Optional[TrajectoryAnalysis] = None

        self._setup_ui()

    def _setup_ui(self) -> None:
        """Setup the user interface."""
        # Main scroll area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        scroll.setStyleSheet("QScrollArea { border: none; background-color: transparent; }")

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(16)

        # Title
        title = QLabel("Results")
        title.setStyleSheet(f"font-size: 16px; font-weight: 600; color: {COLORS['text_primary']};")
        layout.addWidget(title)

        # Fit Quality section
        quality_label = QLabel("Fit Quality")
        quality_label.setStyleSheet(f"font-weight: 500; color: {COLORS['text_secondary']};")
        layout.addWidget(quality_label)

        quality_grid = QGridLayout()
        quality_grid.setSpacing(8)

        self._r_squared_card = StatCard("R² Score", "--", "")
        quality_grid.addWidget(self._r_squared_card, 0, 0)

        self._rms_card = StatCard("RMS Error", "--", "mm")
        quality_grid.addWidget(self._rms_card, 0, 1)

        self._points_card = StatCard("Points Used", "--", "")
        quality_grid.addWidget(self._points_card, 1, 0)

        self._gravity_card = StatCard("Fitted Gravity", "--", "m/s²")
        quality_grid.addWidget(self._gravity_card, 1, 1)

        layout.addLayout(quality_grid)

        # Launch Parameters section
        launch_label = QLabel("Launch Parameters")
        launch_label.setStyleSheet(f"font-weight: 500; color: {COLORS['text_secondary']};")
        layout.addWidget(launch_label)

        launch_grid = QGridLayout()
        launch_grid.setSpacing(8)

        self._speed_card = StatCard("Launch Speed", "--", "m/s")
        launch_grid.addWidget(self._speed_card, 0, 0)

        self._angle_card = StatCard("Launch Angle", "--", "°")
        launch_grid.addWidget(self._angle_card, 0, 1)

        self._azimuth_card = StatCard("Azimuth", "--", "°")
        launch_grid.addWidget(self._azimuth_card, 1, 0)

        layout.addLayout(launch_grid)

        # Flight Characteristics section
        flight_label = QLabel("Flight Characteristics")
        flight_label.setStyleSheet(f"font-weight: 500; color: {COLORS['text_secondary']};")
        layout.addWidget(flight_label)

        flight_grid = QGridLayout()
        flight_grid.setSpacing(8)

        self._apex_height_card = StatCard("Apex Height", "--", "m")
        flight_grid.addWidget(self._apex_height_card, 0, 0)

        self._apex_time_card = StatCard("Time to Apex", "--", "s")
        flight_grid.addWidget(self._apex_time_card, 0, 1)

        self._flight_time_card = StatCard("Flight Time", "--", "s")
        flight_grid.addWidget(self._flight_time_card, 1, 0)

        self._range_card = StatCard("Range", "--", "m")
        flight_grid.addWidget(self._range_card, 1, 1)

        layout.addLayout(flight_grid)

        # Initial Conditions section
        init_label = QLabel("Initial Conditions")
        init_label.setStyleSheet(f"font-weight: 500; color: {COLORS['text_secondary']};")
        layout.addWidget(init_label)

        self._init_pos_label = QLabel("Position: --")
        self._init_pos_label.setStyleSheet(f"color: {COLORS['text_secondary']}; font-family: 'Menlo', 'Monaco', 'Courier New';")
        layout.addWidget(self._init_pos_label)

        self._init_vel_label = QLabel("Velocity: --")
        self._init_vel_label.setStyleSheet(f"color: {COLORS['text_secondary']}; font-family: 'Menlo', 'Monaco', 'Courier New';")
        layout.addWidget(self._init_vel_label)

        # Export section
        layout.addSpacing(8)

        export_label = QLabel("Export")
        export_label.setStyleSheet(f"font-weight: 500; color: {COLORS['text_secondary']};")
        layout.addWidget(export_label)

        export_row = QHBoxLayout()

        self._export_json_btn = QPushButton("📄 Export JSON")
        self._export_json_btn.setProperty("class", "secondary")
        self._export_json_btn.clicked.connect(self._export_json)
        self._export_json_btn.setEnabled(False)
        export_row.addWidget(self._export_json_btn)

        self._export_video_btn = QPushButton("🎬 Export Video")
        self._export_video_btn.setProperty("class", "secondary")
        self._export_video_btn.clicked.connect(self._export_video)
        self._export_video_btn.setEnabled(False)
        export_row.addWidget(self._export_video_btn)

        layout.addLayout(export_row)

        layout.addStretch()

        scroll.setWidget(content)

        # Main layout
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.addWidget(scroll)

    def set_results(
        self,
        trajectory: FittedTrajectory,
        analysis: TrajectoryAnalysis,
    ) -> None:
        """Update displayed results.

        Args:
            trajectory: Fitted trajectory
            analysis: Trajectory analysis
        """
        self._trajectory = trajectory
        self._analysis = analysis

        # Update fit quality
        self._r_squared_card.set_value(f"{trajectory.r_squared:.4f}")
        self._r_squared_card.set_highlight(trajectory.r_squared > 0.99)

        self._rms_card.set_value(f"{trajectory.residual_rms * 1000:.1f}")
        self._rms_card.set_highlight(trajectory.residual_rms < 0.01)

        self._points_card.set_value(str(trajectory.num_points))
        self._gravity_card.set_value(f"{trajectory.gravity:.2f}")

        # Update launch parameters
        self._speed_card.set_value(f"{analysis.launch_speed_mps:.2f}")
        self._angle_card.set_value(f"{analysis.launch_angle_deg:.1f}")
        self._azimuth_card.set_value(f"{analysis.launch_azimuth_deg:.1f}")

        # Update flight characteristics
        self._apex_height_card.set_value(f"{analysis.apex_position_m[2]:.2f}")
        self._apex_time_card.set_value(f"{analysis.apex_time_s:.3f}")

        if analysis.flight_time_s is not None:
            self._flight_time_card.set_value(f"{analysis.flight_time_s:.3f}")
        else:
            self._flight_time_card.set_value("--")

        if analysis.horizontal_range_m is not None:
            self._range_card.set_value(f"{analysis.horizontal_range_m:.2f}")
        else:
            self._range_card.set_value("--")

        # Update initial conditions
        p = trajectory.initial_position
        self._init_pos_label.setText(
            f"Position: ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}) m"
        )

        v = trajectory.initial_velocity
        self._init_vel_label.setText(
            f"Velocity: ({v[0]:.2f}, {v[1]:.2f}, {v[2]:.2f}) m/s"
        )

        # Enable export
        self._export_json_btn.setEnabled(True)
        self._export_video_btn.setEnabled(True)

    def clear(self) -> None:
        """Clear all results."""
        self._trajectory = None
        self._analysis = None

        # Reset all cards
        for card in [
            self._r_squared_card,
            self._rms_card,
            self._points_card,
            self._gravity_card,
            self._speed_card,
            self._angle_card,
            self._azimuth_card,
            self._apex_height_card,
            self._apex_time_card,
            self._flight_time_card,
            self._range_card,
        ]:
            card.set_value("--")
            card.set_highlight(False)

        self._init_pos_label.setText("Position: --")
        self._init_vel_label.setText("Velocity: --")

        self._export_json_btn.setEnabled(False)
        self._export_video_btn.setEnabled(False)

    def _export_json(self) -> None:
        """Export results to JSON."""
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Trajectory JSON",
            "trajectory.json",
            "JSON Files (*.json);;All Files (*)",
        )
        if path:
            self.export_requested.emit(path)

    def _export_video(self) -> None:
        """Export annotated video."""
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Annotated Video",
            "trajectory_annotated.mp4",
            "Video Files (*.mp4);;All Files (*)",
        )
        if path:
            # Signal with video path (will be handled differently)
            self.export_requested.emit(f"video:{path}")

    @property
    def trajectory(self) -> Optional[FittedTrajectory]:
        """Get current trajectory."""
        return self._trajectory

    @property
    def analysis(self) -> Optional[TrajectoryAnalysis]:
        """Get current analysis."""
        return self._analysis
