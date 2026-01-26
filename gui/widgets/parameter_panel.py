"""Parameter tuning panel for detection settings."""

from typing import Callable, Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QDoubleSpinBox,
    QGroupBox,
    QCheckBox,
    QScrollArea,
    QFrame,
    QFileDialog,
    QComboBox,
)

from gui.theme import COLORS
from config import Config, BallConfig, AprilTagConfig, PhysicsConfig, AeroConfig, LauncherConfig


class CollapsibleSection(QWidget):
    """Collapsible section widget."""

    def __init__(self, title: str, parent: Optional[QWidget] = None):
        super().__init__(parent)

        self._is_expanded = True

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Header button
        self._header = QPushButton(f"▼ {title}")
        self._header.setStyleSheet(f"""
            QPushButton {{
                background-color: {COLORS["bg_card"]};
                color: {COLORS["text_primary"]};
                border: none;
                border-radius: 6px;
                padding: 10px 12px;
                text-align: left;
                font-weight: 500;
            }}
            QPushButton:hover {{
                background-color: {COLORS["bg_hover"]};
            }}
        """)
        self._header.clicked.connect(self._toggle)
        layout.addWidget(self._header)

        # Content container
        self._content = QWidget()
        self._content_layout = QVBoxLayout(self._content)
        self._content_layout.setContentsMargins(12, 8, 12, 12)
        self._content_layout.setSpacing(8)
        layout.addWidget(self._content)

        self._title = title

    def _toggle(self) -> None:
        """Toggle expanded/collapsed state."""
        self._is_expanded = not self._is_expanded
        self._content.setVisible(self._is_expanded)
        icon = "▼" if self._is_expanded else "▶"
        self._header.setText(f"{icon} {self._title}")

    def add_widget(self, widget: QWidget) -> None:
        """Add widget to content area."""
        self._content_layout.addWidget(widget)

    def add_layout(self, layout) -> None:
        """Add layout to content area."""
        self._content_layout.addLayout(layout)


class ParameterRow(QWidget):
    """Single parameter row with label and control."""

    value_changed = pyqtSignal()

    def __init__(
        self,
        label: str,
        tooltip: str = "",
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        self._label = QLabel(label)
        self._label.setStyleSheet(f"color: {COLORS['text_secondary']};")
        self._label.setFixedWidth(140)
        if tooltip:
            self._label.setToolTip(tooltip)

        layout.addWidget(self._label)

        self._control_layout = QHBoxLayout()
        self._control_layout.setSpacing(8)
        layout.addLayout(self._control_layout, 1)

    def add_control(self, widget: QWidget) -> None:
        """Add control widget."""
        self._control_layout.addWidget(widget)


class ParameterPanel(QWidget):
    """Panel for tuning all detection and tracking parameters."""

    # Signals
    parameters_changed = pyqtSignal()
    calibration_loaded = pyqtSignal(str)
    process_requested = pyqtSignal()
    simulate_requested = pyqtSignal()  # Request trajectory simulation from launcher settings
    joint_calibration_requested = pyqtSignal()  # Request joint calibration from multiple shots

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)

        self._config = Config()
        self._calibration_path: Optional[str] = None
        self._launcher_calibration_path: Optional[str] = None
        self._launcher_calibration = None  # CalibrationState

        self._setup_ui()

    def _setup_ui(self) -> None:
        """Setup the user interface."""
        # Main scroll area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        scroll.setStyleSheet(f"""
            QScrollArea {{
                border: none;
                background-color: transparent;
            }}
        """)

        # Content widget
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)

        # Title
        title = QLabel("Parameters")
        title.setProperty("class", "title")
        title.setStyleSheet(f"font-size: 16px; font-weight: 600; color: {COLORS['text_primary']};")
        layout.addWidget(title)

        # Calibration section
        self._add_calibration_section(layout)

        # Ball detection section
        self._add_ball_section(layout)

        # AprilTag section
        self._add_apriltag_section(layout)

        # Physics section
        self._add_physics_section(layout)

        # Aerodynamics section
        self._add_aero_section(layout)

        # Launcher section
        self._add_launcher_section(layout)

        # Visualization section
        self._add_visualization_section(layout)

        # Processing section (time range)
        self._add_processing_section(layout)

        # Process button
        layout.addSpacing(12)
        self._process_btn = QPushButton("🚀 Process Video")
        self._process_btn.setMinimumHeight(44)
        self._process_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {COLORS["success"]};
                font-size: 14px;
                font-weight: 600;
            }}
            QPushButton:hover {{
                background-color: #059669;
            }}
        """)
        self._process_btn.clicked.connect(self.process_requested.emit)
        layout.addWidget(self._process_btn)

        layout.addStretch()

        scroll.setWidget(content)

        # Main layout
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.addWidget(scroll)

    def _add_calibration_section(self, layout: QVBoxLayout) -> None:
        """Add calibration settings section."""
        section = CollapsibleSection("Camera Calibration")

        # Calibration file
        row = QHBoxLayout()
        self._calib_label = QLabel("No file loaded")
        self._calib_label.setStyleSheet(f"color: {COLORS['text_muted']}; font-size: 11px;")
        self._calib_label.setWordWrap(True)

        load_btn = QPushButton("Browse...")
        load_btn.setProperty("class", "secondary")
        load_btn.setFixedWidth(80)
        load_btn.clicked.connect(self._load_calibration)

        row.addWidget(self._calib_label, 1)
        row.addWidget(load_btn)
        section.add_layout(row)

        layout.addWidget(section)

    def _add_ball_section(self, layout: QVBoxLayout) -> None:
        """Add ball detection settings section."""
        section = CollapsibleSection("Ball Detection")

        # Ball diameter
        row = ParameterRow("Diameter", "Physical ball diameter")
        self._ball_diameter = QDoubleSpinBox()
        self._ball_diameter.setRange(0.01, 1.0)
        self._ball_diameter.setSingleStep(0.01)
        self._ball_diameter.setValue(self._config.ball.diameter_m)
        self._ball_diameter.setSuffix(" m")
        self._ball_diameter.valueChanged.connect(self._on_param_changed)
        row.add_control(self._ball_diameter)
        section.add_widget(row)

        # HSV Hue range
        row = ParameterRow("Hue Range", "HSV Hue min-max (0-180)")
        self._hue_min = QSpinBox()
        self._hue_min.setRange(0, 180)
        self._hue_min.setValue(self._config.ball.hsv_lower[0])
        self._hue_min.valueChanged.connect(self._on_param_changed)
        row.add_control(self._hue_min)

        hue_label = QLabel("to")
        hue_label.setStyleSheet(f"color: {COLORS['text_muted']};")
        row.add_control(hue_label)

        self._hue_max = QSpinBox()
        self._hue_max.setRange(0, 180)
        self._hue_max.setValue(self._config.ball.hsv_upper[0])
        self._hue_max.valueChanged.connect(self._on_param_changed)
        row.add_control(self._hue_max)
        section.add_widget(row)

        # Saturation range
        row = ParameterRow("Saturation", "HSV Saturation min-max")
        self._sat_min = QSpinBox()
        self._sat_min.setRange(0, 255)
        self._sat_min.setValue(self._config.ball.hsv_lower[1])
        self._sat_min.valueChanged.connect(self._on_param_changed)
        row.add_control(self._sat_min)

        sat_label = QLabel("to")
        sat_label.setStyleSheet(f"color: {COLORS['text_muted']};")
        row.add_control(sat_label)

        self._sat_max = QSpinBox()
        self._sat_max.setRange(0, 255)
        self._sat_max.setValue(self._config.ball.hsv_upper[1])
        self._sat_max.valueChanged.connect(self._on_param_changed)
        row.add_control(self._sat_max)
        section.add_widget(row)

        # Value range
        row = ParameterRow("Value", "HSV Value min-max")
        self._val_min = QSpinBox()
        self._val_min.setRange(0, 255)
        self._val_min.setValue(self._config.ball.hsv_lower[2])
        self._val_min.valueChanged.connect(self._on_param_changed)
        row.add_control(self._val_min)

        val_label = QLabel("to")
        val_label.setStyleSheet(f"color: {COLORS['text_muted']};")
        row.add_control(val_label)

        self._val_max = QSpinBox()
        self._val_max.setRange(0, 255)
        self._val_max.setValue(self._config.ball.hsv_upper[2])
        self._val_max.valueChanged.connect(self._on_param_changed)
        row.add_control(self._val_max)
        section.add_widget(row)

        # Min circularity
        row = ParameterRow("Min Circularity", "Minimum shape circularity (0-1)")
        self._min_circularity = QDoubleSpinBox()
        self._min_circularity.setRange(0.0, 1.0)
        self._min_circularity.setSingleStep(0.05)
        self._min_circularity.setValue(self._config.ball.min_circularity)
        self._min_circularity.valueChanged.connect(self._on_param_changed)
        row.add_control(self._min_circularity)
        section.add_widget(row)

        # Morph kernel size
        row = ParameterRow("Morph Kernel", "Morphological operation kernel size")
        self._morph_kernel = QSpinBox()
        self._morph_kernel.setRange(1, 21)
        self._morph_kernel.setSingleStep(2)
        self._morph_kernel.setValue(self._config.ball.morph_kernel_size)
        self._morph_kernel.valueChanged.connect(self._on_param_changed)
        row.add_control(self._morph_kernel)
        section.add_widget(row)

        # Min contour area
        row = ParameterRow("Min Area", "Minimum contour area (pixels)")
        self._min_area = QSpinBox()
        self._min_area.setRange(10, 5000)
        self._min_area.setSingleStep(50)
        self._min_area.setValue(self._config.ball.min_contour_area)
        self._min_area.valueChanged.connect(self._on_param_changed)
        row.add_control(self._min_area)
        section.add_widget(row)

        layout.addWidget(section)

    def _add_apriltag_section(self, layout: QVBoxLayout) -> None:
        """Add AprilTag settings section."""
        section = CollapsibleSection("AprilTag Detection")

        # Tag size
        row = ParameterRow("Tag Size", "Physical tag body size")
        self._tag_size = QDoubleSpinBox()
        self._tag_size.setRange(0.01, 1.0)
        self._tag_size.setSingleStep(0.01)
        self._tag_size.setValue(self._config.apriltag.tag_size_m)
        self._tag_size.setSuffix(" m")
        self._tag_size.valueChanged.connect(self._on_param_changed)
        row.add_control(self._tag_size)
        section.add_widget(row)

        # Tag family
        row = ParameterRow("Tag Family", "AprilTag family to detect")
        self._tag_family = QComboBox()
        self._tag_family.addItems([
            "tag36h11",
            "tag25h9",
            "tag16h5",
            "tagCircle21h7",
            "tagStandard41h12",
        ])
        self._tag_family.setCurrentText(self._config.apriltag.family)
        self._tag_family.currentTextChanged.connect(self._on_param_changed)
        row.add_control(self._tag_family)
        section.add_widget(row)

        # Min decision margin
        row = ParameterRow("Min Margin", "Minimum detection confidence")
        self._min_margin = QDoubleSpinBox()
        self._min_margin.setRange(0.0, 100.0)
        self._min_margin.setSingleStep(5.0)
        self._min_margin.setValue(self._config.apriltag.min_decision_margin)
        self._min_margin.valueChanged.connect(self._on_param_changed)
        row.add_control(self._min_margin)
        section.add_widget(row)

        # Tag up axis (orientation)
        row = ParameterRow("Tag Up Axis", "Which tag axis points up in world")
        self._tag_up_axis = QComboBox()
        self._tag_up_axis.addItems([
            "+Z (face up)",
            "-Z (face down)",
            "+Y (top up)",
            "-Y (top down)",
            "+X (right up)",
            "-X (right down)",
        ])
        self._tag_up_axis.setCurrentIndex(0)  # Default +Z
        self._tag_up_axis.currentIndexChanged.connect(self._on_param_changed)
        row.add_control(self._tag_up_axis)
        section.add_widget(row)

        layout.addWidget(section)

    def _add_physics_section(self, layout: QVBoxLayout) -> None:
        """Add physics settings section."""
        section = CollapsibleSection("Physics & Fitting")

        # Slow-mo factor (at top since it's critical for slow-mo videos)
        row = ParameterRow("Slow-Mo Factor", "Recording FPS / Playback FPS")
        self._slowmo_factor = QDoubleSpinBox()
        self._slowmo_factor.setRange(1.0, 32.0)
        self._slowmo_factor.setSingleStep(0.5)
        self._slowmo_factor.setValue(self._config.physics.slowmo_factor)
        self._slowmo_factor.setToolTip(
            "For slow-motion video: recording FPS / playback FPS\n"
            "e.g., 240fps recorded, 30fps playback = 8.0\n"
            "For normal speed video, use 1.0"
        )
        self._slowmo_factor.valueChanged.connect(self._on_param_changed)
        row.add_control(self._slowmo_factor)
        section.add_widget(row)

        # Common slow-mo presets
        slowmo_info = QLabel("Common: 120/30=4, 240/30=8, 480/60=8")
        slowmo_info.setStyleSheet(f"color: {COLORS['text_muted']}; font-size: 10px;")
        section.add_widget(slowmo_info)

        # Gravity
        row = ParameterRow("Gravity", "Gravitational acceleration")
        self._gravity = QDoubleSpinBox()
        self._gravity.setRange(0.0, 20.0)
        self._gravity.setSingleStep(0.01)
        self._gravity.setValue(self._config.physics.gravity)
        self._gravity.setSuffix(" m/s²")
        self._gravity.valueChanged.connect(self._on_param_changed)
        row.add_control(self._gravity)
        section.add_widget(row)

        # Fix gravity checkbox
        self._fix_gravity = QCheckBox("Fix gravity during fitting")
        self._fix_gravity.setChecked(self._config.physics.fix_gravity)
        self._fix_gravity.stateChanged.connect(self._on_param_changed)
        section.add_widget(self._fix_gravity)

        # Auto-align gravity checkbox
        self._auto_align_gravity = QCheckBox("Auto-align gravity from trajectory")
        self._auto_align_gravity.setChecked(True)
        self._auto_align_gravity.setToolTip(
            "Detect down direction from the arc of the trajectory instead of relying on AprilTag orientation"
        )
        self._auto_align_gravity.stateChanged.connect(self._on_param_changed)
        section.add_widget(self._auto_align_gravity)

        # Min points for fit
        row = ParameterRow("Min Points", "Minimum points for trajectory fit")
        self._min_points = QSpinBox()
        self._min_points.setRange(3, 50)
        self._min_points.setValue(self._config.physics.min_points_for_fit)
        self._min_points.valueChanged.connect(self._on_param_changed)
        row.add_control(self._min_points)
        section.add_widget(row)

        layout.addWidget(section)

    def _add_aero_section(self, layout: QVBoxLayout) -> None:
        """Add aerodynamics settings section."""
        section = CollapsibleSection("Aerodynamics")

        # Use aero model checkbox
        self._use_aero_model = QCheckBox("Use aerodynamic model (drag + Magnus)")
        self._use_aero_model.setChecked(False)
        self._use_aero_model.setToolTip(
            "Enable drag and Magnus (spin) effects in trajectory fitting.\n"
            "More accurate but slower than vacuum parabola fitting."
        )
        self._use_aero_model.stateChanged.connect(self._on_aero_toggled)
        section.add_widget(self._use_aero_model)

        # Ball mass
        row = ParameterRow("Ball Mass", "Ball mass in kg")
        self._ball_mass = QDoubleSpinBox()
        self._ball_mass.setRange(0.05, 2.0)
        self._ball_mass.setSingleStep(0.01)
        self._ball_mass.setValue(self._config.aero.ball_mass_kg)
        self._ball_mass.setSuffix(" kg")
        self._ball_mass.setEnabled(False)
        self._ball_mass.valueChanged.connect(self._on_param_changed)
        row.add_control(self._ball_mass)
        section.add_widget(row)

        # Default drag coefficient
        row = ParameterRow("Default Cd", "Initial drag coefficient guess")
        self._default_cd = QDoubleSpinBox()
        self._default_cd.setRange(0.1, 1.0)
        self._default_cd.setSingleStep(0.05)
        self._default_cd.setValue(self._config.aero.default_drag_coefficient)
        self._default_cd.setEnabled(False)
        self._default_cd.valueChanged.connect(self._on_param_changed)
        row.add_control(self._default_cd)
        section.add_widget(row)

        # Default Magnus coefficient
        row = ParameterRow("Default Cm", "Initial Magnus coefficient guess")
        self._default_cm = QDoubleSpinBox()
        self._default_cm.setRange(0.0, 1.0)
        self._default_cm.setSingleStep(0.05)
        self._default_cm.setValue(self._config.aero.default_magnus_coefficient)
        self._default_cm.setEnabled(False)
        self._default_cm.valueChanged.connect(self._on_param_changed)
        row.add_control(self._default_cm)
        section.add_widget(row)

        # Fit options
        self._fit_drag = QCheckBox("Fit drag coefficient")
        self._fit_drag.setChecked(True)
        self._fit_drag.setEnabled(False)
        self._fit_drag.stateChanged.connect(self._on_param_changed)
        section.add_widget(self._fit_drag)

        self._fit_magnus = QCheckBox("Fit Magnus coefficient")
        self._fit_magnus.setChecked(True)
        self._fit_magnus.setEnabled(False)
        self._fit_magnus.stateChanged.connect(self._on_param_changed)
        section.add_widget(self._fit_magnus)

        self._fit_spin = QCheckBox("Fit spin rate")
        self._fit_spin.setChecked(True)
        self._fit_spin.setEnabled(False)
        self._fit_spin.stateChanged.connect(self._on_param_changed)
        section.add_widget(self._fit_spin)

        layout.addWidget(section)

    def _add_launcher_section(self, layout: QVBoxLayout) -> None:
        """Add launcher settings section."""
        section = CollapsibleSection("Launcher Settings")

        # Info label
        info = QLabel("Optional: Record launcher settings for calibration")
        info.setStyleSheet(f"color: {COLORS['text_muted']}; font-size: 10px;")
        section.add_widget(info)

        # Calibration file row
        cal_row = QHBoxLayout()
        self._launcher_calib_label = QLabel("No calibration")
        self._launcher_calib_label.setStyleSheet(f"color: {COLORS['text_muted']}; font-size: 10px;")
        cal_row.addWidget(self._launcher_calib_label, 1)

        load_cal_btn = QPushButton("Load Cal...")
        load_cal_btn.setProperty("class", "secondary")
        load_cal_btn.setFixedWidth(70)
        load_cal_btn.setToolTip("Load calibration file with tuned launcher parameters")
        load_cal_btn.clicked.connect(self._load_launcher_calibration)
        cal_row.addWidget(load_cal_btn)
        section.add_layout(cal_row)

        # Flywheel RPM
        row = ParameterRow("Flywheel RPM", "Flywheel rotation speed")
        self._flywheel_rpm = QDoubleSpinBox()
        self._flywheel_rpm.setRange(0, 10000)
        self._flywheel_rpm.setSingleStep(100)
        self._flywheel_rpm.setValue(0)
        self._flywheel_rpm.setSpecialValueText("Not set")
        self._flywheel_rpm.valueChanged.connect(self._on_param_changed)
        row.add_control(self._flywheel_rpm)
        section.add_widget(row)

        # Flywheel diameter
        row = ParameterRow("Flywheel Dia.", "Flywheel diameter")
        self._flywheel_diameter = QDoubleSpinBox()
        self._flywheel_diameter.setRange(0.02, 0.3)
        self._flywheel_diameter.setSingleStep(0.01)
        self._flywheel_diameter.setValue(self._config.launcher.flywheel_diameter_m)
        self._flywheel_diameter.setSuffix(" m")
        self._flywheel_diameter.valueChanged.connect(self._on_param_changed)
        row.add_control(self._flywheel_diameter)
        section.add_widget(row)

        # Hood pitch
        row = ParameterRow("Hood Pitch", "Hood angle above horizontal")
        self._hood_pitch = QDoubleSpinBox()
        self._hood_pitch.setRange(0, 90)
        self._hood_pitch.setSingleStep(1)
        self._hood_pitch.setValue(0)
        self._hood_pitch.setSuffix("°")
        self._hood_pitch.setSpecialValueText("Not set")
        self._hood_pitch.valueChanged.connect(self._on_param_changed)
        row.add_control(self._hood_pitch)
        section.add_widget(row)

        # Save with export checkbox
        self._save_launcher = QCheckBox("Include in JSON export")
        self._save_launcher.setChecked(True)
        self._save_launcher.setToolTip("Save launcher settings in exported JSON for calibration")
        section.add_widget(self._save_launcher)

        # Simulate button
        self._simulate_btn = QPushButton("Simulate Trajectory")
        self._simulate_btn.setProperty("class", "secondary")
        self._simulate_btn.setToolTip(
            "Generate predicted trajectory from launcher settings.\n"
            "Requires flywheel RPM and hood pitch to be set."
        )
        self._simulate_btn.clicked.connect(self._on_simulate_clicked)
        section.add_widget(self._simulate_btn)

        # Joint calibration button
        self._joint_calib_btn = QPushButton("Run Joint Calibration")
        self._joint_calib_btn.setProperty("class", "secondary")
        self._joint_calib_btn.setToolTip(
            "Fit Cd, Cm, and velocity efficiency jointly across multiple shots.\n"
            "Requires loading trajectory JSONs with launcher settings.\n"
            "This breaks the Cd/Cm correlation problem for accurate calibration."
        )
        self._joint_calib_btn.clicked.connect(self._on_joint_calibration_clicked)
        section.add_widget(self._joint_calib_btn)

        layout.addWidget(section)

    def _on_aero_toggled(self) -> None:
        """Handle aerodynamic model toggle."""
        enabled = self._use_aero_model.isChecked()
        self._ball_mass.setEnabled(enabled)
        self._default_cd.setEnabled(enabled)
        self._default_cm.setEnabled(enabled)
        self._fit_drag.setEnabled(enabled)
        self._fit_magnus.setEnabled(enabled)
        self._fit_spin.setEnabled(enabled)
        self._on_param_changed()

    def _on_simulate_clicked(self) -> None:
        """Handle simulate button click."""
        self.simulate_requested.emit()

    def _on_joint_calibration_clicked(self) -> None:
        """Handle joint calibration button click."""
        self.joint_calibration_requested.emit()

    def _load_launcher_calibration(self) -> None:
        """Load launcher calibration file."""
        from physics.calibration import CalibrationState

        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Launcher Calibration",
            "",
            "JSON Files (*.json);;All Files (*)",
        )
        if path:
            try:
                self._launcher_calibration = CalibrationState.load(path)
                self._launcher_calibration_path = path

                # Update UI with calibrated values
                aero = self._launcher_calibration.aero
                launcher = self._launcher_calibration.launcher

                # Update aero defaults
                self._default_cd.setValue(aero.drag_coefficient)
                self._default_cm.setValue(aero.magnus_coefficient)

                # Update launcher defaults
                self._flywheel_diameter.setValue(launcher.flywheel_diameter_m)

                # Update label
                from pathlib import Path
                self._launcher_calib_label.setText(Path(path).name)
                self._launcher_calib_label.setStyleSheet(f"color: {COLORS['success']}; font-size: 10px;")

            except Exception as e:
                self._launcher_calib_label.setText(f"Error: {e}")
                self._launcher_calib_label.setStyleSheet(f"color: {COLORS['error']}; font-size: 10px;")
                self._launcher_calibration = None

    def _add_visualization_section(self, layout: QVBoxLayout) -> None:
        """Add visualization settings section."""
        section = CollapsibleSection("Visualization")

        self._flip_video = QCheckBox("Flip video upside down")
        self._flip_video.setChecked(False)
        self._flip_video.stateChanged.connect(self._on_vis_changed)
        section.add_widget(self._flip_video)

        self._show_ball = QCheckBox("Show ball detection")
        self._show_ball.setChecked(True)
        self._show_ball.stateChanged.connect(self._on_vis_changed)
        section.add_widget(self._show_ball)

        self._show_tags = QCheckBox("Show AprilTag detections")
        self._show_tags.setChecked(True)
        self._show_tags.stateChanged.connect(self._on_vis_changed)
        section.add_widget(self._show_tags)

        self._show_trajectory = QCheckBox("Show trajectory trail")
        self._show_trajectory.setChecked(True)
        self._show_trajectory.stateChanged.connect(self._on_vis_changed)
        section.add_widget(self._show_trajectory)

        self._show_info = QCheckBox("Show info overlay")
        self._show_info.setChecked(True)
        self._show_info.stateChanged.connect(self._on_vis_changed)
        section.add_widget(self._show_info)

        layout.addWidget(section)

    def _add_processing_section(self, layout: QVBoxLayout) -> None:
        """Add processing settings section (time range)."""
        section = CollapsibleSection("Processing Range")

        # Use full video checkbox
        self._use_full_video = QCheckBox("Process entire video")
        self._use_full_video.setChecked(True)
        self._use_full_video.stateChanged.connect(self._on_range_mode_changed)
        section.add_widget(self._use_full_video)

        # Start frame
        row = ParameterRow("Start Frame", "First frame to process")
        self._start_frame = QSpinBox()
        self._start_frame.setRange(0, 999999)
        self._start_frame.setValue(0)
        self._start_frame.setEnabled(False)
        self._start_frame.valueChanged.connect(self._on_range_changed)
        row.add_control(self._start_frame)
        section.add_widget(row)

        # End frame
        row = ParameterRow("End Frame", "Last frame to process (-1 for end)")
        self._end_frame = QSpinBox()
        self._end_frame.setRange(-1, 999999)
        self._end_frame.setValue(-1)
        self._end_frame.setSpecialValueText("End of video")
        self._end_frame.setEnabled(False)
        self._end_frame.valueChanged.connect(self._on_range_changed)
        row.add_control(self._end_frame)
        section.add_widget(row)

        # Info label showing current selection
        self._range_info = QLabel("Full video will be processed")
        self._range_info.setStyleSheet(f"color: {COLORS['text_muted']}; font-size: 11px;")
        section.add_widget(self._range_info)

        layout.addWidget(section)

    def _on_range_mode_changed(self) -> None:
        """Handle change between full video and range mode."""
        use_full = self._use_full_video.isChecked()
        self._start_frame.setEnabled(not use_full)
        self._end_frame.setEnabled(not use_full)
        self._update_range_info()

    def _on_range_changed(self) -> None:
        """Handle range value change."""
        self._update_range_info()

    def _update_range_info(self) -> None:
        """Update the range info label."""
        if self._use_full_video.isChecked():
            self._range_info.setText("Full video will be processed")
        else:
            start = self._start_frame.value()
            end = self._end_frame.value()
            if end == -1:
                self._range_info.setText(f"Frames {start} to end")
            else:
                count = max(0, end - start + 1)
                self._range_info.setText(f"Frames {start} to {end} ({count} frames)")

    def _load_calibration(self) -> None:
        """Load calibration file."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Calibration File",
            "",
            "Calibration Files (*.json *.yaml *.yml *.xml);;JSON Files (*.json);;YAML Files (*.yaml *.yml);;XML Files (*.xml);;All Files (*)",
        )
        if path:
            self._calibration_path = path
            # Show just filename
            from pathlib import Path
            self._calib_label.setText(Path(path).name)
            self._calib_label.setStyleSheet(f"color: {COLORS['success']};")
            self.calibration_loaded.emit(path)

    def _on_param_changed(self) -> None:
        """Handle parameter change."""
        self._update_config()
        self.parameters_changed.emit()

    def _on_vis_changed(self) -> None:
        """Handle visualization change."""
        self.parameters_changed.emit()

    def _update_config(self) -> None:
        """Update internal config from UI values."""
        # Ball config
        self._config.ball.diameter_m = self._ball_diameter.value()
        self._config.ball.hsv_lower = (
            self._hue_min.value(),
            self._sat_min.value(),
            self._val_min.value(),
        )
        self._config.ball.hsv_upper = (
            self._hue_max.value(),
            self._sat_max.value(),
            self._val_max.value(),
        )
        self._config.ball.min_circularity = self._min_circularity.value()
        self._config.ball.morph_kernel_size = self._morph_kernel.value()
        self._config.ball.min_contour_area = self._min_area.value()

        # AprilTag config
        self._config.apriltag.tag_size_m = self._tag_size.value()
        self._config.apriltag.family = self._tag_family.currentText()
        self._config.apriltag.min_decision_margin = self._min_margin.value()

        # Map combo index to axis string
        axis_map = ["+z", "-z", "+y", "-y", "+x", "-x"]
        self._config.apriltag.tag_up_axis = axis_map[self._tag_up_axis.currentIndex()]

        # Physics config
        self._config.physics.gravity = self._gravity.value()
        self._config.physics.fix_gravity = self._fix_gravity.isChecked()
        self._config.physics.min_points_for_fit = self._min_points.value()
        self._config.physics.slowmo_factor = self._slowmo_factor.value()

        # Aero config
        self._config.aero.use_aero_model = self._use_aero_model.isChecked()
        self._config.aero.ball_mass_kg = self._ball_mass.value()
        self._config.aero.default_drag_coefficient = self._default_cd.value()
        self._config.aero.default_magnus_coefficient = self._default_cm.value()
        self._config.aero.fit_drag = self._fit_drag.isChecked()
        self._config.aero.fit_magnus = self._fit_magnus.isChecked()
        self._config.aero.fit_spin = self._fit_spin.isChecked()

        # Launcher config
        self._config.launcher.flywheel_diameter_m = self._flywheel_diameter.value()

    @property
    def config(self) -> Config:
        """Get current configuration."""
        self._update_config()
        return self._config

    @property
    def calibration_path(self) -> Optional[str]:
        """Get calibration file path."""
        return self._calibration_path

    @property
    def flip_video(self) -> bool:
        return self._flip_video.isChecked()

    @property
    def show_ball(self) -> bool:
        return self._show_ball.isChecked()

    @property
    def show_tags(self) -> bool:
        return self._show_tags.isChecked()

    @property
    def show_trajectory(self) -> bool:
        return self._show_trajectory.isChecked()

    @property
    def show_info(self) -> bool:
        return self._show_info.isChecked()

    @property
    def auto_align_gravity(self) -> bool:
        return self._auto_align_gravity.isChecked()

    def set_calibration_path(self, path: str) -> None:
        """Set calibration path programmatically."""
        self._calibration_path = path
        from pathlib import Path
        self._calib_label.setText(Path(path).name)
        self._calib_label.setStyleSheet(f"color: {COLORS['success']};")

    @property
    def start_frame(self) -> int:
        """Get start frame for processing (0 if using full video)."""
        if self._use_full_video.isChecked():
            return 0
        return self._start_frame.value()

    @property
    def end_frame(self) -> int:
        """Get end frame for processing (-1 means end of video)."""
        if self._use_full_video.isChecked():
            return -1
        return self._end_frame.value()

    def set_video_frame_count(self, frame_count: int) -> None:
        """Update frame range controls when video is loaded.

        Args:
            frame_count: Total number of frames in the video
        """
        self._start_frame.setMaximum(max(0, frame_count - 1))
        self._end_frame.setMaximum(frame_count - 1)
        self._update_range_info()

    def set_slowmo_factor(self, factor: float) -> None:
        """Set the slow-motion factor programmatically.

        Args:
            factor: Slow-motion factor (recording_fps / playback_fps)
        """
        # Round to nearest 0.5 for cleaner values
        factor = round(factor * 2) / 2
        factor = max(1.0, min(32.0, factor))  # Clamp to valid range
        self._slowmo_factor.setValue(factor)

    @property
    def slowmo_factor(self) -> float:
        """Get the current slow-motion factor."""
        return self._slowmo_factor.value()

    @property
    def use_aero_model(self) -> bool:
        """Get whether to use aerodynamic model."""
        return self._use_aero_model.isChecked()

    @property
    def flywheel_rpm(self) -> Optional[float]:
        """Get flywheel RPM if set, None otherwise."""
        val = self._flywheel_rpm.value()
        return val if val > 0 else None

    @property
    def hood_pitch_deg(self) -> Optional[float]:
        """Get hood pitch if set, None otherwise."""
        val = self._hood_pitch.value()
        return val if val > 0 else None

    @property
    def save_launcher_settings(self) -> bool:
        """Get whether to save launcher settings in export."""
        return self._save_launcher.isChecked()

    def get_launcher_settings(self) -> Optional[dict]:
        """Get launcher settings dict if any are set, None otherwise."""
        if not self._save_launcher.isChecked():
            return None

        rpm = self.flywheel_rpm
        pitch = self.hood_pitch_deg

        if rpm is None and pitch is None:
            return None

        return {
            "flywheel_rpm": rpm,
            "flywheel_diameter_m": self._flywheel_diameter.value(),
            "hood_pitch_deg": pitch,
        }

    @property
    def launcher_calibration(self):
        """Get loaded launcher calibration state, or None if not loaded."""
        return self._launcher_calibration

    def set_hsv_from_color(
        self,
        h_center: int,
        s_center: int,
        v_center: int,
        h_range: int,
        s_range: int,
        v_range: int,
        mode: str = "reset",
    ) -> None:
        """Set HSV range from a picked color.

        Args:
            h_center: Hue center value (0-180)
            s_center: Saturation center value (0-255)
            v_center: Value center value (0-255)
            h_range: Hue range (+/-)
            s_range: Saturation range (+/-)
            v_range: Value range (+/-)
            mode: "add" (expand range to include), "subtract" (shrink range to exclude),
                  or "reset" (replace range with clicked color)
        """
        # Block signals to prevent multiple updates
        self._hue_min.blockSignals(True)
        self._hue_max.blockSignals(True)
        self._sat_min.blockSignals(True)
        self._sat_max.blockSignals(True)
        self._val_min.blockSignals(True)
        self._val_max.blockSignals(True)

        # Calculate bounds from clicked color
        clicked_h_min = max(0, h_center - h_range)
        clicked_h_max = min(180, h_center + h_range)
        clicked_s_min = max(0, s_center - s_range)
        clicked_s_max = min(255, s_center + s_range)
        clicked_v_min = max(0, v_center - v_range)
        clicked_v_max = min(255, v_center + v_range)

        if mode == "add":
            # Expand current range to include the clicked color
            h_min = min(self._hue_min.value(), clicked_h_min)
            h_max = max(self._hue_max.value(), clicked_h_max)
            s_min = min(self._sat_min.value(), clicked_s_min)
            s_max = max(self._sat_max.value(), clicked_s_max)
            v_min = min(self._val_min.value(), clicked_v_min)
            v_max = max(self._val_max.value(), clicked_v_max)
        elif mode == "subtract":
            # Shrink current range to exclude the clicked color
            # Strategy: move the nearest boundary towards the center
            current_h_min = self._hue_min.value()
            current_h_max = self._hue_max.value()
            current_s_min = self._sat_min.value()
            current_s_max = self._sat_max.value()
            current_v_min = self._val_min.value()
            current_v_max = self._val_max.value()

            # For each channel, shrink from the side closest to clicked center
            # Hue
            if h_center - current_h_min < current_h_max - h_center:
                h_min = min(current_h_max, max(current_h_min, h_center + h_range + 1))
                h_max = current_h_max
            else:
                h_min = current_h_min
                h_max = max(current_h_min, min(current_h_max, h_center - h_range - 1))

            # Saturation
            if s_center - current_s_min < current_s_max - s_center:
                s_min = min(current_s_max, max(current_s_min, s_center + s_range + 1))
                s_max = current_s_max
            else:
                s_min = current_s_min
                s_max = max(current_s_min, min(current_s_max, s_center - s_range - 1))

            # Value
            if v_center - current_v_min < current_v_max - v_center:
                v_min = min(current_v_max, max(current_v_min, v_center + v_range + 1))
                v_max = current_v_max
            else:
                v_min = current_v_min
                v_max = max(current_v_min, min(current_v_max, v_center - v_range - 1))
        else:  # mode == "reset"
            # Replace range with clicked color
            h_min = clicked_h_min
            h_max = clicked_h_max
            s_min = clicked_s_min
            s_max = clicked_s_max
            v_min = clicked_v_min
            v_max = clicked_v_max

        # Set values
        self._hue_min.setValue(h_min)
        self._hue_max.setValue(h_max)
        self._sat_min.setValue(s_min)
        self._sat_max.setValue(s_max)
        self._val_min.setValue(v_min)
        self._val_max.setValue(v_max)

        # Unblock signals
        self._hue_min.blockSignals(False)
        self._hue_max.blockSignals(False)
        self._sat_min.blockSignals(False)
        self._sat_max.blockSignals(False)
        self._val_min.blockSignals(False)
        self._val_max.blockSignals(False)

        # Trigger single update
        self._on_param_changed()
