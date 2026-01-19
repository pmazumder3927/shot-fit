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
from config import Config, BallConfig, AprilTagConfig, PhysicsConfig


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

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)

        self._config = Config()
        self._calibration_path: Optional[str] = None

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

        # Visualization section
        self._add_visualization_section(layout)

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

        layout.addWidget(section)

    def _add_physics_section(self, layout: QVBoxLayout) -> None:
        """Add physics settings section."""
        section = CollapsibleSection("Physics & Fitting")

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

        # Min points for fit
        row = ParameterRow("Min Points", "Minimum points for trajectory fit")
        self._min_points = QSpinBox()
        self._min_points.setRange(3, 50)
        self._min_points.setValue(self._config.physics.min_points_for_fit)
        self._min_points.valueChanged.connect(self._on_param_changed)
        row.add_control(self._min_points)
        section.add_widget(row)

        layout.addWidget(section)

    def _add_visualization_section(self, layout: QVBoxLayout) -> None:
        """Add visualization settings section."""
        section = CollapsibleSection("Visualization")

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

        # Physics config
        self._config.physics.gravity = self._gravity.value()
        self._config.physics.fix_gravity = self._fix_gravity.isChecked()
        self._config.physics.min_points_for_fit = self._min_points.value()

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

    def set_calibration_path(self, path: str) -> None:
        """Set calibration path programmatically."""
        self._calibration_path = path
        from pathlib import Path
        self._calib_label.setText(Path(path).name)
        self._calib_label.setStyleSheet(f"color: {COLORS['success']};")
