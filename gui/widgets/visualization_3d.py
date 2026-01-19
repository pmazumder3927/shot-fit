"""3D trajectory visualization widget using pyqtgraph."""

from typing import List, Optional, Tuple

import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QCheckBox,
    QComboBox,
)

import pyqtgraph as pg
import pyqtgraph.opengl as gl

from gui.theme import COLORS
from physics.parabola import FittedTrajectory


class Trajectory3DWidget(QWidget):
    """3D visualization of ball trajectory."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)

        self._raw_positions: Optional[np.ndarray] = None
        self._fitted_trajectory: Optional[FittedTrajectory] = None
        self._current_time: float = 0.0

        self._setup_ui()

    def _setup_ui(self) -> None:
        """Setup the user interface."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        # Title bar with controls
        title_bar = QHBoxLayout()

        title = QLabel("3D Trajectory")
        title.setStyleSheet(f"font-weight: 600; color: {COLORS['text_primary']};")
        title_bar.addWidget(title)

        title_bar.addStretch()

        # View preset buttons
        self._view_combo = QComboBox()
        self._view_combo.addItems([
            "Perspective",
            "Top (XY)",
            "Side (XZ)",
            "Front (YZ)",
        ])
        self._view_combo.setFixedWidth(100)
        self._view_combo.currentIndexChanged.connect(self._on_view_changed)
        title_bar.addWidget(self._view_combo)

        reset_btn = QPushButton("Reset")
        reset_btn.setProperty("class", "secondary")
        reset_btn.setFixedWidth(60)
        reset_btn.clicked.connect(self._reset_view)
        title_bar.addWidget(reset_btn)

        layout.addLayout(title_bar)

        # 3D view
        self._gl_widget = gl.GLViewWidget()
        self._gl_widget.setBackgroundColor(COLORS["bg_tertiary"])
        self._gl_widget.setCameraPosition(distance=5, elevation=30, azimuth=45)
        layout.addWidget(self._gl_widget, 1)

        # Add grid
        self._grid = gl.GLGridItem()
        self._grid.setSize(4, 4)
        self._grid.setSpacing(0.5, 0.5)
        self._grid.setColor((100, 100, 100, 50))
        self._gl_widget.addItem(self._grid)

        # Add axis
        self._add_axes()

        # Plot items (will be created when data is set)
        self._raw_scatter: Optional[gl.GLScatterPlotItem] = None
        self._fitted_line: Optional[gl.GLLinePlotItem] = None
        self._current_marker: Optional[gl.GLScatterPlotItem] = None
        self._apex_marker: Optional[gl.GLScatterPlotItem] = None

        # Visualization options
        options_layout = QHBoxLayout()

        self._show_raw = QCheckBox("Raw points")
        self._show_raw.setChecked(True)
        self._show_raw.stateChanged.connect(self._update_visibility)
        options_layout.addWidget(self._show_raw)

        self._show_fitted = QCheckBox("Fitted curve")
        self._show_fitted.setChecked(True)
        self._show_fitted.stateChanged.connect(self._update_visibility)
        options_layout.addWidget(self._show_fitted)

        self._show_apex = QCheckBox("Apex")
        self._show_apex.setChecked(True)
        self._show_apex.stateChanged.connect(self._update_visibility)
        options_layout.addWidget(self._show_apex)

        options_layout.addStretch()

        layout.addLayout(options_layout)

    def _add_axes(self) -> None:
        """Add coordinate axes to the view."""
        axis_length = 1.0

        # X axis (red)
        x_axis = gl.GLLinePlotItem(
            pos=np.array([[0, 0, 0], [axis_length, 0, 0]]),
            color=(1, 0.3, 0.3, 1),
            width=2,
        )
        self._gl_widget.addItem(x_axis)

        # Y axis (green)
        y_axis = gl.GLLinePlotItem(
            pos=np.array([[0, 0, 0], [0, axis_length, 0]]),
            color=(0.3, 1, 0.3, 1),
            width=2,
        )
        self._gl_widget.addItem(y_axis)

        # Z axis (blue)
        z_axis = gl.GLLinePlotItem(
            pos=np.array([[0, 0, 0], [0, 0, axis_length]]),
            color=(0.3, 0.5, 1, 1),
            width=2,
        )
        self._gl_widget.addItem(z_axis)

        # Axis labels
        # Note: pyqtgraph GL doesn't have built-in text, so we skip labels

    def set_raw_positions(
        self,
        positions: np.ndarray,
        confidences: Optional[np.ndarray] = None,
    ) -> None:
        """Set raw detected positions.

        Args:
            positions: Nx3 array of positions
            confidences: Optional Nx1 array of confidences for coloring
        """
        self._raw_positions = positions

        # Remove old scatter
        if self._raw_scatter is not None:
            self._gl_widget.removeItem(self._raw_scatter)

        if positions is None or len(positions) == 0:
            self._raw_scatter = None
            return

        # Color by confidence or use default
        if confidences is not None:
            # Map confidence to color (low=red, high=green)
            colors = np.zeros((len(positions), 4))
            colors[:, 0] = 1 - confidences  # Red
            colors[:, 1] = confidences  # Green
            colors[:, 2] = 0.3
            colors[:, 3] = 0.8
        else:
            colors = (0.3, 0.9, 0.9, 0.8)

        self._raw_scatter = gl.GLScatterPlotItem(
            pos=positions,
            color=colors,
            size=8,
            pxMode=True,
        )
        self._gl_widget.addItem(self._raw_scatter)
        self._raw_scatter.setVisible(self._show_raw.isChecked())

        # Auto-fit view
        self._auto_fit_view()

    def set_fitted_trajectory(self, trajectory: FittedTrajectory) -> None:
        """Set fitted trajectory.

        Args:
            trajectory: Fitted ballistic trajectory
        """
        self._fitted_trajectory = trajectory

        # Remove old items
        if self._fitted_line is not None:
            self._gl_widget.removeItem(self._fitted_line)
        if self._apex_marker is not None:
            self._gl_widget.removeItem(self._apex_marker)

        if trajectory is None:
            self._fitted_line = None
            self._apex_marker = None
            return

        # Generate fitted curve points
        t_start, t_end = trajectory.time_range
        times = np.linspace(t_start, t_end * 1.2, 200)  # Extend slightly
        positions = trajectory.positions_at_times(times)

        # Create fitted line
        self._fitted_line = gl.GLLinePlotItem(
            pos=positions,
            color=(0.31, 0.27, 0.9, 1),  # Accent color
            width=3,
        )
        self._gl_widget.addItem(self._fitted_line)
        self._fitted_line.setVisible(self._show_fitted.isChecked())

        # Add apex marker
        v0z = trajectory.initial_velocity[2]
        g = trajectory.gravity
        if g > 0 and v0z > 0:
            t_apex = v0z / g
            apex_pos = trajectory.position_at_time(t_apex)

            self._apex_marker = gl.GLScatterPlotItem(
                pos=np.array([apex_pos]),
                color=(1, 0.84, 0, 1),  # Gold
                size=15,
                pxMode=True,
            )
            self._gl_widget.addItem(self._apex_marker)
            self._apex_marker.setVisible(self._show_apex.isChecked())

    def set_current_time(self, time: float) -> None:
        """Update current time marker.

        Args:
            time: Current time in seconds
        """
        self._current_time = time

        if self._fitted_trajectory is None:
            return

        # Remove old marker
        if self._current_marker is not None:
            self._gl_widget.removeItem(self._current_marker)

        # Add new marker at current position
        pos = self._fitted_trajectory.position_at_time(time)
        self._current_marker = gl.GLScatterPlotItem(
            pos=np.array([pos]),
            color=(1, 1, 1, 1),
            size=12,
            pxMode=True,
        )
        self._gl_widget.addItem(self._current_marker)

    def _update_visibility(self) -> None:
        """Update visibility of plot items."""
        if self._raw_scatter is not None:
            self._raw_scatter.setVisible(self._show_raw.isChecked())
        if self._fitted_line is not None:
            self._fitted_line.setVisible(self._show_fitted.isChecked())
        if self._apex_marker is not None:
            self._apex_marker.setVisible(self._show_apex.isChecked())

    def _on_view_changed(self, index: int) -> None:
        """Handle view preset change."""
        if index == 0:  # Perspective
            self._gl_widget.setCameraPosition(
                distance=5, elevation=30, azimuth=45
            )
        elif index == 1:  # Top (XY)
            self._gl_widget.setCameraPosition(
                distance=5, elevation=90, azimuth=0
            )
        elif index == 2:  # Side (XZ)
            self._gl_widget.setCameraPosition(
                distance=5, elevation=0, azimuth=0
            )
        elif index == 3:  # Front (YZ)
            self._gl_widget.setCameraPosition(
                distance=5, elevation=0, azimuth=90
            )

    def _reset_view(self) -> None:
        """Reset view to default."""
        self._view_combo.setCurrentIndex(0)
        self._auto_fit_view()

    def _auto_fit_view(self) -> None:
        """Auto-fit camera to show all data."""
        if self._raw_positions is None or len(self._raw_positions) == 0:
            return

        # Calculate bounding box
        min_pos = np.min(self._raw_positions, axis=0)
        max_pos = np.max(self._raw_positions, axis=0)
        center = (min_pos + max_pos) / 2
        extent = np.max(max_pos - min_pos)

        # Set camera
        distance = max(extent * 2, 2)
        self._gl_widget.setCameraPosition(
            pos=pg.Vector(center[0], center[1], center[2]),
            distance=distance,
            elevation=30,
            azimuth=45,
        )

    def clear(self) -> None:
        """Clear all data from the view."""
        self._raw_positions = None
        self._fitted_trajectory = None

        if self._raw_scatter is not None:
            self._gl_widget.removeItem(self._raw_scatter)
            self._raw_scatter = None

        if self._fitted_line is not None:
            self._gl_widget.removeItem(self._fitted_line)
            self._fitted_line = None

        if self._current_marker is not None:
            self._gl_widget.removeItem(self._current_marker)
            self._current_marker = None

        if self._apex_marker is not None:
            self._gl_widget.removeItem(self._apex_marker)
            self._apex_marker = None
