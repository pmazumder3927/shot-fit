"""3D trajectory visualization widget using pyqtgraph."""

from typing import List, Optional, Tuple

import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal, QTimer
from PyQt6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QCheckBox,
    QComboBox,
)

from gui.theme import COLORS
from physics.parabola import FittedTrajectory
from physics.aerodynamics import AeroFittedTrajectory

# Lazy import for pyqtgraph OpenGL - defer until actually needed
pg = None
gl = None
HAS_OPENGL = None  # None = not yet checked


def _init_opengl():
    """Lazily initialize OpenGL support."""
    global pg, gl, HAS_OPENGL
    if HAS_OPENGL is not None:
        return HAS_OPENGL

    try:
        import pyqtgraph as _pg
        import pyqtgraph.opengl as _gl
        pg = _pg
        gl = _gl
        HAS_OPENGL = True
    except (ImportError, RuntimeError, Exception) as e:
        print(f"OpenGL initialization failed: {e}")
        HAS_OPENGL = False

    return HAS_OPENGL


class Trajectory3DWidget(QWidget):
    """3D visualization of ball trajectory."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)

        self._raw_positions: Optional[np.ndarray] = None
        self._fitted_trajectory: Optional[FittedTrajectory] = None
        self._simulated_positions: Optional[np.ndarray] = None  # Predicted trajectory
        self._aero_trajectory: Optional[AeroFittedTrajectory] = None  # Aero fit
        self._current_time: float = 0.0
        self._gl_widget = None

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

        # Check if OpenGL is available (lazy init)
        # Note: OpenGL can cause malloc errors on some systems, so we wrap in try/except
        opengl_available = False
        try:
            opengl_available = _init_opengl()
        except Exception as e:
            print(f"OpenGL check failed: {e}")
            opengl_available = False

        if not opengl_available:
            fallback_label = QLabel("3D visualization unavailable\n(OpenGL not supported)")
            fallback_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            fallback_label.setStyleSheet(f"""
                color: {COLORS['text_muted']};
                font-size: 14px;
                background-color: {COLORS['bg_tertiary']};
                border-radius: 8px;
                padding: 40px;
            """)
            layout.addWidget(fallback_label, 1)

            # Create dummy checkboxes that do nothing
            self._show_raw = QCheckBox("Raw points")
            self._show_fitted = QCheckBox("Fitted curve")
            self._show_apex = QCheckBox("Apex")
            self._show_tags = QCheckBox("Tags")
            self._show_simulated = QCheckBox("Simulated")
            self._show_aero = QCheckBox("Aero Fit")
            self._gl_initialized = False
            self._gl_container = None
            self._gl_container_layout = None
            # Initialize plot items as None
            self._raw_scatter = None
            self._fitted_line = None
            self._simulated_line = None
            self._aero_line = None
            self._current_marker = None
            self._apex_marker = None
            self._tag_markers = None
            self._highlight_marker = None
            return

        # 3D view - defer actual OpenGL creation to avoid startup crashes
        self._gl_initialized = False
        self._gl_container = QWidget()
        self._gl_container_layout = QVBoxLayout(self._gl_container)
        self._gl_container_layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._gl_container, 1)

        # Use a timer to defer OpenGL initialization until after window is shown
        QTimer.singleShot(100, self._deferred_gl_init)

        # Plot items (will be created when data is set)
        self._raw_scatter = None
        self._fitted_line = None
        self._simulated_line = None  # Predicted trajectory line
        self._aero_line = None  # Aerodynamic fit line
        self._current_marker = None
        self._apex_marker = None
        self._tag_markers = None  # AprilTag position markers

        # Store numpy arrays to prevent garbage collection while GL uses them
        self._raw_colors = None
        self._fitted_line_positions = None
        self._simulated_line_positions = None
        self._aero_line_positions = None
        self._apex_marker_pos = None
        self._current_marker_pos = None
        self._tag_positions_array = None
        self._highlight_marker_pos = None

        # Frame tracking for highlighting
        self._frame_indices = None
        self._highlighted_frame = -1
        self._highlight_marker = None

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

        self._show_tags = QCheckBox("Tags")
        self._show_tags.setChecked(True)
        self._show_tags.stateChanged.connect(self._update_visibility)
        options_layout.addWidget(self._show_tags)

        self._show_simulated = QCheckBox("Simulated")
        self._show_simulated.setChecked(True)
        self._show_simulated.setToolTip("Show predicted trajectory from launcher settings")
        self._show_simulated.stateChanged.connect(self._update_visibility)
        options_layout.addWidget(self._show_simulated)

        self._show_aero = QCheckBox("Aero Fit")
        self._show_aero.setChecked(True)
        self._show_aero.setToolTip("Show aerodynamic fitted trajectory")
        self._show_aero.stateChanged.connect(self._update_visibility)
        options_layout.addWidget(self._show_aero)

        options_layout.addStretch()

        layout.addLayout(options_layout)

    def _add_axes(self) -> None:
        """Add coordinate axes to the view."""
        if self._gl_widget is None or not HAS_OPENGL:
            return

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

    def _deferred_gl_init(self) -> None:
        """Initialize OpenGL widget after window is shown to avoid startup crashes."""
        if self._gl_initialized:
            return

        try:
            self._gl_widget = gl.GLViewWidget()
            self._gl_widget.setBackgroundColor(COLORS["bg_tertiary"])
            self._gl_widget.setCameraPosition(distance=5, elevation=30, azimuth=45)
            self._gl_container_layout.addWidget(self._gl_widget)

            # Add grid
            self._grid = gl.GLGridItem()
            self._grid.setSize(4, 4)
            self._grid.setSpacing(0.5, 0.5)
            self._grid.setColor((100, 100, 100, 50))
            self._gl_widget.addItem(self._grid)

            # Add axis
            self._add_axes()
            self._gl_initialized = True

        except Exception as e:
            # OpenGL failed to initialize
            print(f"OpenGL initialization failed: {e}")
            fallback_label = QLabel(f"3D visualization failed:\n{e}")
            fallback_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            fallback_label.setStyleSheet(f"""
                color: {COLORS['text_muted']};
                background-color: {COLORS['bg_tertiary']};
                border-radius: 8px;
                padding: 40px;
            """)
            self._gl_container_layout.addWidget(fallback_label)
            self._gl_widget = None

    def set_raw_positions(
        self,
        positions: np.ndarray,
        confidences: Optional[np.ndarray] = None,
        frame_indices: Optional[np.ndarray] = None,
    ) -> None:
        """Set raw detected positions.

        Args:
            positions: Nx3 array of positions
            confidences: Optional Nx1 array of confidences for coloring
            frame_indices: Optional Nx1 array of frame indices for highlighting
        """
        # Store copy to prevent garbage collection
        self._raw_positions = positions.copy() if positions is not None else None
        self._frame_indices = frame_indices.copy() if frame_indices is not None else None
        self._highlighted_frame = -1

        if self._gl_widget is None or not HAS_OPENGL:
            return

        # Remove old scatter and highlight marker
        if self._raw_scatter is not None:
            self._gl_widget.removeItem(self._raw_scatter)
        if hasattr(self, '_highlight_marker') and self._highlight_marker is not None:
            self._gl_widget.removeItem(self._highlight_marker)
            self._highlight_marker = None

        if positions is None or len(positions) == 0:
            self._raw_scatter = None
            return

        # Color by confidence or use default - store to prevent GC
        if confidences is not None:
            # Map confidence to color (low=red, high=green)
            self._raw_colors = np.zeros((len(positions), 4))
            self._raw_colors[:, 0] = 1 - confidences  # Red
            self._raw_colors[:, 1] = confidences  # Green
            self._raw_colors[:, 2] = 0.3
            self._raw_colors[:, 3] = 0.8
        else:
            self._raw_colors = (0.3, 0.9, 0.9, 0.8)

        self._raw_scatter = gl.GLScatterPlotItem(
            pos=self._raw_positions,
            color=self._raw_colors,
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

        if self._gl_widget is None or not HAS_OPENGL:
            return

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
        # Store array to prevent garbage collection
        self._fitted_line_positions = trajectory.positions_at_times(times).copy()

        # Create fitted line
        self._fitted_line = gl.GLLinePlotItem(
            pos=self._fitted_line_positions,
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
            # Store array to prevent garbage collection
            self._apex_marker_pos = np.array([apex_pos]).copy()

            self._apex_marker = gl.GLScatterPlotItem(
                pos=self._apex_marker_pos,
                color=(1, 0.84, 0, 1),  # Gold
                size=15,
                pxMode=True,
            )
            self._gl_widget.addItem(self._apex_marker)
            self._apex_marker.setVisible(self._show_apex.isChecked())

    def set_tag_positions(
        self,
        positions: List[np.ndarray],
        tag_ids: Optional[List[int]] = None,
    ) -> None:
        """Set AprilTag positions for visualization.

        Args:
            positions: List of 3D positions for each tag
            tag_ids: Optional list of tag IDs (for labeling)
        """
        if self._gl_widget is None or not HAS_OPENGL:
            return

        # Remove old markers
        if self._tag_markers is not None:
            self._gl_widget.removeItem(self._tag_markers)
            self._tag_markers = None

        if not positions:
            self._tag_positions_array = None
            return

        # Convert to array and store to prevent garbage collection
        self._tag_positions_array = np.array(positions).copy()

        # Create tag markers (cyan squares)
        self._tag_markers = gl.GLScatterPlotItem(
            pos=self._tag_positions_array,
            color=(0, 1, 1, 1),  # Cyan
            size=20,
            pxMode=True,
        )
        self._gl_widget.addItem(self._tag_markers)
        self._tag_markers.setVisible(self._show_tags.isChecked())

    def set_simulated_trajectory(
        self,
        positions: np.ndarray,
    ) -> None:
        """Set simulated/predicted trajectory.

        Args:
            positions: Nx3 array of predicted positions
        """
        self._simulated_positions = positions.copy() if positions is not None else None

        if self._gl_widget is None or not HAS_OPENGL:
            return

        # Remove old line
        if self._simulated_line is not None:
            self._gl_widget.removeItem(self._simulated_line)
            self._simulated_line = None

        if positions is None or len(positions) == 0:
            self._simulated_line_positions = None
            return

        # Store array to prevent garbage collection
        self._simulated_line_positions = positions.copy()

        # Create simulated line (orange/yellow dashed appearance via segments)
        self._simulated_line = gl.GLLinePlotItem(
            pos=self._simulated_line_positions,
            color=(1.0, 0.65, 0.0, 0.9),  # Orange
            width=2.5,
        )
        self._gl_widget.addItem(self._simulated_line)
        self._simulated_line.setVisible(self._show_simulated.isChecked())

    def set_aero_trajectory(
        self,
        aero_trajectory: AeroFittedTrajectory,
        num_points: int = 200,
    ) -> None:
        """Set aerodynamic fitted trajectory.

        Args:
            aero_trajectory: Aerodynamic fitted trajectory
            num_points: Number of points to generate for the curve
        """
        self._aero_trajectory = aero_trajectory

        if self._gl_widget is None or not HAS_OPENGL:
            return

        # Remove old line
        if self._aero_line is not None:
            self._gl_widget.removeItem(self._aero_line)
            self._aero_line = None

        if aero_trajectory is None:
            self._aero_line_positions = None
            return

        # Generate trajectory points using the aero simulator
        from physics.aerodynamics import AeroSimulator

        simulator = AeroSimulator(aero_trajectory.aero_params)
        t_start, t_end = aero_trajectory.time_range
        times = np.linspace(t_start, t_end * 1.2, num_points)

        positions = simulator.simulate_at_times(
            aero_trajectory.initial_position,
            aero_trajectory.initial_velocity,
            aero_trajectory.spin_vector,
            times,
        )

        # Store array to prevent garbage collection
        self._aero_line_positions = positions.copy()

        # Create aero line (green)
        self._aero_line = gl.GLLinePlotItem(
            pos=self._aero_line_positions,
            color=(0.2, 0.9, 0.4, 0.9),  # Green
            width=2.5,
        )
        self._gl_widget.addItem(self._aero_line)
        self._aero_line.setVisible(self._show_aero.isChecked())

    def set_current_time(self, time: float) -> None:
        """Update current time marker.

        Args:
            time: Current time in seconds
        """
        self._current_time = time

        if self._gl_widget is None or not HAS_OPENGL:
            return

        if self._fitted_trajectory is None:
            return

        # Remove old marker
        if self._current_marker is not None:
            self._gl_widget.removeItem(self._current_marker)

        # Add new marker at current position
        pos = self._fitted_trajectory.position_at_time(time)
        # Store array to prevent garbage collection
        self._current_marker_pos = np.array([pos]).copy()
        self._current_marker = gl.GLScatterPlotItem(
            pos=self._current_marker_pos,
            color=(1, 1, 1, 1),
            size=12,
            pxMode=True,
        )
        self._gl_widget.addItem(self._current_marker)

    def highlight_frame(self, frame_idx: int) -> None:
        """Highlight the detection point corresponding to a frame.

        Args:
            frame_idx: Frame index to highlight
        """
        if self._gl_widget is None or not HAS_OPENGL:
            return

        # Remove old highlight
        if self._highlight_marker is not None:
            self._gl_widget.removeItem(self._highlight_marker)
            self._highlight_marker = None

        # Check if we have frame indices and positions
        if self._frame_indices is None or self._raw_positions is None:
            return

        # Find the position for this frame
        matches = np.where(self._frame_indices == frame_idx)[0]
        if len(matches) == 0:
            # No detection for this frame
            self._highlighted_frame = -1
            return

        # Get the position
        idx = matches[0]
        pos = self._raw_positions[idx]
        self._highlighted_frame = frame_idx

        # Create highlight marker (larger, bright yellow)
        self._highlight_marker_pos = np.array([pos]).copy()
        self._highlight_marker = gl.GLScatterPlotItem(
            pos=self._highlight_marker_pos,
            color=(1, 1, 0, 1),  # Bright yellow
            size=18,
            pxMode=True,
        )
        self._gl_widget.addItem(self._highlight_marker)

    def _update_visibility(self) -> None:
        """Update visibility of plot items."""
        if self._raw_scatter is not None:
            self._raw_scatter.setVisible(self._show_raw.isChecked())
        if self._fitted_line is not None:
            self._fitted_line.setVisible(self._show_fitted.isChecked())
        if self._apex_marker is not None:
            self._apex_marker.setVisible(self._show_apex.isChecked())
        if self._tag_markers is not None:
            self._tag_markers.setVisible(self._show_tags.isChecked())
        if self._simulated_line is not None:
            self._simulated_line.setVisible(self._show_simulated.isChecked())
        if self._aero_line is not None:
            self._aero_line.setVisible(self._show_aero.isChecked())

    def _on_view_changed(self, index: int) -> None:
        """Handle view preset change."""
        if self._gl_widget is None:
            return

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
        if self._gl_widget is None or not HAS_OPENGL:
            return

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
        self._simulated_positions = None
        self._aero_trajectory = None
        self._frame_indices = None
        self._highlighted_frame = -1

        # Clear stored arrays
        self._raw_colors = None
        self._fitted_line_positions = None
        self._simulated_line_positions = None
        self._aero_line_positions = None
        self._apex_marker_pos = None
        self._current_marker_pos = None
        self._tag_positions_array = None
        self._highlight_marker_pos = None

        if self._gl_widget is None:
            return

        if self._raw_scatter is not None:
            self._gl_widget.removeItem(self._raw_scatter)
            self._raw_scatter = None

        if self._fitted_line is not None:
            self._gl_widget.removeItem(self._fitted_line)
            self._fitted_line = None

        if self._simulated_line is not None:
            self._gl_widget.removeItem(self._simulated_line)
            self._simulated_line = None

        if self._aero_line is not None:
            self._gl_widget.removeItem(self._aero_line)
            self._aero_line = None

        if self._current_marker is not None:
            self._gl_widget.removeItem(self._current_marker)
            self._current_marker = None

        if self._apex_marker is not None:
            self._gl_widget.removeItem(self._apex_marker)
            self._apex_marker = None

        if self._tag_markers is not None:
            self._gl_widget.removeItem(self._tag_markers)
            self._tag_markers = None

        if self._highlight_marker is not None:
            self._gl_widget.removeItem(self._highlight_marker)
            self._highlight_marker = None
