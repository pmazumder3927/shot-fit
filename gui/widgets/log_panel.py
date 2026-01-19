"""Logging and debug panel widget."""

from datetime import datetime
from enum import Enum
from typing import Optional

from PyQt6.QtCore import Qt, pyqtSignal, QTimer
from PyQt6.QtGui import QTextCursor, QColor
from PyQt6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTextEdit,
    QComboBox,
    QCheckBox,
    QProgressBar,
)

from gui.theme import COLORS


class LogLevel(Enum):
    """Log message levels."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    SUCCESS = "SUCCESS"


LOG_COLORS = {
    LogLevel.DEBUG: COLORS["text_muted"],
    LogLevel.INFO: COLORS["text_secondary"],
    LogLevel.WARNING: COLORS["warning"],
    LogLevel.ERROR: COLORS["error"],
    LogLevel.SUCCESS: COLORS["success"],
}


class LogPanel(QWidget):
    """Panel for displaying logs and debug information."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)

        self._auto_scroll = True
        self._min_level = LogLevel.INFO

        self._setup_ui()

    def _setup_ui(self) -> None:
        """Setup the user interface."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        # Title bar with controls
        title_bar = QHBoxLayout()

        title = QLabel("Log")
        title.setStyleSheet(f"font-weight: 600; color: {COLORS['text_primary']};")
        title_bar.addWidget(title)

        title_bar.addStretch()

        # Level filter
        level_label = QLabel("Level:")
        level_label.setStyleSheet(f"color: {COLORS['text_muted']};")
        title_bar.addWidget(level_label)

        self._level_combo = QComboBox()
        self._level_combo.addItems(["DEBUG", "INFO", "WARNING", "ERROR"])
        self._level_combo.setCurrentText("INFO")
        self._level_combo.setFixedWidth(90)
        self._level_combo.currentTextChanged.connect(self._on_level_changed)
        title_bar.addWidget(self._level_combo)

        # Auto-scroll toggle
        self._auto_scroll_check = QCheckBox("Auto-scroll")
        self._auto_scroll_check.setChecked(True)
        self._auto_scroll_check.stateChanged.connect(
            lambda s: setattr(self, "_auto_scroll", s == Qt.CheckState.Checked.value)
        )
        title_bar.addWidget(self._auto_scroll_check)

        # Clear button
        clear_btn = QPushButton("Clear")
        clear_btn.setProperty("class", "secondary")
        clear_btn.setFixedWidth(60)
        clear_btn.clicked.connect(self.clear)
        title_bar.addWidget(clear_btn)

        layout.addLayout(title_bar)

        # Progress bar (hidden by default)
        self._progress_bar = QProgressBar()
        self._progress_bar.setTextVisible(True)
        self._progress_bar.setFormat("%v / %m frames (%p%)")
        self._progress_bar.hide()
        layout.addWidget(self._progress_bar)

        # Log text area
        self._log_text = QTextEdit()
        self._log_text.setReadOnly(True)
        self._log_text.setStyleSheet(f"""
            QTextEdit {{
                background-color: {COLORS["bg_tertiary"]};
                color: {COLORS["text_primary"]};
                border: 1px solid {COLORS["border"]};
                border-radius: 6px;
                padding: 8px;
                font-family: "JetBrains Mono", "Fira Code", "Consolas", monospace;
                font-size: 11px;
            }}
        """)
        layout.addWidget(self._log_text, 1)

        # Stats bar
        self._stats_label = QLabel("Ready")
        self._stats_label.setStyleSheet(f"""
            color: {COLORS['text_muted']};
            font-size: 11px;
            padding: 4px 8px;
            background-color: {COLORS['bg_tertiary']};
            border-radius: 4px;
        """)
        layout.addWidget(self._stats_label)

    def _on_level_changed(self, level_str: str) -> None:
        """Handle log level filter change."""
        self._min_level = LogLevel[level_str]

    def log(self, message: str, level: LogLevel = LogLevel.INFO) -> None:
        """Add a log message.

        Args:
            message: Log message
            level: Log level
        """
        # Filter by level
        level_order = [LogLevel.DEBUG, LogLevel.INFO, LogLevel.WARNING, LogLevel.ERROR, LogLevel.SUCCESS]
        if level_order.index(level) < level_order.index(self._min_level) and level != LogLevel.SUCCESS:
            return

        # Format message
        timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        color = LOG_COLORS.get(level, COLORS["text_primary"])

        # Add to log
        cursor = self._log_text.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)

        # Insert timestamp in muted color
        cursor.insertHtml(
            f'<span style="color: {COLORS["text_muted"]}">[{timestamp}]</span> '
        )

        # Insert level badge
        cursor.insertHtml(
            f'<span style="color: {color}; font-weight: bold;">[{level.value}]</span> '
        )

        # Insert message
        cursor.insertHtml(f'<span style="color: {color}">{message}</span><br>')

        # Auto-scroll
        if self._auto_scroll:
            self._log_text.setTextCursor(cursor)
            self._log_text.ensureCursorVisible()

    def debug(self, message: str) -> None:
        """Log debug message."""
        self.log(message, LogLevel.DEBUG)

    def info(self, message: str) -> None:
        """Log info message."""
        self.log(message, LogLevel.INFO)

    def warning(self, message: str) -> None:
        """Log warning message."""
        self.log(message, LogLevel.WARNING)

    def error(self, message: str) -> None:
        """Log error message."""
        self.log(message, LogLevel.ERROR)

    def success(self, message: str) -> None:
        """Log success message."""
        self.log(message, LogLevel.SUCCESS)

    def clear(self) -> None:
        """Clear the log."""
        self._log_text.clear()

    def set_progress(self, current: int, total: int, message: str = "") -> None:
        """Update progress bar.

        Args:
            current: Current progress value
            total: Total value
            message: Optional status message
        """
        if not self._progress_bar.isVisible():
            self._progress_bar.show()

        self._progress_bar.setMaximum(total)
        self._progress_bar.setValue(current)

        if message:
            self._stats_label.setText(message)

    def hide_progress(self) -> None:
        """Hide the progress bar."""
        self._progress_bar.hide()

    def set_stats(self, message: str) -> None:
        """Update stats label.

        Args:
            message: Stats message to display
        """
        self._stats_label.setText(message)


class ProcessingStatus(QWidget):
    """Widget showing current processing status."""

    cancelled = pyqtSignal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)

        self._setup_ui()
        self._is_processing = False

    def _setup_ui(self) -> None:
        """Setup the user interface."""
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(12)

        self.setStyleSheet(f"""
            QWidget {{
                background-color: {COLORS["bg_card"]};
                border-radius: 8px;
            }}
        """)

        # Status icon (animated dots)
        self._status_icon = QLabel("●")
        self._status_icon.setStyleSheet(f"color: {COLORS['accent']}; font-size: 16px;")
        layout.addWidget(self._status_icon)

        # Status text
        self._status_text = QLabel("Ready")
        self._status_text.setStyleSheet(f"color: {COLORS['text_primary']};")
        layout.addWidget(self._status_text, 1)

        # Progress
        self._progress = QProgressBar()
        self._progress.setFixedWidth(150)
        self._progress.setTextVisible(True)
        self._progress.hide()
        layout.addWidget(self._progress)

        # Cancel button
        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.setProperty("class", "danger")
        self._cancel_btn.setFixedWidth(70)
        self._cancel_btn.clicked.connect(self.cancelled.emit)
        self._cancel_btn.hide()
        layout.addWidget(self._cancel_btn)

        # Animation timer
        self._anim_timer = QTimer(self)
        self._anim_timer.timeout.connect(self._animate)
        self._anim_state = 0

    def _animate(self) -> None:
        """Animate the status icon."""
        dots = ["●  ", " ● ", "  ●", " ● "]
        self._status_icon.setText(dots[self._anim_state % len(dots)])
        self._anim_state += 1

    def start_processing(self, message: str = "Processing...") -> None:
        """Show processing state."""
        self._is_processing = True
        self._status_text.setText(message)
        self._status_icon.setStyleSheet(f"color: {COLORS['accent']}; font-size: 16px;")
        self._progress.show()
        self._cancel_btn.show()
        self._anim_timer.start(300)

    def update_progress(self, current: int, total: int, message: str = "") -> None:
        """Update progress."""
        self._progress.setMaximum(total)
        self._progress.setValue(current)
        if message:
            self._status_text.setText(message)

    def finish_processing(self, success: bool = True, message: str = "") -> None:
        """Show finished state."""
        self._is_processing = False
        self._anim_timer.stop()

        if success:
            self._status_icon.setText("✓")
            self._status_icon.setStyleSheet(f"color: {COLORS['success']}; font-size: 16px;")
            self._status_text.setText(message or "Complete")
        else:
            self._status_icon.setText("✗")
            self._status_icon.setStyleSheet(f"color: {COLORS['error']}; font-size: 16px;")
            self._status_text.setText(message or "Failed")

        self._progress.hide()
        self._cancel_btn.hide()

    def reset(self) -> None:
        """Reset to ready state."""
        self._is_processing = False
        self._anim_timer.stop()
        self._status_icon.setText("●")
        self._status_icon.setStyleSheet(f"color: {COLORS['text_muted']}; font-size: 16px;")
        self._status_text.setText("Ready")
        self._progress.hide()
        self._cancel_btn.hide()

    @property
    def is_processing(self) -> bool:
        """Check if currently processing."""
        return self._is_processing
