"""JSON export for trajectory data."""

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from physics.parabola import FittedTrajectory
from physics.trajectory import TrajectoryAnalysis
from tracking.tracker import TrackingSession


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles NumPy types."""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        return super().default(obj)


class TrajectoryExporter:
    """Export trajectory data to JSON format."""

    def __init__(self, indent: int = 2):
        """Initialize the exporter.

        Args:
            indent: JSON indentation level
        """
        self.indent = indent

    def export(
        self,
        output_path: str | Path,
        session: TrackingSession,
        fitted_trajectory: Optional[FittedTrajectory] = None,
        analysis: Optional[TrajectoryAnalysis] = None,
        ball_diameter_m: float = 0.14986,
        tag_size_m: float = 0.1651,
        slowmo_factor: float = 1.0,
    ) -> None:
        """Export trajectory data to JSON file.

        Args:
            output_path: Path to output JSON file
            session: Tracking session with raw detections
            fitted_trajectory: Optional fitted trajectory
            analysis: Optional trajectory analysis
            ball_diameter_m: Ball diameter in meters
            tag_size_m: AprilTag size in meters
            slowmo_factor: Slow-motion factor (recording FPS / playback FPS)
        """
        data = self._build_export_data(
            session=session,
            fitted_trajectory=fitted_trajectory,
            analysis=analysis,
            ball_diameter_m=ball_diameter_m,
            tag_size_m=tag_size_m,
            slowmo_factor=slowmo_factor,
        )

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w") as f:
            json.dump(data, f, indent=self.indent, cls=NumpyEncoder)

    def export_string(
        self,
        session: TrackingSession,
        fitted_trajectory: Optional[FittedTrajectory] = None,
        analysis: Optional[TrajectoryAnalysis] = None,
        ball_diameter_m: float = 0.14986,
        tag_size_m: float = 0.1651,
    ) -> str:
        """Export trajectory data to JSON string.

        Args:
            session: Tracking session with raw detections
            fitted_trajectory: Optional fitted trajectory
            analysis: Optional trajectory analysis
            ball_diameter_m: Ball diameter in meters
            tag_size_m: AprilTag size in meters

        Returns:
            JSON string
        """
        data = self._build_export_data(
            session=session,
            fitted_trajectory=fitted_trajectory,
            analysis=analysis,
            ball_diameter_m=ball_diameter_m,
            tag_size_m=tag_size_m,
        )

        return json.dumps(data, indent=self.indent, cls=NumpyEncoder)

    def _build_export_data(
        self,
        session: TrackingSession,
        fitted_trajectory: Optional[FittedTrajectory],
        analysis: Optional[TrajectoryAnalysis],
        ball_diameter_m: float,
        tag_size_m: float,
        slowmo_factor: float = 1.0,
    ) -> Dict[str, Any]:
        """Build the export data structure."""
        data: Dict[str, Any] = {
            "metadata": self._build_metadata(
                session, ball_diameter_m, tag_size_m, slowmo_factor
            ),
            "raw_detections": self._build_detections(session, slowmo_factor),
        }

        if fitted_trajectory is not None:
            data["fitted_trajectory"] = self._build_fitted_trajectory(
                fitted_trajectory
            )

        if analysis is not None:
            data["derived_quantities"] = self._build_derived_quantities(
                analysis
            )

        return data

    def _build_metadata(
        self,
        session: TrackingSession,
        ball_diameter_m: float,
        tag_size_m: float,
        slowmo_factor: float = 1.0,
    ) -> Dict[str, Any]:
        """Build metadata section."""
        valid_count = len(session.valid_positions)
        total_count = len(session.results)

        metadata = {
            "video_file": session.video_path,
            "fps": session.fps,
            "total_frames": session.total_frames,
            "ball_diameter_m": ball_diameter_m,
            "tag_size_m": tag_size_m,
            "coordinate_system": "apriltag_averaged",
            "valid_detections": valid_count,
            "detection_rate": valid_count / total_count if total_count > 0 else 0,
            "export_timestamp": datetime.now().isoformat(),
        }

        if slowmo_factor != 1.0:
            metadata["slowmo_factor"] = slowmo_factor
            metadata["effective_fps"] = session.fps * slowmo_factor

        return metadata

    def _build_detections(
        self, session: TrackingSession, slowmo_factor: float = 1.0
    ) -> list:
        """Build raw detections array."""
        detections = []

        for result in session.results:
            if result.position_valid and result.position_3d is not None:
                # Apply slow-mo correction: real_time = playback_time / slowmo_factor
                real_time = result.time_s / slowmo_factor
                detections.append(
                    {
                        "frame": result.frame_number,
                        "time_s": round(real_time, 6),
                        "position_m": [
                            round(x, 6) for x in result.position_3d.position
                        ],
                        "confidence": round(result.position_3d.confidence, 4),
                        "depth_m": round(result.position_3d.depth_m, 4),
                        "tags_visible": result.tags_detected,
                    }
                )

        return detections

    def _build_fitted_trajectory(
        self,
        trajectory: FittedTrajectory,
    ) -> Dict[str, Any]:
        """Build fitted trajectory section."""
        return {
            "initial_position_m": [
                round(x, 6) for x in trajectory.initial_position
            ],
            "initial_velocity_mps": [
                round(x, 6) for x in trajectory.initial_velocity
            ],
            "gravity_mps2": round(trajectory.gravity, 4),
            "r_squared": round(trajectory.r_squared, 6),
            "residual_rms_m": round(trajectory.residual_rms, 6),
            "num_points_used": trajectory.num_points,
            "time_range_s": [
                round(trajectory.time_range[0], 6),
                round(trajectory.time_range[1], 6),
            ],
        }

    def _build_derived_quantities(
        self,
        analysis: TrajectoryAnalysis,
    ) -> Dict[str, Any]:
        """Build derived quantities section."""
        quantities: Dict[str, Any] = {
            "launch_speed_mps": round(analysis.launch_speed_mps, 4),
            "launch_angle_deg": round(analysis.launch_angle_deg, 2),
            "launch_azimuth_deg": round(analysis.launch_azimuth_deg, 2),
            "apex_position_m": [round(x, 4) for x in analysis.apex_position_m],
            "apex_time_s": round(analysis.apex_time_s, 4),
            "apex_velocity_mps": round(analysis.apex_velocity_mps, 4),
        }

        if analysis.flight_time_s is not None:
            quantities["flight_time_s"] = round(analysis.flight_time_s, 4)

        if analysis.landing_position_m is not None:
            quantities["landing_position_m"] = [
                round(x, 4) for x in analysis.landing_position_m
            ]

        if analysis.horizontal_range_m is not None:
            quantities["horizontal_range_m"] = round(
                analysis.horizontal_range_m, 4
            )

        if analysis.impact_speed_mps is not None:
            quantities["impact_speed_mps"] = round(analysis.impact_speed_mps, 4)

        return quantities


def load_trajectory_json(filepath: str | Path) -> Dict[str, Any]:
    """Load trajectory data from JSON file.

    Args:
        filepath: Path to JSON file

    Returns:
        Dictionary with trajectory data
    """
    filepath = Path(filepath)
    with open(filepath, "r") as f:
        return json.load(f)
