"""Trajectory analysis and derived quantities."""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from physics.parabola import FittedTrajectory


@dataclass
class TrajectoryAnalysis:
    """Derived quantities from fitted trajectory."""

    # Launch parameters
    launch_speed_mps: float  # Initial speed magnitude
    launch_angle_deg: float  # Angle above horizontal (XY plane)
    launch_azimuth_deg: float  # Angle in XY plane from X axis

    # Apex (highest point)
    apex_position_m: np.ndarray  # (X, Y, Z) at apex
    apex_time_s: float  # Time to reach apex

    # Flight characteristics
    flight_time_s: Optional[float]  # Total flight time (if landing detected)
    landing_position_m: Optional[np.ndarray]  # Landing position (if computed)
    horizontal_range_m: Optional[float]  # Horizontal distance traveled

    # Velocity at key points
    apex_velocity_mps: float  # Horizontal speed at apex
    impact_speed_mps: Optional[float]  # Speed at landing


class TrajectoryAnalyzer:
    """Analyze fitted trajectories to extract derived quantities."""

    def __init__(self, landing_height_m: float = 0.0):
        """Initialize the analyzer.

        Args:
            landing_height_m: Z coordinate of landing plane (default: Z=0)
        """
        self.landing_height_m = landing_height_m

    def analyze(self, trajectory: FittedTrajectory) -> TrajectoryAnalysis:
        """Analyze a fitted trajectory.

        Args:
            trajectory: Fitted ballistic trajectory

        Returns:
            TrajectoryAnalysis with derived quantities
        """
        v0 = trajectory.initial_velocity
        p0 = trajectory.initial_position
        g = trajectory.gravity

        # Launch speed
        launch_speed = np.linalg.norm(v0)

        # Launch angle (above horizontal XY plane)
        horizontal_speed = np.sqrt(v0[0] ** 2 + v0[1] ** 2)
        launch_angle = np.degrees(np.arctan2(v0[2], horizontal_speed))

        # Launch azimuth (angle in XY plane from X axis)
        launch_azimuth = np.degrees(np.arctan2(v0[1], v0[0]))

        # Apex calculations
        # At apex, Vz = 0: Vz0 - g*t = 0 => t_apex = Vz0/g
        if g > 0 and v0[2] > 0:
            apex_time = v0[2] / g
        else:
            apex_time = 0.0

        apex_position = trajectory.position_at_time(apex_time)
        apex_velocity = trajectory.velocity_at_time(apex_time)
        apex_speed = np.linalg.norm(apex_velocity)

        # Landing calculations (when Z = landing_height)
        flight_time, landing_position, impact_speed = self._compute_landing(
            trajectory, self.landing_height_m
        )

        # Horizontal range
        if landing_position is not None:
            horizontal_range = np.sqrt(
                (landing_position[0] - p0[0]) ** 2
                + (landing_position[1] - p0[1]) ** 2
            )
        else:
            horizontal_range = None

        return TrajectoryAnalysis(
            launch_speed_mps=launch_speed,
            launch_angle_deg=launch_angle,
            launch_azimuth_deg=launch_azimuth,
            apex_position_m=apex_position,
            apex_time_s=apex_time,
            flight_time_s=flight_time,
            landing_position_m=landing_position,
            horizontal_range_m=horizontal_range,
            apex_velocity_mps=apex_speed,
            impact_speed_mps=impact_speed,
        )

    def _compute_landing(
        self,
        trajectory: FittedTrajectory,
        landing_z: float,
    ) -> tuple[Optional[float], Optional[np.ndarray], Optional[float]]:
        """Compute landing time and position.

        Solves: Z0 + Vz0*t - 0.5*g*t² = landing_z

        Returns:
            (landing_time, landing_position, impact_speed) or (None, None, None)
        """
        z0 = trajectory.initial_position[2]
        vz0 = trajectory.initial_velocity[2]
        g = trajectory.gravity

        # Quadratic: -0.5*g*t² + vz0*t + (z0 - landing_z) = 0
        # => 0.5*g*t² - vz0*t - (z0 - landing_z) = 0
        a = 0.5 * g
        b = -vz0
        c = -(z0 - landing_z)

        discriminant = b * b - 4 * a * c

        if discriminant < 0:
            # No real solution - ball doesn't reach landing height
            return None, None, None

        sqrt_disc = np.sqrt(discriminant)
        t1 = (-b - sqrt_disc) / (2 * a)
        t2 = (-b + sqrt_disc) / (2 * a)

        # Take the positive time (future landing)
        # If both are positive, take the larger one (ball goes up then down)
        if t1 > 0 and t2 > 0:
            landing_time = max(t1, t2)
        elif t2 > 0:
            landing_time = t2
        elif t1 > 0:
            landing_time = t1
        else:
            # Both negative - landing was in the past
            return None, None, None

        landing_position = trajectory.position_at_time(landing_time)
        landing_velocity = trajectory.velocity_at_time(landing_time)
        impact_speed = np.linalg.norm(landing_velocity)

        return landing_time, landing_position, impact_speed

    def compute_trajectory_deviation(
        self,
        trajectory: FittedTrajectory,
        times: np.ndarray,
        observed_positions: np.ndarray,
    ) -> dict:
        """Compute deviation metrics between observed and fitted trajectory.

        Can be used to estimate spin effects or other non-ballistic forces.

        Args:
            trajectory: Fitted trajectory
            times: Observation times
            observed_positions: Observed 3D positions

        Returns:
            Dictionary with deviation statistics
        """
        times = np.array(times).flatten()
        observed_positions = np.array(observed_positions).reshape(-1, 3)

        # Normalize times
        t0 = times[0]
        times_norm = times - t0

        # Get predicted positions
        predicted_positions = trajectory.positions_at_times(times_norm)

        # Compute residuals
        residuals = observed_positions - predicted_positions

        # Analyze residuals
        mean_residual = np.mean(residuals, axis=0)
        std_residual = np.std(residuals, axis=0)
        max_residual = np.max(np.abs(residuals), axis=0)

        # Check for systematic deviation (could indicate spin)
        # Compute correlation of residuals with time
        lateral_residual = np.sqrt(residuals[:, 0] ** 2 + residuals[:, 1] ** 2)
        time_correlation = np.corrcoef(times_norm, lateral_residual)[0, 1]

        return {
            "mean_residual_m": mean_residual,
            "std_residual_m": std_residual,
            "max_residual_m": max_residual,
            "lateral_time_correlation": time_correlation,
            "systematic_drift_detected": abs(time_correlation) > 0.7,
        }

    def extrapolate_trajectory(
        self,
        trajectory: FittedTrajectory,
        time_step_s: float = 0.01,
        max_time_s: float = 10.0,
        min_z: Optional[float] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Generate extrapolated trajectory points.

        Args:
            trajectory: Fitted trajectory
            time_step_s: Time step between points
            max_time_s: Maximum extrapolation time
            min_z: Stop when Z drops below this (default: landing_height)

        Returns:
            (times, positions) arrays
        """
        if min_z is None:
            min_z = self.landing_height_m

        times = []
        positions = []

        t = 0.0
        while t <= max_time_s:
            pos = trajectory.position_at_time(t)

            times.append(t)
            positions.append(pos)

            # Stop if below minimum Z
            if pos[2] < min_z:
                break

            t += time_step_s

        return np.array(times), np.array(positions)
