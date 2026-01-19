"""3D parabolic trajectory fitting using least squares."""

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
from scipy.optimize import curve_fit

from config import PhysicsConfig, DEFAULT_CONFIG


def _default_gravity_direction():
    return np.array([0.0, 0.0, -1.0])


@dataclass
class FittedTrajectory:
    """Result of parabola fitting."""

    # Initial conditions
    initial_position: np.ndarray  # (X0, Y0, Z0) in meters
    initial_velocity: np.ndarray  # (Vx0, Vy0, Vz0) in m/s

    # Gravity (positive downward)
    gravity: float  # m/s²

    # Fit quality metrics
    r_squared: float  # Coefficient of determination
    residual_rms: float  # Root mean square of residuals in meters
    residuals: np.ndarray  # Per-point residuals

    # Fit metadata
    num_points: int
    time_range: Tuple[float, float]  # (t_min, t_max)

    # Gravity direction (unit vector pointing in direction of gravity)
    # Default is [0, 0, -1] (down in standard coordinates)
    gravity_direction: np.ndarray = field(default_factory=_default_gravity_direction)

    def position_at_time(self, t: float) -> np.ndarray:
        """Get position at a given time.

        Args:
            t: Time in seconds (relative to t=0 of fit)

        Returns:
            3D position (X, Y, Z)
        """
        x = self.initial_position[0] + self.initial_velocity[0] * t
        y = self.initial_position[1] + self.initial_velocity[1] * t
        z = (
            self.initial_position[2]
            + self.initial_velocity[2] * t
            - 0.5 * self.gravity * t * t
        )
        return np.array([x, y, z])

    def velocity_at_time(self, t: float) -> np.ndarray:
        """Get velocity at a given time.

        Args:
            t: Time in seconds

        Returns:
            3D velocity (Vx, Vy, Vz)
        """
        vx = self.initial_velocity[0]
        vy = self.initial_velocity[1]
        vz = self.initial_velocity[2] - self.gravity * t
        return np.array([vx, vy, vz])

    def positions_at_times(self, times: np.ndarray) -> np.ndarray:
        """Get positions at multiple times.

        Args:
            times: Array of time values

        Returns:
            Nx3 array of positions
        """
        return np.array([self.position_at_time(t) for t in times])


class ParabolaFitter:
    """Fit 3D ballistic trajectory to observed positions."""

    def __init__(self, config: PhysicsConfig = DEFAULT_CONFIG.physics):
        """Initialize the fitter.

        Args:
            config: Physics configuration
        """
        self.config = config

    def fit(
        self,
        times: np.ndarray,
        positions: np.ndarray,
        weights: Optional[np.ndarray] = None,
        fix_gravity: Optional[bool] = None,
    ) -> Optional[FittedTrajectory]:
        """Fit a 3D parabolic trajectory to observed positions.

        The ballistic model is:
            X(t) = X₀ + Vx₀·t
            Y(t) = Y₀ + Vy₀·t
            Z(t) = Z₀ + Vz₀·t - ½g·t²

        Args:
            times: Array of timestamps (seconds)
            positions: Nx3 array of 3D positions (meters)
            weights: Optional weights for each point
            fix_gravity: Whether to fix gravity at 9.81 m/s² (default from config)

        Returns:
            FittedTrajectory if successful, None if fitting failed
        """
        times = np.array(times).flatten()
        positions = np.array(positions).reshape(-1, 3)

        if len(times) < self.config.min_points_for_fit:
            return None

        if len(times) != len(positions):
            raise ValueError("Times and positions must have same length")

        if fix_gravity is None:
            fix_gravity = self.config.fix_gravity

        # Normalize times to start at 0
        t0 = times[0]
        times_norm = times - t0

        # Separate coordinates
        x = positions[:, 0]
        y = positions[:, 1]
        z = positions[:, 2]

        # Fit X and Y (linear)
        x_params = self._fit_linear(times_norm, x, weights)
        y_params = self._fit_linear(times_norm, y, weights)

        # Fit Z (parabolic)
        if fix_gravity:
            z_params = self._fit_parabola_fixed_g(
                times_norm, z, self.config.gravity, weights
            )
            gravity = self.config.gravity
        else:
            z_params, gravity = self._fit_parabola(times_norm, z, weights)

        if x_params is None or y_params is None or z_params is None:
            return None

        # Extract parameters
        x0, vx0 = x_params
        y0, vy0 = y_params
        z0, vz0 = z_params

        initial_position = np.array([x0, y0, z0])
        initial_velocity = np.array([vx0, vy0, vz0])

        # Compute residuals
        fitted_positions = self._predict_positions(
            times_norm, initial_position, initial_velocity, gravity
        )
        residuals = np.linalg.norm(positions - fitted_positions, axis=1)

        # Compute metrics
        residual_rms = np.sqrt(np.mean(residuals**2))
        r_squared = self._compute_r_squared(positions, fitted_positions)

        return FittedTrajectory(
            initial_position=initial_position,
            initial_velocity=initial_velocity,
            gravity=gravity,
            r_squared=r_squared,
            residual_rms=residual_rms,
            residuals=residuals,
            num_points=len(times),
            time_range=(float(times_norm[0]), float(times_norm[-1])),
        )

    def fit_with_outlier_rejection(
        self,
        times: np.ndarray,
        positions: np.ndarray,
        weights: Optional[np.ndarray] = None,
        max_iterations: int = 5,
    ) -> Optional[FittedTrajectory]:
        """Fit trajectory with iterative outlier rejection.

        Args:
            times: Array of timestamps
            positions: Nx3 array of positions
            weights: Optional weights
            max_iterations: Maximum rejection iterations

        Returns:
            FittedTrajectory after outlier rejection
        """
        times = np.array(times).flatten()
        positions = np.array(positions).reshape(-1, 3)

        if weights is not None:
            weights = np.array(weights).flatten()

        mask = np.ones(len(times), dtype=bool)

        for _ in range(max_iterations):
            # Fit with current points
            result = self.fit(
                times[mask],
                positions[mask],
                weights[mask] if weights is not None else None,
            )

            if result is None:
                return None

            # Compute residuals for all points
            t_norm = times - times[0]
            fitted = self._predict_positions(
                t_norm,
                result.initial_position,
                result.initial_velocity,
                result.gravity,
            )
            all_residuals = np.linalg.norm(positions - fitted, axis=1)

            # Mark outliers
            new_mask = all_residuals < self.config.max_residual_m
            new_mask |= ~mask  # Keep previously rejected points rejected

            # Check for convergence
            if np.array_equal(new_mask, mask):
                break

            mask = new_mask

            # Ensure minimum points
            if np.sum(mask) < self.config.min_points_for_fit:
                break

        return result

    def _fit_linear(
        self,
        t: np.ndarray,
        y: np.ndarray,
        weights: Optional[np.ndarray] = None,
    ) -> Optional[Tuple[float, float]]:
        """Fit linear model: y = y0 + v*t.

        Returns:
            (y0, v) or None if failed
        """
        try:
            # Build design matrix [1, t]
            A = np.column_stack([np.ones_like(t), t])

            if weights is not None:
                W = np.diag(weights)
                A = W @ A
                y = W @ y

            # Solve least squares
            params, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
            return float(params[0]), float(params[1])

        except np.linalg.LinAlgError:
            return None

    def _fit_parabola(
        self,
        t: np.ndarray,
        z: np.ndarray,
        weights: Optional[np.ndarray] = None,
    ) -> Optional[Tuple[Tuple[float, float], float]]:
        """Fit parabolic model: z = z0 + vz*t - 0.5*g*t².

        Returns:
            ((z0, vz), g) or None if failed
        """
        try:
            # Build design matrix [1, t, -0.5*t²]
            A = np.column_stack([np.ones_like(t), t, -0.5 * t**2])

            if weights is not None:
                W = np.diag(weights)
                A = W @ A
                z = W @ z

            # Solve least squares
            params, _, _, _ = np.linalg.lstsq(A, z, rcond=None)
            z0, vz, g = params

            # Ensure gravity is positive (downward)
            g = abs(g)

            return (float(z0), float(vz)), float(g)

        except np.linalg.LinAlgError:
            return None

    def _fit_parabola_fixed_g(
        self,
        t: np.ndarray,
        z: np.ndarray,
        g: float,
        weights: Optional[np.ndarray] = None,
    ) -> Optional[Tuple[float, float]]:
        """Fit parabolic model with fixed gravity.

        Returns:
            (z0, vz) or None if failed
        """
        try:
            # Remove gravity term from observations
            z_adjusted = z + 0.5 * g * t**2

            # Now fit linear: z_adjusted = z0 + vz*t
            return self._fit_linear(t, z_adjusted, weights)

        except Exception:
            return None

    def _predict_positions(
        self,
        times: np.ndarray,
        initial_position: np.ndarray,
        initial_velocity: np.ndarray,
        gravity: float,
    ) -> np.ndarray:
        """Predict positions at given times."""
        n = len(times)
        positions = np.zeros((n, 3))

        for i, t in enumerate(times):
            positions[i, 0] = initial_position[0] + initial_velocity[0] * t
            positions[i, 1] = initial_position[1] + initial_velocity[1] * t
            positions[i, 2] = (
                initial_position[2]
                + initial_velocity[2] * t
                - 0.5 * gravity * t * t
            )

        return positions

    def _compute_r_squared(
        self,
        observed: np.ndarray,
        predicted: np.ndarray,
    ) -> float:
        """Compute coefficient of determination (R²)."""
        ss_res = np.sum((observed - predicted) ** 2)
        ss_tot = np.sum((observed - np.mean(observed, axis=0)) ** 2)

        if ss_tot == 0:
            return 1.0 if ss_res == 0 else 0.0

        return 1.0 - ss_res / ss_tot

    def detect_gravity_direction(
        self,
        times: np.ndarray,
        positions: np.ndarray,
        weights: Optional[np.ndarray] = None,
    ) -> Optional[Tuple[np.ndarray, float]]:
        """Detect the gravity direction from trajectory data.

        Fits a general 3D parabola: p(t) = p0 + v0*t + 0.5*a*t^2
        where a is the acceleration (gravity) vector.

        Args:
            times: Array of timestamps
            positions: Nx3 array of positions
            weights: Optional weights

        Returns:
            (gravity_direction, gravity_magnitude) or None if failed
            gravity_direction is a unit vector pointing "down"
        """
        times = np.array(times).flatten()
        positions = np.array(positions).reshape(-1, 3)

        if len(times) < 4:  # Need at least 4 points for 3D parabola
            return None

        # Normalize times
        t0 = times[0]
        t_norm = times - t0

        try:
            # Fit each axis with quadratic: coord = c0 + c1*t + c2*t^2
            # where c2 = 0.5 * acceleration
            accelerations = []

            for axis in range(3):
                coord = positions[:, axis]

                # Build design matrix [1, t, t^2]
                A = np.column_stack([np.ones_like(t_norm), t_norm, t_norm**2])

                if weights is not None:
                    W = np.diag(weights)
                    A = W @ A
                    coord = W @ coord

                params, _, _, _ = np.linalg.lstsq(A, coord, rcond=None)
                # params[2] is coefficient of t^2, so acceleration = 2 * params[2]
                accelerations.append(2 * params[2])

            accel = np.array(accelerations)
            magnitude = np.linalg.norm(accel)

            if magnitude < 0.1:  # Too small to be meaningful
                return None

            # Gravity direction is the direction of acceleration (pointing down)
            direction = accel / magnitude

            return direction, magnitude

        except np.linalg.LinAlgError:
            return None

    def fit_with_gravity_alignment(
        self,
        times: np.ndarray,
        positions: np.ndarray,
        weights: Optional[np.ndarray] = None,
        max_iterations: int = 5,
    ) -> Optional[Tuple[FittedTrajectory, np.ndarray, np.ndarray]]:
        """Fit trajectory with automatic gravity direction detection and alignment.

        This method:
        1. Detects the gravity direction from the trajectory
        2. Rotates positions so gravity points down (-Z)
        3. Fits the standard trajectory model
        4. Returns the fitted trajectory plus rotation info

        Args:
            times: Array of timestamps
            positions: Nx3 array of positions
            weights: Optional weights
            max_iterations: Max outlier rejection iterations

        Returns:
            (fitted_trajectory, rotated_positions, rotation_matrix) or None
            - rotated_positions: positions rotated so gravity is -Z
            - rotation_matrix: 3x3 matrix that was applied
        """
        times = np.array(times).flatten()
        positions = np.array(positions).reshape(-1, 3)

        # Detect gravity direction
        result = self.detect_gravity_direction(times, positions, weights)
        if result is None:
            # Fall back to standard fitting
            traj = self.fit_with_outlier_rejection(times, positions, weights, max_iterations)
            if traj is None:
                return None
            return traj, positions.copy(), np.eye(3)

        detected_gravity_dir, gravity_magnitude = result

        # Compute rotation to align detected gravity with -Z (down)
        target_down = np.array([0.0, 0.0, -1.0])
        rotation_matrix = self._rotation_matrix_from_vectors(detected_gravity_dir, target_down)

        # Rotate all positions
        rotated_positions = (rotation_matrix @ positions.T).T

        # Fit using the rotated positions
        trajectory = self.fit_with_outlier_rejection(
            times, rotated_positions, weights, max_iterations
        )

        if trajectory is None:
            return None

        # Store the detected gravity direction in the trajectory
        trajectory.gravity_direction = detected_gravity_dir

        return trajectory, rotated_positions, rotation_matrix

    def _rotation_matrix_from_vectors(
        self,
        vec_from: np.ndarray,
        vec_to: np.ndarray,
    ) -> np.ndarray:
        """Compute rotation matrix that rotates vec_from to vec_to.

        Uses Rodrigues' rotation formula.

        Args:
            vec_from: Source vector (will be normalized)
            vec_to: Target vector (will be normalized)

        Returns:
            3x3 rotation matrix
        """
        a = vec_from / np.linalg.norm(vec_from)
        b = vec_to / np.linalg.norm(vec_to)

        # Check if vectors are parallel
        dot = np.dot(a, b)
        if dot > 0.9999:
            return np.eye(3)
        if dot < -0.9999:
            # Vectors are opposite - rotate 180 degrees around any perpendicular axis
            # Find a perpendicular vector
            if abs(a[0]) < 0.9:
                perp = np.cross(a, np.array([1, 0, 0]))
            else:
                perp = np.cross(a, np.array([0, 1, 0]))
            perp = perp / np.linalg.norm(perp)
            # 180 degree rotation around perp
            return 2 * np.outer(perp, perp) - np.eye(3)

        # Rodrigues' formula
        v = np.cross(a, b)
        s = np.linalg.norm(v)
        c = dot

        vx = np.array([
            [0, -v[2], v[1]],
            [v[2], 0, -v[0]],
            [-v[1], v[0], 0]
        ])

        R = np.eye(3) + vx + vx @ vx * ((1 - c) / (s * s))
        return R
