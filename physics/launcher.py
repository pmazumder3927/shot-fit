"""Launcher model for single-flywheel + hood ball launchers.

This module provides:
- LauncherParams: Physical parameters of the launcher
- InitialState: Ball state at launch (position, velocity, spin)
- LauncherModel: Predict launch state from flywheel settings, or inverse
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
from scipy.optimize import minimize_scalar, minimize

from physics.aerodynamics import AeroParams, AeroSimulator


@dataclass
class LauncherParams:
    """Physical parameters of a single-flywheel launcher.

    Flywheel Properties:
        flywheel_diameter_m: Diameter of the flywheel (m)
        flywheel_mass_kg: Mass of flywheel (for inertia calculations)

    Transfer Efficiencies (fitted from data):
        velocity_efficiency: eta - ratio of ball exit velocity to flywheel surface velocity
                            at reference RPM (4000). Typical range: 0.7 - 0.9
        velocity_efficiency_slope: How eta changes per 1000 RPM above reference.
                            Negative values mean higher RPM = more slip.
                            Typical range: -0.05 to 0 (0 = constant efficiency)
        spin_transfer: k_spin - fraction of velocity differential converted to spin
                      Typical range: 0.2 - 0.5

    Hood Geometry:
        hood_contact_angle_deg: Angle of ball-hood contact arc
        exit_height_m: Height of exit point above ground

    Systematic Corrections (fitted):
        pitch_offset_deg: Systematic offset in pitch angle
        azimuth_offset_deg: Systematic offset in azimuth angle
    """

    # Flywheel properties
    flywheel_diameter_m: float = 0.1016  # 4 inches, typical for FRC
    flywheel_mass_kg: float = 0.5  # Approximate

    # Transfer efficiencies (to be calibrated)
    velocity_efficiency: float = 0.8  # eta at reference RPM (4000)
    velocity_efficiency_slope: float = 0.0  # d(eta)/d(RPM/1000), typically negative
    spin_transfer: float = 0.35  # k_spin

    # Reference RPM for efficiency (eta is defined at this RPM)
    reference_rpm: float = 4000.0

    # Hood geometry
    hood_contact_angle_deg: float = 90.0  # Degrees of contact
    exit_height_m: float = 0.5  # Height above ground

    # Systematic corrections
    pitch_offset_deg: float = 0.0
    azimuth_offset_deg: float = 0.0

    @property
    def flywheel_radius_m(self) -> float:
        """Flywheel radius in meters."""
        return self.flywheel_diameter_m / 2

    def surface_velocity(self, rpm: float) -> float:
        """Calculate flywheel surface velocity.

        Args:
            rpm: Flywheel rotation speed in RPM

        Returns:
            Surface velocity in m/s
        """
        return np.pi * self.flywheel_diameter_m * rpm / 60

    def get_efficiency(self, rpm: float) -> float:
        """Get velocity efficiency at a given RPM.

        Efficiency varies with RPM because higher flywheel speeds cause more slip:
            eta(RPM) = eta_ref + slope * (RPM - RPM_ref) / 1000

        Args:
            rpm: Flywheel rotation speed in RPM

        Returns:
            Velocity efficiency (typically 0.6-0.9)
        """
        delta_rpm = (rpm - self.reference_rpm) / 1000.0
        eta = self.velocity_efficiency + self.velocity_efficiency_slope * delta_rpm
        # Clamp to physical bounds
        return np.clip(eta, 0.3, 1.0)


def _default_position():
    return np.array([0.0, 0.0, 0.0])


def _default_velocity():
    return np.array([0.0, 0.0, 0.0])


def _default_spin():
    return np.array([0.0, 0.0, 0.0])


@dataclass
class InitialState:
    """Ball state at the moment of launch.

    All quantities are in world coordinates with:
    - X: forward (direction of launch at azimuth=0)
    - Y: left
    - Z: up
    """

    position: np.ndarray = field(default_factory=_default_position)
    velocity: np.ndarray = field(default_factory=_default_velocity)
    spin: np.ndarray = field(default_factory=_default_spin)  # rad/s

    @property
    def speed(self) -> float:
        """Launch speed magnitude (m/s)."""
        return float(np.linalg.norm(self.velocity))

    @property
    def pitch_deg(self) -> float:
        """Launch pitch angle above horizontal (degrees)."""
        v = self.velocity
        horizontal = np.sqrt(v[0] ** 2 + v[1] ** 2)
        return float(np.degrees(np.arctan2(v[2], horizontal)))

    @property
    def azimuth_deg(self) -> float:
        """Launch azimuth angle from X axis (degrees)."""
        return float(np.degrees(np.arctan2(self.velocity[1], self.velocity[0])))

    @property
    def spin_rpm(self) -> float:
        """Spin rate magnitude in RPM."""
        omega = np.linalg.norm(self.spin)
        return float(omega * 60 / (2 * np.pi))


class LauncherModel:
    """Model for predicting ball launch state from flywheel settings.

    Single-Flywheel Physics:
    - Flywheel surface velocity: v_surface = pi * diameter * RPM / 60
    - Ball exit velocity: v_ball = eta * v_surface (eta = efficiency ~0.7-0.9)
    - Speed differential creates backspin: omega = k_spin * (v_surface - v_ball) / r_ball
    - Backspin axis: horizontal, perpendicular to flight direction
    - Magnus force from backspin creates lift (extends range)
    """

    def __init__(
        self,
        launcher_params: LauncherParams,
        ball_diameter_m: float = 0.14986,
        ball_mass_kg: float = 0.21,
    ):
        """Initialize the launcher model.

        Args:
            launcher_params: Physical parameters of the launcher
            ball_diameter_m: Ball diameter (m)
            ball_mass_kg: Ball mass (kg)
        """
        self.params = launcher_params
        self.ball_radius_m = ball_diameter_m / 2
        self.ball_mass_kg = ball_mass_kg

    def predict(
        self,
        flywheel_rpm: float,
        pitch_deg: float,
        azimuth_deg: float = 0.0,
        launch_position: Optional[np.ndarray] = None,
    ) -> InitialState:
        """Predict ball initial state from launcher settings.

        Args:
            flywheel_rpm: Flywheel rotation speed (RPM)
            pitch_deg: Hood pitch angle above horizontal (degrees)
            azimuth_deg: Azimuth angle from X axis (degrees)
            launch_position: Optional launch position, defaults to [0, 0, exit_height]

        Returns:
            InitialState with predicted position, velocity, and spin
        """
        # Apply systematic corrections
        pitch_corrected = pitch_deg + self.params.pitch_offset_deg
        azimuth_corrected = azimuth_deg + self.params.azimuth_offset_deg

        # Convert angles to radians
        pitch_rad = np.radians(pitch_corrected)
        azimuth_rad = np.radians(azimuth_corrected)

        # Calculate velocities (using RPM-dependent efficiency)
        surface_vel = self.params.surface_velocity(flywheel_rpm)
        eta = self.params.get_efficiency(flywheel_rpm)
        ball_speed = eta * surface_vel

        # Velocity vector in world coordinates
        cos_pitch = np.cos(pitch_rad)
        sin_pitch = np.sin(pitch_rad)
        cos_az = np.cos(azimuth_rad)
        sin_az = np.sin(azimuth_rad)

        velocity = np.array([
            ball_speed * cos_pitch * cos_az,  # X
            ball_speed * cos_pitch * sin_az,  # Y
            ball_speed * sin_pitch,  # Z
        ])

        # Calculate backspin
        # Velocity differential creates spin
        vel_diff = surface_vel - ball_speed
        omega_magnitude = self.params.spin_transfer * vel_diff / self.ball_radius_m

        # Spin axis: horizontal, perpendicular to velocity direction
        # For backspin that creates lift, axis points left when looking from behind
        # This is -Y when azimuth=0, rotated by azimuth
        spin_axis = np.array([
            -sin_az,  # X component
            cos_az,  # Y component
            0.0,  # Z (horizontal spin axis)
        ])

        # Backspin is negative rotation about this axis
        # (ball top moving backward relative to flight)
        spin = -omega_magnitude * spin_axis

        # Position
        if launch_position is None:
            launch_position = np.array([0.0, 0.0, self.params.exit_height_m])
        else:
            launch_position = np.asarray(launch_position).flatten()

        return InitialState(
            position=launch_position,
            velocity=velocity,
            spin=spin,
        )

    def inverse(
        self,
        target_position: np.ndarray,
        aero_params: AeroParams,
        azimuth_deg: float = 0.0,
        rpm_bounds: Tuple[float, float] = (1000, 6000),
        pitch_bounds: Tuple[float, float] = (15, 75),
    ) -> Optional[Tuple[float, float, float]]:
        """Find launcher settings to hit a target position.

        Uses optimization to find (rpm, pitch) that lands the ball closest
        to the target position.

        Args:
            target_position: Target position in world coordinates (x, y, z)
            aero_params: Aerodynamic parameters for simulation
            azimuth_deg: Fixed azimuth angle (degrees)
            rpm_bounds: (min, max) RPM to consider
            pitch_bounds: (min, max) pitch angle (degrees)

        Returns:
            (rpm, pitch_deg, landing_error_m) if solution found, None otherwise
        """
        target = np.asarray(target_position).flatten()
        simulator = AeroSimulator(aero_params)

        def objective(x):
            rpm, pitch = x

            # Get launch state
            state = self.predict(rpm, pitch, azimuth_deg)

            # Simulate trajectory
            try:
                times, positions = simulator.simulate(
                    state.position,
                    state.velocity,
                    state.spin,
                    t_span=(0, 5.0),  # 5 second max flight
                    max_step=0.01,
                )
            except RuntimeError:
                return 1e6

            # Find landing point (where z crosses target z)
            target_z = target[2]
            below_target = positions[:, 2] < target_z

            if not np.any(below_target):
                # Never reaches target height
                return 1e6

            # Find first crossing (after apex)
            apex_idx = np.argmax(positions[:, 2])
            post_apex = below_target.copy()
            post_apex[:apex_idx] = False

            if not np.any(post_apex):
                return 1e6

            cross_idx = np.argmax(post_apex)

            # Interpolate landing position
            if cross_idx > 0:
                z1, z2 = positions[cross_idx - 1, 2], positions[cross_idx, 2]
                if abs(z2 - z1) > 1e-6:
                    alpha = (target_z - z1) / (z2 - z1)
                    alpha = np.clip(alpha, 0, 1)
                    landing = positions[cross_idx - 1] * (1 - alpha) + positions[cross_idx] * alpha
                else:
                    landing = positions[cross_idx]
            else:
                landing = positions[cross_idx]

            # Distance to target (XY only, since we matched Z)
            error = np.sqrt((landing[0] - target[0]) ** 2 + (landing[1] - target[1]) ** 2)
            return error

        # Grid search for initial guess
        best_x = None
        best_error = float("inf")

        for rpm in np.linspace(rpm_bounds[0], rpm_bounds[1], 10):
            for pitch in np.linspace(pitch_bounds[0], pitch_bounds[1], 10):
                error = objective([rpm, pitch])
                if error < best_error:
                    best_error = error
                    best_x = [rpm, pitch]

        if best_x is None:
            return None

        # Refine with optimization
        result = minimize(
            objective,
            best_x,
            method="L-BFGS-B",
            bounds=[rpm_bounds, pitch_bounds],
        )

        if result.success:
            return (result.x[0], result.x[1], result.fun)
        else:
            return (best_x[0], best_x[1], best_error)

    def estimate_from_trajectory(
        self,
        initial_velocity: np.ndarray,
        spin_rpm: float,
    ) -> Tuple[float, float, float]:
        """Estimate launcher settings from observed launch state.

        Inverse of predict(): given observed velocity and spin,
        estimate what RPM and pitch produced it.

        Args:
            initial_velocity: Observed launch velocity vector (m/s)
            spin_rpm: Observed spin rate (RPM)

        Returns:
            (estimated_rpm, estimated_pitch_deg, estimated_azimuth_deg)
        """
        v = np.asarray(initial_velocity).flatten()
        ball_speed = np.linalg.norm(v)

        # Estimate pitch and azimuth from velocity direction
        horizontal = np.sqrt(v[0] ** 2 + v[1] ** 2)
        pitch = np.degrees(np.arctan2(v[2], horizontal)) - self.params.pitch_offset_deg
        azimuth = np.degrees(np.arctan2(v[1], v[0])) - self.params.azimuth_offset_deg

        # Estimate RPM from ball speed
        # ball_speed = eta * v_surface = eta * pi * D * RPM / 60
        surface_vel = ball_speed / self.params.velocity_efficiency
        rpm = surface_vel * 60 / (np.pi * self.params.flywheel_diameter_m)

        return (rpm, pitch, azimuth)
