"""Aerodynamic trajectory simulation with drag and Magnus effects.

This module provides:
- AeroParams: Aerodynamic parameters (Cd, Cm, ball geometry)
- AeroSimulator: ODE-based trajectory simulation
- AeroFitter: Fit aerodynamic parameters from observed trajectories
- AeroFittedTrajectory: Result of aerodynamic fitting
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple, Callable

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

from config import PhysicsConfig, DEFAULT_CONFIG


def _default_ball_params():
    """Default ball parameters for FRC game piece."""
    return {
        "diameter_m": 0.14986,  # 5.9 inches
        "mass_kg": 0.21,  # ~0.46 lbs
    }


@dataclass
class AeroParams:
    """Aerodynamic parameters for trajectory simulation.

    Physical Constants:
        rho: Air density (kg/m^3)
        gravity: Gravitational acceleration (m/s^2)

    Ball Properties:
        diameter_m: Ball diameter (m)
        mass_kg: Ball mass (kg)

    Aerodynamic Coefficients (fitted):
        drag_coefficient: Cd - drag coefficient (typically 0.3-0.6 for spheres)
        magnus_coefficient: Cm - Magnus lift coefficient (typically 0.1-0.5)

    Derived (computed from diameter):
        cross_section_area: pi * r^2
        volume: 4/3 * pi * r^3
    """

    # Physical constants
    rho: float = 1.225  # Air density at sea level (kg/m^3)
    gravity: float = 9.81  # m/s^2

    # Ball properties
    diameter_m: float = 0.14986
    mass_kg: float = 0.21

    # Aerodynamic coefficients (to be fitted)
    drag_coefficient: float = 0.45  # Cd - typical for rough sphere
    magnus_coefficient: float = 0.2  # Cm - spin-induced lift

    @property
    def radius_m(self) -> float:
        """Ball radius in meters."""
        return self.diameter_m / 2

    @property
    def cross_section_area(self) -> float:
        """Cross-sectional area for drag (m^2)."""
        return np.pi * self.radius_m**2

    @property
    def volume(self) -> float:
        """Ball volume (m^3)."""
        return (4 / 3) * np.pi * self.radius_m**3

    @property
    def drag_factor(self) -> float:
        """Precomputed factor for drag acceleration: (0.5 * rho * Cd * A) / m."""
        return (0.5 * self.rho * self.drag_coefficient * self.cross_section_area) / self.mass_kg

    @property
    def magnus_factor(self) -> float:
        """Precomputed factor for Magnus acceleration: (0.5 * rho * Cm * V) / m.

        Note: Using volume (V) for Magnus force, proportional to r^3.
        """
        return (0.5 * self.rho * self.magnus_coefficient * self.volume) / self.mass_kg


def _default_gravity_direction():
    return np.array([0.0, 0.0, -1.0])


@dataclass
class AeroFittedTrajectory:
    """Result of aerodynamic trajectory fitting."""

    # Initial conditions
    initial_position: np.ndarray  # (X0, Y0, Z0) in meters
    initial_velocity: np.ndarray  # (Vx0, Vy0, Vz0) in m/s

    # Spin vector (rad/s) - axis of rotation, magnitude is angular velocity
    spin_vector: np.ndarray  # omega = (wx, wy, wz)

    # Aerodynamic parameters used
    aero_params: AeroParams

    # Fit quality metrics
    r_squared: float
    residual_rms: float  # meters
    residuals: np.ndarray  # per-point residuals

    # Fit metadata
    num_points: int
    time_range: Tuple[float, float]

    # Gravity direction (unit vector)
    gravity_direction: np.ndarray = field(default_factory=_default_gravity_direction)

    # Comparison with vacuum fit
    vacuum_residual_rms: Optional[float] = None

    @property
    def spin_magnitude_rpm(self) -> float:
        """Spin rate in RPM."""
        omega_rad_s = np.linalg.norm(self.spin_vector)
        return omega_rad_s * 60 / (2 * np.pi)

    @property
    def drag_coefficient(self) -> float:
        """Drag coefficient from aero params."""
        return self.aero_params.drag_coefficient

    @property
    def magnus_coefficient(self) -> float:
        """Magnus coefficient from aero params."""
        return self.aero_params.magnus_coefficient


class AeroSimulator:
    """Simulate ballistic trajectory with drag and Magnus effects.

    Uses scipy.integrate.solve_ivp with RK45 method for accurate integration.

    Physics Model:
        Forces on ball:
        1. Gravity: F_g = m * [0, 0, -g]
        2. Drag: F_d = -0.5 * rho * Cd * A * |v|^2 * v_hat (opposes motion)
        3. Magnus: F_m = 0.5 * rho * Cm * V * (omega x v) (spin-induced lift)

    State vector: [x, y, z, vx, vy, vz]
    """

    def __init__(self, aero_params: AeroParams):
        """Initialize simulator with aerodynamic parameters.

        Args:
            aero_params: Aerodynamic parameters for simulation
        """
        self.params = aero_params

    def simulate(
        self,
        p0: np.ndarray,
        v0: np.ndarray,
        omega: np.ndarray,
        t_span: Tuple[float, float],
        t_eval: Optional[np.ndarray] = None,
        max_step: float = 0.001,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Simulate trajectory with aerodynamic effects.

        Args:
            p0: Initial position (3,)
            v0: Initial velocity (3,)
            omega: Spin vector in rad/s (3,) - axis is rotation axis, magnitude is angular velocity
            t_span: (t_start, t_end) time span
            t_eval: Optional array of times at which to store solution
            max_step: Maximum time step for integrator

        Returns:
            (times, positions): Arrays of times and positions (N, 3)
        """
        p0 = np.asarray(p0).flatten()
        v0 = np.asarray(v0).flatten()
        omega = np.asarray(omega).flatten()

        # Initial state: [x, y, z, vx, vy, vz]
        y0 = np.concatenate([p0, v0])

        # Solve ODE
        sol = solve_ivp(
            lambda t, y: self._derivatives(t, y, omega),
            t_span,
            y0,
            method="RK45",
            t_eval=t_eval,
            max_step=max_step,
            dense_output=True,
        )

        if not sol.success:
            raise RuntimeError(f"ODE integration failed: {sol.message}")

        # Extract positions
        positions = sol.y[:3, :].T  # (N, 3)
        times = sol.t

        return times, positions

    def simulate_at_times(
        self,
        p0: np.ndarray,
        v0: np.ndarray,
        omega: np.ndarray,
        times: np.ndarray,
    ) -> np.ndarray:
        """Simulate and return positions at specific times.

        Args:
            p0: Initial position (3,)
            v0: Initial velocity (3,)
            omega: Spin vector in rad/s (3,)
            times: Array of times to evaluate at

        Returns:
            positions: Array of positions (N, 3)
        """
        times = np.asarray(times).flatten()
        if len(times) == 0:
            return np.zeros((0, 3))

        t_span = (times[0], times[-1])
        _, positions = self.simulate(p0, v0, omega, t_span, t_eval=times)
        return positions

    def _derivatives(
        self, t: float, y: np.ndarray, omega: np.ndarray
    ) -> np.ndarray:
        """Compute state derivatives for ODE solver.

        Args:
            t: Current time (unused, system is autonomous)
            y: State vector [x, y, z, vx, vy, vz]
            omega: Spin vector (rad/s)

        Returns:
            dy/dt: State derivatives
        """
        # Unpack state
        # pos = y[:3]  # position (unused in derivatives)
        vel = y[3:6]  # velocity

        speed = np.linalg.norm(vel)

        # Initialize acceleration with gravity
        accel = np.array([0.0, 0.0, -self.params.gravity])

        if speed > 1e-6:
            # Drag acceleration: a_d = -(drag_factor * |v|) * v
            # Note: drag_factor already includes 1/mass
            a_drag = -self.params.drag_factor * speed * vel
            accel += a_drag

            # Magnus acceleration: a_m = magnus_factor * (omega x v)
            # For backspin (omega horizontal, perpendicular to v), this gives lift
            omega_cross_v = np.cross(omega, vel)
            a_magnus = self.params.magnus_factor * omega_cross_v
            accel += a_magnus

        # State derivatives
        dydt = np.zeros(6)
        dydt[:3] = vel  # dp/dt = v
        dydt[3:6] = accel  # dv/dt = a

        return dydt

    def simulate_vacuum(
        self,
        p0: np.ndarray,
        v0: np.ndarray,
        times: np.ndarray,
    ) -> np.ndarray:
        """Simulate vacuum trajectory (no drag or Magnus) for comparison.

        Args:
            p0: Initial position (3,)
            v0: Initial velocity (3,)
            times: Array of times to evaluate at

        Returns:
            positions: Array of positions (N, 3)
        """
        p0 = np.asarray(p0).flatten()
        v0 = np.asarray(v0).flatten()
        times = np.asarray(times).flatten()

        g = self.params.gravity
        positions = np.zeros((len(times), 3))

        for i, t in enumerate(times):
            positions[i, 0] = p0[0] + v0[0] * t
            positions[i, 1] = p0[1] + v0[1] * t
            positions[i, 2] = p0[2] + v0[2] * t - 0.5 * g * t**2

        return positions


class AeroFitter:
    """Fit aerodynamic parameters from observed trajectory data.

    Fitting Strategy:
    1. Get initial guess from vacuum (parabolic) fit
    2. Use scipy.optimize.least_squares to minimize position residuals
    3. Optimize: [v0x, v0y, v0z, Cd, Cm, omega_magnitude, omega_direction]

    For single-flywheel launchers, we constrain:
    - Backspin axis is horizontal, perpendicular to velocity direction
    - This simplifies fitting by reducing degrees of freedom
    """

    def __init__(
        self,
        physics_config: PhysicsConfig = DEFAULT_CONFIG.physics,
        base_aero_params: Optional[AeroParams] = None,
    ):
        """Initialize the fitter.

        Args:
            physics_config: Physics configuration
            base_aero_params: Base aerodynamic parameters (Cd, Cm will be fitted)
        """
        self.physics_config = physics_config
        self.base_params = base_aero_params or AeroParams()

    def fit(
        self,
        times: np.ndarray,
        positions: np.ndarray,
        initial_spin_estimate_rpm: Optional[float] = None,
        fit_spin: bool = True,
        fit_drag: bool = True,
        fit_magnus: bool = True,
        verbose: bool = False,
    ) -> Optional[AeroFittedTrajectory]:
        """Fit aerodynamic parameters from observed trajectory.

        Args:
            times: Array of timestamps (seconds), should start at 0
            positions: Nx3 array of 3D positions (meters)
            initial_spin_estimate_rpm: Initial guess for spin rate (RPM)
            fit_spin: Whether to fit spin magnitude
            fit_drag: Whether to fit drag coefficient
            fit_magnus: Whether to fit Magnus coefficient
            verbose: Print fitting progress

        Returns:
            AeroFittedTrajectory if successful, None otherwise
        """
        times = np.asarray(times).flatten()
        positions = np.asarray(positions).reshape(-1, 3)

        if len(times) < 5:
            return None

        # Normalize times to start at 0
        t0 = times[0]
        times_norm = times - t0

        # Get initial guess from first/last points
        p0_guess = positions[0]
        dt = times_norm[-1] - times_norm[0]
        if dt > 0:
            # Rough velocity estimate from endpoints, corrected for gravity
            dp = positions[-1] - positions[0]
            v0_guess = dp / dt
            # Correct for gravity drop
            v0_guess[2] += 0.5 * self.physics_config.gravity * dt
        else:
            v0_guess = np.array([0.0, 0.0, 5.0])

        # Initial spin estimate
        if initial_spin_estimate_rpm is None:
            initial_spin_estimate_rpm = 2000.0  # Reasonable default
        omega_mag_guess = initial_spin_estimate_rpm * 2 * np.pi / 60

        # Spin axis: horizontal, perpendicular to horizontal velocity
        # For backspin from single flywheel
        v_horiz = np.array([v0_guess[0], v0_guess[1], 0])
        v_horiz_mag = np.linalg.norm(v_horiz)
        if v_horiz_mag > 0.1:
            # Perpendicular in horizontal plane, backspin creates lift
            spin_axis = np.array([-v0_guess[1], v0_guess[0], 0])
            spin_axis = spin_axis / np.linalg.norm(spin_axis)
        else:
            spin_axis = np.array([1.0, 0.0, 0.0])

        # Build parameter vector based on what we're fitting
        # Always fit initial velocity
        # Optionally fit: Cd, Cm, omega_magnitude
        x0 = list(v0_guess)

        param_names = ["vx", "vy", "vz"]

        if fit_drag:
            x0.append(self.base_params.drag_coefficient)
            param_names.append("Cd")

        if fit_magnus:
            x0.append(self.base_params.magnus_coefficient)
            param_names.append("Cm")

        if fit_spin:
            x0.append(omega_mag_guess)
            param_names.append("omega")

        x0 = np.array(x0)

        # Bounds
        lower = [-50, -50, -50]  # velocity
        upper = [50, 50, 50]

        if fit_drag:
            lower.append(0.1)  # Cd min
            upper.append(1.0)  # Cd max

        if fit_magnus:
            lower.append(0.0)  # Cm min
            upper.append(1.0)  # Cm max

        if fit_spin:
            lower.append(0.0)  # omega min
            upper.append(1000.0)  # omega max (rad/s, ~10000 RPM)

        # Residual function
        def residuals(x):
            # Unpack parameters
            v0 = x[:3]
            idx = 3

            if fit_drag:
                cd = x[idx]
                idx += 1
            else:
                cd = self.base_params.drag_coefficient

            if fit_magnus:
                cm = x[idx]
                idx += 1
            else:
                cm = self.base_params.magnus_coefficient

            if fit_spin:
                omega_mag = x[idx]
            else:
                omega_mag = omega_mag_guess

            omega = spin_axis * omega_mag

            # Create params for this iteration
            params = AeroParams(
                rho=self.base_params.rho,
                gravity=self.physics_config.gravity,
                diameter_m=self.base_params.diameter_m,
                mass_kg=self.base_params.mass_kg,
                drag_coefficient=cd,
                magnus_coefficient=cm,
            )

            # Simulate
            simulator = AeroSimulator(params)
            try:
                pred_positions = simulator.simulate_at_times(p0_guess, v0, omega, times_norm)
            except RuntimeError:
                # Integration failed, return large residuals
                return np.ones(len(positions) * 3) * 1e6

            # Flatten residuals
            return (positions - pred_positions).flatten()

        # Run optimization
        result = least_squares(
            residuals,
            x0,
            bounds=(lower, upper),
            method="trf",
            verbose=2 if verbose else 0,
            ftol=1e-8,
            xtol=1e-8,
        )

        if not result.success and verbose:
            print(f"Warning: Optimization may not have converged: {result.message}")

        # Extract fitted parameters
        v0_fit = result.x[:3]
        idx = 3

        if fit_drag:
            cd_fit = result.x[idx]
            idx += 1
        else:
            cd_fit = self.base_params.drag_coefficient

        if fit_magnus:
            cm_fit = result.x[idx]
            idx += 1
        else:
            cm_fit = self.base_params.magnus_coefficient

        if fit_spin:
            omega_mag_fit = result.x[idx]
        else:
            omega_mag_fit = omega_mag_guess

        omega_fit = spin_axis * omega_mag_fit

        # Create fitted params
        fitted_params = AeroParams(
            rho=self.base_params.rho,
            gravity=self.physics_config.gravity,
            diameter_m=self.base_params.diameter_m,
            mass_kg=self.base_params.mass_kg,
            drag_coefficient=cd_fit,
            magnus_coefficient=cm_fit,
        )

        # Compute final residuals and metrics
        simulator = AeroSimulator(fitted_params)
        pred_positions = simulator.simulate_at_times(p0_guess, v0_fit, omega_fit, times_norm)
        residuals_3d = np.linalg.norm(positions - pred_positions, axis=1)
        residual_rms = np.sqrt(np.mean(residuals_3d**2))

        # R-squared
        ss_res = np.sum((positions - pred_positions) ** 2)
        ss_tot = np.sum((positions - np.mean(positions, axis=0)) ** 2)
        r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

        # Compare with vacuum fit
        vacuum_positions = simulator.simulate_vacuum(p0_guess, v0_fit, times_norm)
        vacuum_residuals = np.linalg.norm(positions - vacuum_positions, axis=1)
        vacuum_rms = np.sqrt(np.mean(vacuum_residuals**2))

        return AeroFittedTrajectory(
            initial_position=p0_guess,
            initial_velocity=v0_fit,
            spin_vector=omega_fit,
            aero_params=fitted_params,
            r_squared=r_squared,
            residual_rms=residual_rms,
            residuals=residuals_3d,
            num_points=len(times),
            time_range=(float(times_norm[0]), float(times_norm[-1])),
            vacuum_residual_rms=vacuum_rms,
        )

    def fit_incremental(
        self,
        times: np.ndarray,
        positions: np.ndarray,
        prior_params: Optional[AeroParams] = None,
        verbose: bool = False,
    ) -> Optional[AeroFittedTrajectory]:
        """Fit trajectory using prior parameters as starting point.

        Useful for calibration where we want to refine global parameters
        across multiple trajectories.

        Args:
            times: Array of timestamps
            positions: Nx3 array of positions
            prior_params: Previous fit parameters to use as starting point
            verbose: Print fitting progress

        Returns:
            AeroFittedTrajectory if successful
        """
        if prior_params is not None:
            self.base_params = prior_params

        return self.fit(
            times,
            positions,
            initial_spin_estimate_rpm=2000,  # Use reasonable default
            fit_spin=True,
            fit_drag=True,
            fit_magnus=True,
            verbose=verbose,
        )
