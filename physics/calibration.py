"""Calibration system for multi-video parameter fitting.

This module provides:
- CalibrationState: Global aerodynamic and launcher parameters
- ShotRecord: Per-shot data and corrections
- CalibrationManager: Fit global parameters from multiple trajectories
"""

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple

import numpy as np
from scipy.optimize import least_squares

from physics.aerodynamics import AeroParams, AeroSimulator, AeroFitter, AeroFittedTrajectory
from physics.launcher import LauncherParams, LauncherModel, InitialState


@dataclass
class ShotRecord:
    """Record of a single shot for calibration.

    Contains observed data and per-shot parameters.
    """

    # Identification
    shot_id: str
    video_path: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    # Launcher settings (input)
    flywheel_rpm: Optional[float] = None
    hood_pitch_deg: Optional[float] = None
    azimuth_deg: Optional[float] = None

    # Observed trajectory
    times: Optional[List[float]] = None
    positions: Optional[List[List[float]]] = None  # List of [x, y, z]

    # Fitted initial state
    initial_position: Optional[List[float]] = None
    initial_velocity: Optional[List[float]] = None
    spin_rpm: Optional[float] = None

    # Per-shot corrections (fitted)
    t0_offset: float = 0.0  # Time offset correction
    rpm_correction: float = 0.0  # RPM adjustment from nominal

    # Fit quality
    residual_rms_m: Optional[float] = None
    r_squared: Optional[float] = None

    def to_arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        """Convert times and positions to numpy arrays.

        Returns:
            (times, positions) as numpy arrays
        """
        if self.times is None or self.positions is None:
            raise ValueError("Shot record has no trajectory data")

        times = np.array(self.times)
        positions = np.array(self.positions)

        # Apply time offset
        times = times - self.t0_offset

        return times, positions


@dataclass
class CalibrationState:
    """Global calibration state for launcher system.

    Contains aerodynamic parameters and launcher parameters
    that are shared across all shots.
    """

    # Aerodynamic parameters (global)
    aero: AeroParams = field(default_factory=AeroParams)

    # Launcher parameters (global)
    launcher: LauncherParams = field(default_factory=LauncherParams)

    # Shot records
    shots: Dict[str, ShotRecord] = field(default_factory=dict)

    # Calibration metadata
    created: str = field(default_factory=lambda: datetime.now().isoformat())
    updated: str = field(default_factory=lambda: datetime.now().isoformat())
    version: str = "1.0"

    # Fit statistics
    global_residual_rms_m: Optional[float] = None
    num_shots_used: int = 0

    def save(self, path: str | Path) -> None:
        """Save calibration state to JSON file.

        Args:
            path: Output file path
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        self.updated = datetime.now().isoformat()

        data = {
            "version": self.version,
            "created": self.created,
            "updated": self.updated,
            "aerodynamics": {
                "rho": self.aero.rho,
                "gravity": self.aero.gravity,
                "diameter_m": self.aero.diameter_m,
                "mass_kg": self.aero.mass_kg,
                "drag_coefficient": self.aero.drag_coefficient,
                "magnus_coefficient": self.aero.magnus_coefficient,
            },
            "launcher": {
                "flywheel_diameter_m": self.launcher.flywheel_diameter_m,
                "flywheel_mass_kg": self.launcher.flywheel_mass_kg,
                "velocity_efficiency": self.launcher.velocity_efficiency,
                "velocity_efficiency_slope": self.launcher.velocity_efficiency_slope,
                "reference_rpm": self.launcher.reference_rpm,
                "spin_transfer": self.launcher.spin_transfer,
                "hood_contact_angle_deg": self.launcher.hood_contact_angle_deg,
                "exit_height_m": self.launcher.exit_height_m,
                "pitch_offset_deg": self.launcher.pitch_offset_deg,
                "azimuth_offset_deg": self.launcher.azimuth_offset_deg,
            },
            "statistics": {
                "global_residual_rms_m": self.global_residual_rms_m,
                "num_shots_used": self.num_shots_used,
            },
            "shots": {
                shot_id: {
                    "video_path": shot.video_path,
                    "timestamp": shot.timestamp,
                    "flywheel_rpm": shot.flywheel_rpm,
                    "hood_pitch_deg": shot.hood_pitch_deg,
                    "azimuth_deg": shot.azimuth_deg,
                    "initial_position": shot.initial_position,
                    "initial_velocity": shot.initial_velocity,
                    "spin_rpm": shot.spin_rpm,
                    "t0_offset": shot.t0_offset,
                    "rpm_correction": shot.rpm_correction,
                    "residual_rms_m": shot.residual_rms_m,
                    "r_squared": shot.r_squared,
                    # Note: Don't save raw trajectory data to keep file small
                }
                for shot_id, shot in self.shots.items()
            },
        }

        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "CalibrationState":
        """Load calibration state from JSON file.

        Args:
            path: Input file path

        Returns:
            CalibrationState instance
        """
        path = Path(path)
        with open(path, "r") as f:
            data = json.load(f)

        state = cls()

        # Load aerodynamics
        if "aerodynamics" in data:
            aero = data["aerodynamics"]
            state.aero = AeroParams(
                rho=aero.get("rho", 1.225),
                gravity=aero.get("gravity", 9.81),
                diameter_m=aero.get("diameter_m", 0.14986),
                mass_kg=aero.get("mass_kg", 0.21),
                drag_coefficient=aero.get("drag_coefficient", 0.45),
                magnus_coefficient=aero.get("magnus_coefficient", 0.2),
            )

        # Load launcher
        if "launcher" in data:
            launcher = data["launcher"]
            state.launcher = LauncherParams(
                flywheel_diameter_m=launcher.get("flywheel_diameter_m", 0.1016),
                flywheel_mass_kg=launcher.get("flywheel_mass_kg", 0.5),
                velocity_efficiency=launcher.get("velocity_efficiency", 0.8),
                velocity_efficiency_slope=launcher.get("velocity_efficiency_slope", 0.0),
                reference_rpm=launcher.get("reference_rpm", 4000.0),
                spin_transfer=launcher.get("spin_transfer", 0.35),
                hood_contact_angle_deg=launcher.get("hood_contact_angle_deg", 90.0),
                exit_height_m=launcher.get("exit_height_m", 0.5),
                pitch_offset_deg=launcher.get("pitch_offset_deg", 0.0),
                azimuth_offset_deg=launcher.get("azimuth_offset_deg", 0.0),
            )

        # Load statistics
        if "statistics" in data:
            stats = data["statistics"]
            state.global_residual_rms_m = stats.get("global_residual_rms_m")
            state.num_shots_used = stats.get("num_shots_used", 0)

        # Load metadata
        state.version = data.get("version", "1.0")
        state.created = data.get("created", datetime.now().isoformat())
        state.updated = data.get("updated", datetime.now().isoformat())

        # Load shots
        if "shots" in data:
            for shot_id, shot_data in data["shots"].items():
                state.shots[shot_id] = ShotRecord(
                    shot_id=shot_id,
                    video_path=shot_data.get("video_path", ""),
                    timestamp=shot_data.get("timestamp", ""),
                    flywheel_rpm=shot_data.get("flywheel_rpm"),
                    hood_pitch_deg=shot_data.get("hood_pitch_deg"),
                    azimuth_deg=shot_data.get("azimuth_deg"),
                    initial_position=shot_data.get("initial_position"),
                    initial_velocity=shot_data.get("initial_velocity"),
                    spin_rpm=shot_data.get("spin_rpm"),
                    t0_offset=shot_data.get("t0_offset", 0.0),
                    rpm_correction=shot_data.get("rpm_correction", 0.0),
                    residual_rms_m=shot_data.get("residual_rms_m"),
                    r_squared=shot_data.get("r_squared"),
                )

        return state


class CalibrationManager:
    """Manager for multi-shot calibration.

    Fitting Approaches:
    1. Two-stage: First fit aerodynamics from residuals, then fit launcher model
    2. Joint: Minimize total error across all trajectories simultaneously
    """

    def __init__(self, state: Optional[CalibrationState] = None):
        """Initialize the calibration manager.

        Args:
            state: Optional initial calibration state
        """
        self.state = state or CalibrationState()
        self._trajectory_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def add_trajectory(
        self,
        shot_id: str,
        video_path: str,
        times: np.ndarray,
        positions: np.ndarray,
        flywheel_rpm: Optional[float] = None,
        hood_pitch_deg: Optional[float] = None,
        azimuth_deg: Optional[float] = None,
    ) -> ShotRecord:
        """Add a trajectory to the calibration set.

        Args:
            shot_id: Unique identifier for this shot
            video_path: Path to source video
            times: Array of timestamps
            positions: Nx3 array of positions
            flywheel_rpm: Optional known flywheel RPM
            hood_pitch_deg: Optional known hood pitch angle
            azimuth_deg: Optional known azimuth angle

        Returns:
            Created ShotRecord
        """
        times = np.asarray(times).flatten().tolist()
        positions = np.asarray(positions).reshape(-1, 3).tolist()

        record = ShotRecord(
            shot_id=shot_id,
            video_path=video_path,
            times=times,
            positions=positions,
            flywheel_rpm=flywheel_rpm,
            hood_pitch_deg=hood_pitch_deg,
            azimuth_deg=azimuth_deg,
        )

        self.state.shots[shot_id] = record

        # Cache numpy arrays
        self._trajectory_cache[shot_id] = (
            np.array(times),
            np.array(positions),
        )

        return record

    def add_from_json(self, json_path: str | Path) -> Optional[ShotRecord]:
        """Add a trajectory from an exported JSON file.

        Args:
            json_path: Path to trajectory JSON file

        Returns:
            Created ShotRecord, or None if parsing failed
        """
        json_path = Path(json_path)

        with open(json_path, "r") as f:
            data = json.load(f)

        # Extract trajectory data
        detections = data.get("raw_detections", [])
        if not detections:
            return None

        times = [d["time_s"] for d in detections]
        positions = [d["position_m"] for d in detections]

        # Get video info
        metadata = data.get("metadata", {})
        video_path = metadata.get("video_file", str(json_path))

        # Get launcher settings if present
        launcher = data.get("launcher_settings", {})
        flywheel_rpm = launcher.get("flywheel_rpm")
        hood_pitch_deg = launcher.get("hood_pitch_deg")

        # Generate shot ID from filename
        shot_id = json_path.stem

        return self.add_trajectory(
            shot_id=shot_id,
            video_path=video_path,
            times=np.array(times),
            positions=np.array(positions),
            flywheel_rpm=flywheel_rpm,
            hood_pitch_deg=hood_pitch_deg,
        )

    def fit_single_shot(
        self,
        shot_id: str,
        verbose: bool = False,
    ) -> Optional[AeroFittedTrajectory]:
        """Fit aerodynamic parameters for a single shot.

        Uses current global parameters as starting point.

        Args:
            shot_id: ID of shot to fit
            verbose: Print fitting progress

        Returns:
            AeroFittedTrajectory if successful
        """
        if shot_id not in self.state.shots:
            raise ValueError(f"Shot {shot_id} not found")

        record = self.state.shots[shot_id]

        # Get trajectory data
        if shot_id in self._trajectory_cache:
            times, positions = self._trajectory_cache[shot_id]
        else:
            times, positions = record.to_arrays()

        # Fit with current global parameters as base
        fitter = AeroFitter(base_aero_params=self.state.aero)
        result = fitter.fit(
            times,
            positions,
            fit_spin=True,
            fit_drag=True,
            fit_magnus=True,
            verbose=verbose,
        )

        if result is not None:
            # Update shot record
            record.initial_position = result.initial_position.tolist()
            record.initial_velocity = result.initial_velocity.tolist()
            record.spin_rpm = result.spin_magnitude_rpm
            record.residual_rms_m = result.residual_rms
            record.r_squared = result.r_squared

        return result

    def fit_global_params(
        self,
        verbose: bool = False,
    ) -> CalibrationState:
        """Fit global aerodynamic parameters from all shots.

        Uses iterative approach:
        1. Fit each shot individually
        2. Average aerodynamic parameters
        3. Re-fit with averaged parameters
        4. Repeat until convergence

        Args:
            verbose: Print fitting progress

        Returns:
            Updated CalibrationState
        """
        if not self.state.shots:
            raise ValueError("No shots to calibrate from")

        # First pass: fit each shot individually
        cd_values = []
        cm_values = []
        residuals_all = []

        for shot_id in self.state.shots:
            result = self.fit_single_shot(shot_id, verbose=verbose)
            if result is not None:
                cd_values.append(result.drag_coefficient)
                cm_values.append(result.magnus_coefficient)
                residuals_all.append(result.residual_rms)

                if verbose:
                    print(f"Shot {shot_id}: Cd={result.drag_coefficient:.3f}, "
                          f"Cm={result.magnus_coefficient:.3f}, "
                          f"RMS={result.residual_rms * 1000:.2f} mm")

        if not cd_values:
            raise RuntimeError("Failed to fit any shots")

        # Update global parameters with average
        self.state.aero.drag_coefficient = float(np.mean(cd_values))
        self.state.aero.magnus_coefficient = float(np.mean(cm_values))
        self.state.global_residual_rms_m = float(np.mean(residuals_all))
        self.state.num_shots_used = len(cd_values)

        if verbose:
            print(f"\nGlobal fit: Cd={self.state.aero.drag_coefficient:.3f}, "
                  f"Cm={self.state.aero.magnus_coefficient:.3f}")
            print(f"Mean RMS: {self.state.global_residual_rms_m * 1000:.2f} mm")

        # Second pass: re-fit with global parameters fixed
        for shot_id in self.state.shots:
            if shot_id in self._trajectory_cache:
                times, positions = self._trajectory_cache[shot_id]
            else:
                continue

            fitter = AeroFitter(base_aero_params=self.state.aero)
            result = fitter.fit(
                times,
                positions,
                fit_spin=True,
                fit_drag=False,  # Use global Cd
                fit_magnus=False,  # Use global Cm
                verbose=False,
            )

            if result is not None:
                record = self.state.shots[shot_id]
                record.residual_rms_m = result.residual_rms
                record.r_squared = result.r_squared

        return self.state

    def fit_launcher_model(
        self,
        verbose: bool = False,
    ) -> LauncherParams:
        """Fit launcher model parameters from shots with known settings.

        Requires shots to have flywheel_rpm and hood_pitch_deg set.

        Args:
            verbose: Print fitting progress

        Returns:
            Fitted LauncherParams
        """
        # Collect shots with launcher settings
        shots_with_settings = [
            (shot_id, shot)
            for shot_id, shot in self.state.shots.items()
            if shot.flywheel_rpm is not None
            and shot.initial_velocity is not None
        ]

        if len(shots_with_settings) < 2:
            raise ValueError("Need at least 2 shots with launcher settings")

        # Fit velocity efficiency
        efficiencies = []
        for shot_id, shot in shots_with_settings:
            v = np.array(shot.initial_velocity)
            ball_speed = np.linalg.norm(v)
            surface_vel = self.state.launcher.surface_velocity(shot.flywheel_rpm)

            if surface_vel > 0:
                eta = ball_speed / surface_vel
                efficiencies.append(eta)

        if efficiencies:
            self.state.launcher.velocity_efficiency = float(np.mean(efficiencies))
            if verbose:
                print(f"Velocity efficiency: {self.state.launcher.velocity_efficiency:.3f}")

        # Fit pitch offset if we have pitch data
        pitch_offsets = []
        for shot_id, shot in shots_with_settings:
            if shot.hood_pitch_deg is not None and shot.initial_velocity is not None:
                v = np.array(shot.initial_velocity)
                horizontal = np.sqrt(v[0] ** 2 + v[1] ** 2)
                observed_pitch = np.degrees(np.arctan2(v[2], horizontal))
                offset = observed_pitch - shot.hood_pitch_deg
                pitch_offsets.append(offset)

        if pitch_offsets:
            self.state.launcher.pitch_offset_deg = float(np.mean(pitch_offsets))
            if verbose:
                print(f"Pitch offset: {self.state.launcher.pitch_offset_deg:.2f} deg")

        return self.state.launcher

    def save(self, path: str | Path) -> None:
        """Save calibration state to file.

        Args:
            path: Output file path
        """
        self.state.save(path)

    def fit_joint(
        self,
        verbose: bool = False,
        rpm_dependent_efficiency: bool = True,
    ) -> CalibrationState:
        """Fit Cd, Cm, and velocity efficiency jointly across all shots.

        This method constrains initial velocity and spin from the launcher model,
        which breaks the Cd/Cm/ω correlation problem that occurs when fitting
        these parameters independently.

        Requires shots to have flywheel_rpm set.

        The fitted parameters are:
        - Cd: Drag coefficient (global)
        - Cm: Magnus coefficient (global)
        - eta: Velocity efficiency at reference RPM (or constant if rpm_dependent_efficiency=False)
        - eta_slope: How efficiency changes with RPM (if rpm_dependent_efficiency=True)
          Efficiency at RPM = eta - eta_slope * (RPM - 4000) / 1000

        Initial conditions for each shot are computed from:
        - v0 = eta(RPM) * v_surface, direction from hood pitch
        - omega = spin_transfer * (v_surface - v_ball) / r_ball, backspin axis

        Args:
            verbose: Print fitting progress
            rpm_dependent_efficiency: If True, fit efficiency as linear function of RPM.
                This is more accurate because higher RPM causes more slip.

        Returns:
            Updated CalibrationState with fitted parameters
        """
        # Collect shots with launcher settings
        shots_with_rpm = [
            (shot_id, shot)
            for shot_id, shot in self.state.shots.items()
            if shot.flywheel_rpm is not None
        ]

        if len(shots_with_rpm) < 2:
            raise ValueError(
                "Need at least 2 shots with flywheel_rpm for joint calibration. "
                f"Found {len(shots_with_rpm)}."
            )

        # Build trajectory data for all shots
        all_shot_data = []
        for shot_id, shot in shots_with_rpm:
            if shot_id in self._trajectory_cache:
                times, positions = self._trajectory_cache[shot_id]
            elif shot.times is not None and shot.positions is not None:
                times, positions = shot.to_arrays()
            else:
                continue

            # Normalize times to start at 0
            times = times - times[0]

            all_shot_data.append({
                "shot_id": shot_id,
                "times": times,
                "positions": positions,
                "rpm": shot.flywheel_rpm,
                "pitch_deg": shot.hood_pitch_deg or 45.0,
                "azimuth_deg": shot.azimuth_deg or 0.0,
            })

        if len(all_shot_data) < 2:
            raise ValueError("Not enough shots with valid trajectory data")

        if verbose:
            print(f"Joint calibration with {len(all_shot_data)} shots")

        # Get launcher parameters
        launcher = self.state.launcher
        ball_radius = self.state.aero.diameter_m / 2
        ref_rpm = launcher.reference_rpm

        # Initial parameter guesses
        cd_init = self.state.aero.drag_coefficient
        cm_init = self.state.aero.magnus_coefficient
        eta_init = launcher.velocity_efficiency
        eta_slope_init = launcher.velocity_efficiency_slope

        # Build parameter vector based on mode
        if rpm_dependent_efficiency:
            x0 = np.array([cd_init, cm_init, eta_init, eta_slope_init])
            lower = np.array([0.1, 0.0, 0.5, -0.10])  # Cd, Cm, eta, slope min
            upper = np.array([1.0, 0.8, 1.0, 0.05])   # Cd, Cm, eta, slope max
            param_names = ["Cd", "Cm", "eta", "eta_slope"]
        else:
            x0 = np.array([cd_init, cm_init, eta_init])
            lower = np.array([0.1, 0.0, 0.5])   # Cd min, Cm min, eta min
            upper = np.array([1.0, 0.8, 1.0])   # Cd max, Cm max, eta max
            param_names = ["Cd", "Cm", "eta"]

        def compute_shot_residuals(cd, cm, eta, eta_slope, shot_data):
            """Compute residuals for a single shot given global parameters."""
            rpm = shot_data["rpm"]
            pitch_deg = shot_data["pitch_deg"]
            azimuth_deg = shot_data["azimuth_deg"]
            times = shot_data["times"]
            positions = shot_data["positions"]

            # Compute RPM-dependent efficiency
            if rpm_dependent_efficiency:
                eta_actual = eta + eta_slope * (rpm - ref_rpm) / 1000.0
                eta_actual = np.clip(eta_actual, 0.3, 1.0)
            else:
                eta_actual = eta

            # Compute initial conditions from launcher model
            surface_vel = launcher.surface_velocity(rpm)
            ball_speed = eta_actual * surface_vel

            # Velocity direction from pitch and azimuth
            pitch_rad = np.radians(pitch_deg + launcher.pitch_offset_deg)
            azimuth_rad = np.radians(azimuth_deg + launcher.azimuth_offset_deg)

            v0 = np.array([
                ball_speed * np.cos(pitch_rad) * np.cos(azimuth_rad),
                ball_speed * np.cos(pitch_rad) * np.sin(azimuth_rad),
                ball_speed * np.sin(pitch_rad),
            ])

            # Spin from velocity differential (backspin)
            vel_diff = surface_vel - ball_speed
            omega_mag = launcher.spin_transfer * vel_diff / ball_radius

            # Backspin axis: horizontal, perpendicular to velocity
            v_horiz = np.array([v0[0], v0[1], 0])
            v_horiz_mag = np.linalg.norm(v_horiz)
            if v_horiz_mag > 0.1:
                spin_axis = np.array([-v0[1], v0[0], 0])
                spin_axis = spin_axis / np.linalg.norm(spin_axis)
            else:
                spin_axis = np.array([1.0, 0.0, 0.0])

            omega = spin_axis * omega_mag

            # Initial position from first observation
            p0 = positions[0]

            # Create aero params
            aero = AeroParams(
                rho=self.state.aero.rho,
                gravity=self.state.aero.gravity,
                diameter_m=self.state.aero.diameter_m,
                mass_kg=self.state.aero.mass_kg,
                drag_coefficient=cd,
                magnus_coefficient=cm,
            )

            # Simulate
            simulator = AeroSimulator(aero)
            try:
                pred_positions = simulator.simulate_at_times(p0, v0, omega, times)
            except RuntimeError:
                return np.ones(len(positions) * 3) * 1e6

            return (positions - pred_positions).flatten()

        def total_residuals(x):
            """Compute residuals across all shots."""
            if rpm_dependent_efficiency:
                cd, cm, eta, eta_slope = x
            else:
                cd, cm, eta = x
                eta_slope = 0.0
            all_residuals = []
            for shot_data in all_shot_data:
                shot_resid = compute_shot_residuals(cd, cm, eta, eta_slope, shot_data)
                all_residuals.append(shot_resid)
            return np.concatenate(all_residuals)

        # Run optimization
        result = least_squares(
            total_residuals,
            x0,
            bounds=(lower, upper),
            method="trf",
            verbose=2 if verbose else 0,
            ftol=1e-8,
            xtol=1e-8,
        )

        if verbose:
            print(f"\nOptimization {'converged' if result.success else 'warning: ' + result.message}")

        # Extract fitted parameters
        if rpm_dependent_efficiency:
            cd_fit, cm_fit, eta_fit, eta_slope_fit = result.x
        else:
            cd_fit, cm_fit, eta_fit = result.x
            eta_slope_fit = 0.0

        # Update state
        self.state.aero.drag_coefficient = float(cd_fit)
        self.state.aero.magnus_coefficient = float(cm_fit)
        self.state.launcher.velocity_efficiency = float(eta_fit)
        self.state.launcher.velocity_efficiency_slope = float(eta_slope_fit)

        # Compute final statistics
        total_residuals_final = total_residuals(result.x)
        rms = np.sqrt(np.mean(total_residuals_final**2))
        self.state.global_residual_rms_m = float(rms)
        self.state.num_shots_used = len(all_shot_data)

        if verbose:
            print(f"\nFitted parameters:")
            print(f"  Cd = {cd_fit:.4f}")
            print(f"  Cm = {cm_fit:.4f}")
            print(f"  eta @ {ref_rpm:.0f} RPM = {eta_fit:.4f}")
            if rpm_dependent_efficiency:
                print(f"  eta_slope = {eta_slope_fit:.5f} per 1000 RPM")
                # Show efficiency at range extremes
                rpms = [shot_data["rpm"] for shot_data in all_shot_data]
                rpm_min, rpm_max = min(rpms), max(rpms)
                eta_at_min = eta_fit + eta_slope_fit * (rpm_min - ref_rpm) / 1000.0
                eta_at_max = eta_fit + eta_slope_fit * (rpm_max - ref_rpm) / 1000.0
                print(f"    eta @ {rpm_min:.0f} RPM = {eta_at_min:.4f}")
                print(f"    eta @ {rpm_max:.0f} RPM = {eta_at_max:.4f}")
            print(f"  Global RMS = {rms * 1000:.2f} mm")

        # Update per-shot records with fitted initial conditions and residuals
        for shot_data in all_shot_data:
            shot_id = shot_data["shot_id"]
            rpm = shot_data["rpm"]
            pitch_deg = shot_data["pitch_deg"]
            azimuth_deg = shot_data["azimuth_deg"]
            times = shot_data["times"]
            positions = shot_data["positions"]

            # Compute RPM-dependent efficiency for this shot
            if rpm_dependent_efficiency:
                eta_actual = eta_fit + eta_slope_fit * (rpm - ref_rpm) / 1000.0
                eta_actual = np.clip(eta_actual, 0.3, 1.0)
            else:
                eta_actual = eta_fit

            # Compute final initial conditions
            surface_vel = self.state.launcher.surface_velocity(rpm)
            ball_speed = eta_actual * surface_vel

            pitch_rad = np.radians(pitch_deg + self.state.launcher.pitch_offset_deg)
            azimuth_rad = np.radians(azimuth_deg + self.state.launcher.azimuth_offset_deg)

            v0 = np.array([
                ball_speed * np.cos(pitch_rad) * np.cos(azimuth_rad),
                ball_speed * np.cos(pitch_rad) * np.sin(azimuth_rad),
                ball_speed * np.sin(pitch_rad),
            ])

            vel_diff = surface_vel - ball_speed
            omega_mag = self.state.launcher.spin_transfer * vel_diff / ball_radius
            spin_rpm = omega_mag * 60 / (2 * np.pi)

            # Compute per-shot residuals
            shot_resid = compute_shot_residuals(cd_fit, cm_fit, eta_fit, eta_slope_fit, shot_data)
            shot_resid_3d = shot_resid.reshape(-1, 3)
            shot_rms = np.sqrt(np.mean(np.sum(shot_resid_3d**2, axis=1)))

            # R-squared
            p0 = positions[0]
            aero = AeroParams(
                rho=self.state.aero.rho,
                gravity=self.state.aero.gravity,
                diameter_m=self.state.aero.diameter_m,
                mass_kg=self.state.aero.mass_kg,
                drag_coefficient=cd_fit,
                magnus_coefficient=cm_fit,
            )
            v_horiz = np.array([v0[0], v0[1], 0])
            v_horiz_mag = np.linalg.norm(v_horiz)
            if v_horiz_mag > 0.1:
                spin_axis = np.array([-v0[1], v0[0], 0])
                spin_axis = spin_axis / np.linalg.norm(spin_axis)
            else:
                spin_axis = np.array([1.0, 0.0, 0.0])
            omega = spin_axis * omega_mag

            simulator = AeroSimulator(aero)
            pred = simulator.simulate_at_times(p0, v0, omega, times)
            ss_res = np.sum((positions - pred)**2)
            ss_tot = np.sum((positions - np.mean(positions, axis=0))**2)
            r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

            # Update record
            record = self.state.shots[shot_id]
            record.initial_position = p0.tolist()
            record.initial_velocity = v0.tolist()
            record.spin_rpm = float(spin_rpm)
            record.residual_rms_m = float(shot_rms)
            record.r_squared = float(r_squared)

            if verbose:
                print(f"  Shot {shot_id}: RMS={shot_rms*1000:.2f}mm, R²={r_squared:.6f}")

        return self.state

    @classmethod
    def load(cls, path: str | Path) -> "CalibrationManager":
        """Load calibration from file.

        Args:
            path: Input file path

        Returns:
            CalibrationManager with loaded state
        """
        state = CalibrationState.load(path)
        return cls(state)
