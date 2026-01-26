"""Physics module for trajectory fitting and analysis."""
from .parabola import ParabolaFitter, FittedTrajectory
from .trajectory import TrajectoryAnalyzer, TrajectoryAnalysis
from .aerodynamics import (
    AeroParams,
    AeroSimulator,
    AeroFitter,
    AeroFittedTrajectory,
)
from .launcher import (
    LauncherParams,
    LauncherModel,
    InitialState,
)
from .calibration import (
    CalibrationState,
    CalibrationManager,
    ShotRecord,
)

__all__ = [
    # Vacuum trajectory fitting
    "ParabolaFitter",
    "FittedTrajectory",
    "TrajectoryAnalyzer",
    "TrajectoryAnalysis",
    # Aerodynamic simulation
    "AeroParams",
    "AeroSimulator",
    "AeroFitter",
    "AeroFittedTrajectory",
    # Launcher model
    "LauncherParams",
    "LauncherModel",
    "InitialState",
    # Calibration
    "CalibrationState",
    "CalibrationManager",
    "ShotRecord",
]
