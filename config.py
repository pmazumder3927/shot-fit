"""Configuration constants for the ball trajectory tracking system."""

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class BallConfig:
    """Configuration for ball detection."""

    # Ball physical properties
    diameter_m: float = 0.14986  # 5.9 inches in meters

    # HSV color range for yellow ball detection (tunable)
    hsv_lower: Tuple[int, int, int] = (20, 100, 100)
    hsv_upper: Tuple[int, int, int] = (40, 255, 255)

    # Morphological operation kernel size
    morph_kernel_size: int = 5

    # Minimum and maximum radius ratio relative to expected size
    min_radius_ratio: float = 0.3
    max_radius_ratio: float = 3.0

    # Minimum circularity threshold (1.0 = perfect circle)
    min_circularity: float = 0.7

    # Minimum contour area in pixels
    min_contour_area: int = 100


@dataclass
class AprilTagConfig:
    """Configuration for AprilTag detection."""

    # Tag family
    family: str = "tag36h11"

    # Tag physical size (body size, not including white border)
    tag_size_m: float = 0.1651  # 6.5 inches in meters

    # Detection parameters
    quad_decimate: float = 2.0  # Image decimation for faster processing
    quad_sigma: float = 0.0  # Gaussian blur sigma
    refine_edges: bool = True  # Refine tag edges
    decode_sharpening: float = 0.25  # Sharpening for decoding

    # Minimum decision margin for valid detection
    min_decision_margin: float = 30.0

    # Tag orientation - which tag axis points "up" in world coordinates
    # Options: "+z" (tag face up), "-z" (tag face down),
    #          "+y" (tag top up), "-y" (tag top down),
    #          "+x" (tag right up), "-x" (tag right down)
    # Default "+z" means tag is lying flat, facing upward (e.g., on floor/table)
    tag_up_axis: str = "+z"


@dataclass
class PhysicsConfig:
    """Configuration for physics calculations."""

    # Standard gravity (m/s²)
    gravity: float = 9.81

    # Whether to fix gravity during fitting or let it float
    fix_gravity: bool = True

    # Minimum number of points for fitting
    min_points_for_fit: int = 5

    # Maximum residual for outlier rejection (meters)
    max_residual_m: float = 0.1

    # Slow-motion factor: recording_fps / playback_fps
    # For normal speed video, this is 1.0
    # For 240fps recorded at 30fps playback, this is 8.0
    # Time is divided by this factor before fitting: real_time = playback_time / slowmo_factor
    slowmo_factor: float = 1.0


@dataclass
class AeroConfig:
    """Configuration for aerodynamic simulation and fitting.

    These are default/starting values for aerodynamic parameters.
    Actual values may be calibrated from trajectory data.
    """

    # Air density at sea level (kg/m³)
    air_density: float = 1.225

    # Ball mass (kg) - typical FRC game piece
    ball_mass_kg: float = 0.21

    # Default drag coefficient (Cd)
    # Typical range for spheres: 0.3 - 0.6
    default_drag_coefficient: float = 0.45

    # Default Magnus coefficient (Cm)
    # Typical range: 0.1 - 0.5
    default_magnus_coefficient: float = 0.2

    # Whether to use aerodynamic model (vs vacuum parabola)
    use_aero_model: bool = False

    # Whether to fit drag coefficient from trajectory
    fit_drag: bool = True

    # Whether to fit Magnus coefficient from trajectory
    fit_magnus: bool = True

    # Whether to fit spin rate from trajectory
    fit_spin: bool = True


@dataclass
class LauncherConfig:
    """Configuration for flywheel launcher model.

    These are default/starting values for launcher parameters.
    Actual values should be calibrated from trajectory data.
    """

    # Flywheel diameter (m) - 4 inches is common for FRC
    flywheel_diameter_m: float = 0.1016

    # Default velocity efficiency (v_ball / v_surface)
    # Typical range: 0.7 - 0.9
    default_velocity_efficiency: float = 0.8

    # Default spin transfer coefficient
    # Typical range: 0.2 - 0.5
    default_spin_transfer: float = 0.35

    # Hood contact angle (degrees)
    hood_contact_angle_deg: float = 90.0

    # Exit height above ground (m)
    exit_height_m: float = 0.5

    # Path to calibration file (if using pre-calibrated parameters)
    calibration_file: str = ""


@dataclass
class TrackingConfig:
    """Configuration for tracking."""

    # Maximum frame gap for interpolation
    max_interpolation_gap: int = 5

    # Maximum distance (meters) for nearest-neighbor association
    max_association_distance_m: float = 0.5

    # Minimum confidence threshold
    min_confidence: float = 0.5


@dataclass
class Config:
    """Main configuration container."""

    ball: BallConfig = field(default_factory=BallConfig)
    apriltag: AprilTagConfig = field(default_factory=AprilTagConfig)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    aero: AeroConfig = field(default_factory=AeroConfig)
    launcher: LauncherConfig = field(default_factory=LauncherConfig)


# Default configuration instance
DEFAULT_CONFIG = Config()
