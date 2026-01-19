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


# Default configuration instance
DEFAULT_CONFIG = Config()
