"""Detection module for AprilTags and ball tracking."""
from .apriltag import AprilTagDetector
from .ball import BallDetector

__all__ = ["AprilTagDetector", "BallDetector"]
