"""Detection module for AprilTags and ball tracking."""
from .apriltag import AprilTagDetector
from .ball import (
    BallDetector,
    BallDetection,
    DetectionDebugInfo,
    CandidateInfo,
    RejectionReason,
)

__all__ = [
    "AprilTagDetector",
    "BallDetector",
    "BallDetection",
    "DetectionDebugInfo",
    "CandidateInfo",
    "RejectionReason",
]
