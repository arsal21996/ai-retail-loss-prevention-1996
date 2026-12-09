"""Video object detection and tracking for human-reviewed workflows."""

from .events import EventAnalyzer, EventRule, EventSignal
from .tracking import (
    BoundingBox,
    ByteTrackTracker,
    TrackedObject,
    TrackingResult,
)

# Backward-compatible exports for the existing detector module.
from .video_detector import (
    FrameDetections,
    ObjectDetection,
    VideoInputError,
    VideoObjectDetector,
)

__all__ = [
    "BoundingBox",
    "ByteTrackTracker",
    "EventAnalyzer",
    "EventRule",
    "EventSignal",
    "FrameDetections",
    "ObjectDetection",
    "TrackedObject",
    "TrackingResult",
    "VideoInputError",
    "VideoObjectDetector",
]
