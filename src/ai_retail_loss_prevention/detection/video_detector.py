"""Object detection and tracking for video inputs."""

from .video_detector import (
    BoundingBox,
    FrameDetections,
    ObjectDetection,
    VideoInputError,
    VideoObjectDetector,
)

__all__ = [
    "BoundingBox",
    "FrameDetections",
    "ObjectDetection",
    "VideoInputError",
    "VideoObjectDetector",
]
