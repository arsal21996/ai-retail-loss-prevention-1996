"""Video object detection and tracking with a general pretrained YOLO model.

This module reports observable objects and their locations only. It does not
classify intent, determine whether a person is stealing, or perform face or
demographic analysis. Detection output is not an accusation and should be
reviewed by a person.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
from numpy.typing import NDArray
from ultralytics import YOLO

from .tracking import ByteTrackTracker, BoundingBox, TrackedObject, TrackingResult

# Backwards-compatible names from the initial detector implementation.
ObjectDetection = TrackedObject
FrameDetections = TrackingResult


class VideoInputError(ValueError):
    """Raised when a video path cannot be opened or decoded."""


class VideoObjectDetector:
    """Detect general-purpose pretrained YOLO objects and track them with ByteTrack.

    ``yolov8n.pt`` is a lightweight general-purpose COCO model, not a model
    trained for shoplifting detection. Track IDs are temporary and video-local.
    This class performs no event or intent analysis.
    """

    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        confidence_threshold: float = 0.25,
        allowed_class_ids: set[int] | None = None,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")
        if allowed_class_ids is not None and any(class_id < 0 for class_id in allowed_class_ids):
            raise ValueError("allowed_class_ids cannot contain negative values")

        self.model = YOLO(model_name)
        self.tracker = ByteTrackTracker(
            model=self.model,
            confidence_threshold=confidence_threshold,
            allowed_class_ids=allowed_class_ids,
        )

    def detect_frame(self, frame: NDArray[np.uint8], frame_index: int = 0) -> TrackingResult:
        """Run detection and temporal association on one BGR frame."""
        return self.tracker.track_frame(frame, frame_index=frame_index)

    def detect_video(self, video_path: str | Path) -> Iterator[TrackingResult]:
        """Yield tracked detections frame by frame without loading the full video.

        Raises ``VideoInputError`` for missing, unreadable, or empty video files.
        The capture is released even when inference fails or iteration stops.
        """
        path = Path(video_path).expanduser()
        if not path.is_file():
            raise VideoInputError(f"Video file does not exist or is not a file: {path}")

        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            capture.release()
            raise VideoInputError(f"OpenCV could not open video: {path}")

        self.tracker.reset()
        decoded_frame = False
        try:
            frame_index = 0
            while True:
                success, frame = capture.read()
                if not success:
                    break
                decoded_frame = True
                yield self.detect_frame(frame, frame_index=frame_index)
                frame_index += 1
        finally:
            capture.release()

        if not decoded_frame:
            raise VideoInputError(f"Video contains no decodable frames: {path}")
