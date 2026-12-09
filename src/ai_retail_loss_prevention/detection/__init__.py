"""Video object detection and tracking with a general pretrained YOLO model.

This module reports observable objects and their locations only. It does not
classify intent, determine whether a person is stealing, or perform face or
demographic analysis. Detection output is not an accusation and should be
reviewed by a person.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
from numpy.typing import NDArray
from ultralytics import YOLO


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """Pixel coordinates for a box, using (x1, y1, x2, y2) format."""

    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True, slots=True)
class ObjectDetection:
    """One model detection and its optional ByteTrack identity."""

    class_id: int
    class_name: str
    confidence: float
    bounding_box: BoundingBox
    track_id: int | None


@dataclass(frozen=True, slots=True)
class FrameDetections:
    """Detections for a single video frame (frame indices start at zero)."""

    frame_index: int
    detections: tuple[ObjectDetection, ...]


class VideoInputError(ValueError):
    """Raised when a video path cannot be opened or decoded."""


class VideoObjectDetector:
    """Detect and track general-purpose YOLO objects in a video.

    Args:
        model_name: Ultralytics model weights. ``yolov8n.pt`` is the small,
            general-purpose COCO pretrained model; it is not trained for
            shoplifting detection.
        confidence_threshold: Minimum confidence for returned detections.
        allowed_class_ids: Optional allow-list of model class IDs. When None,
            all classes supported by the model are returned.

    ByteTrack IDs are only meaningful within a video run. Create one detector
    per concurrently processed video. No event or intent analysis is performed.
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

        self.confidence_threshold = confidence_threshold
        self.allowed_class_ids = set(allowed_class_ids) if allowed_class_ids is not None else None
        self.model = YOLO(model_name)

    def detect_frame(self, frame: NDArray[np.uint8], frame_index: int = 0) -> FrameDetections:
        """Run YOLO + ByteTrack on one BGR frame and return structured results."""
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("frame must be a non-empty NumPy image")
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame must have shape (height, width, 3) in BGR format")
        if frame_index < 0:
            raise ValueError("frame_index cannot be negative")

        results = self.model.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=self.confidence_threshold,
            verbose=False,
        )
        if not results:
            return FrameDetections(frame_index=frame_index, detections=())

        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return FrameDetections(frame_index=frame_index, detections=())

        coordinates = boxes.xyxy.cpu().tolist()
        class_ids = boxes.cls.int().cpu().tolist()
        confidences = boxes.conf.cpu().tolist()
        track_ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(boxes)
        names = result.names

        detections: list[ObjectDetection] = []
        for xyxy, class_id, confidence, track_id in zip(
            coordinates, class_ids, confidences, track_ids, strict=True
        ):
            if self.allowed_class_ids is not None and class_id not in self.allowed_class_ids:
                continue
            detections.append(
                ObjectDetection(
                    class_id=class_id,
                    class_name=str(names[class_id]),
                    confidence=float(confidence),
                    bounding_box=BoundingBox(*(float(value) for value in xyxy)),
                    track_id=int(track_id) if track_id is not None else None,
                )
            )

        return FrameDetections(frame_index=frame_index, detections=tuple(detections))

    def detect_video(self, video_path: str | Path) -> Iterator[FrameDetections]:
        """Yield detections frame by frame without loading the full video in memory.

        Raises ``VideoInputError`` with a readable message if the path is
        missing, is not a file, cannot be opened, or contains no decodable
        frames. The capture is released even if inference raises an exception.
        """
        path = Path(video_path).expanduser()
        if not path.is_file():
            raise VideoInputError(f"Video file does not exist or is not a file: {path}")

        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            capture.release()
            raise VideoInputError(f"OpenCV could not open video: {path}")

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
