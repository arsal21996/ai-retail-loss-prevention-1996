"""ByteTrack-backed multi-object tracking for YOLO video detections.

This module only associates observable object detections between frames. It does
not analyze events, infer intent, or identify people beyond the detector's
ordinary object-class output. Tracking IDs are temporary video-level labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """Pixel coordinates in (x1, y1, x2, y2) format."""

    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True, slots=True)
class TrackedObject:
    """A detected object and its optional temporary tracking identity."""

    class_id: int
    class_name: str
    confidence: float
    bounding_box: BoundingBox
    track_id: int | None


@dataclass(frozen=True, slots=True)
class TrackingResult:
    """Tracked objects observed in one frame; frame indices start at zero."""

    frame_index: int
    objects: tuple[TrackedObject, ...]


def _as_list(value: Any) -> list[Any]:
    """Convert a NumPy/PyTorch value to a Python list without requiring torch."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "tolist"):
        return value.tolist()
    return list(value)


class ByteTrackTracker:
    """Run Ultralytics ByteTrack and normalize its outputs for application use.

    The tracker backend performs temporal association, so a continuing object
    generally retains its ID instead of becoming a new object on every frame.
    ByteTrack also handles short gaps and objects entering/leaving the view;
    IDs can change after a track expires or objects are occluded. IDs are only
    meaningful within one video and are not identity or intent labels.

    ``model`` is injected to keep this class independently testable without
    loading or downloading model weights.
    """

    def __init__(
        self,
        model: Any,
        confidence_threshold: float = 0.25,
        allowed_class_ids: set[int] | None = None,
        tracker_config: str = "bytetrack.yaml",
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")
        if allowed_class_ids is not None and any(class_id < 0 for class_id in allowed_class_ids):
            raise ValueError("allowed_class_ids cannot contain negative values")
        if not tracker_config:
            raise ValueError("tracker_config cannot be empty")

        self._model = model
        self._confidence_threshold = confidence_threshold
        self._allowed_class_ids = set(allowed_class_ids) if allowed_class_ids is not None else None
        self._tracker_config = tracker_config

    def reset(self) -> None:
        """Start a fresh video tracking session while retaining loaded weights.

        Ultralytics stores persistent tracker state on its predictor. Dropping
        that predictor makes the next ``track`` call initialize fresh ByteTrack
        state, preventing IDs from leaking between videos processed by this
        detector instance. Models without a predictor (e.g. test doubles) need
        no reset action.
        """
        if getattr(self._model, "predictor", None) is not None:
            self._model.predictor = None

    def track_frame(
        self, frame: NDArray[np.uint8], frame_index: int = 0
    ) -> TrackingResult:
        """Detect objects in a BGR image and associate them with active tracks."""
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("frame must be a non-empty NumPy image")
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame must have shape (height, width, 3) in BGR format")
        if frame_index < 0:
            raise ValueError("frame_index cannot be negative")

        results = self._model.track(
            source=frame,
            persist=True,
            tracker=self._tracker_config,
            conf=self._confidence_threshold,
            verbose=False,
        )
        if not results:
            return TrackingResult(frame_index, ())

        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return TrackingResult(frame_index, ())

        coordinates = _as_list(boxes.xyxy)
        class_ids = _as_list(boxes.cls)
        confidences = _as_list(boxes.conf)
        raw_ids = boxes.id
        track_ids = _as_list(raw_ids) if raw_ids is not None else [None] * len(boxes)
        names = result.names

        objects: list[TrackedObject] = []
        for xyxy, raw_class_id, raw_confidence, raw_track_id in zip(
            coordinates, class_ids, confidences, track_ids, strict=True
        ):
            class_id = int(raw_class_id)
            if self._allowed_class_ids is not None and class_id not in self._allowed_class_ids:
                continue
            objects.append(
                TrackedObject(
                    class_id=class_id,
                    class_name=str(names[class_id]),
                    confidence=float(raw_confidence),
                    bounding_box=BoundingBox(*(float(value) for value in xyxy)),
                    track_id=int(raw_track_id) if raw_track_id is not None else None,
                )
            )

        return TrackingResult(frame_index, tuple(objects))
