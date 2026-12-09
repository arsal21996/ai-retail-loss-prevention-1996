from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from ai_retail_loss_prevention.detection.tracking import (
    BoundingBox,
    ByteTrackTracker,
    TrackingResult,
)


class FakeBoxes:
    """Small stand-in for Ultralytics' Boxes result, backed by NumPy arrays."""

    def __init__(self, rows: list[tuple[list[float], int, float, int | None]]) -> None:
        self.xyxy = np.asarray([row[0] for row in rows], dtype=float).reshape((-1, 4))
        self.cls = np.asarray([row[1] for row in rows], dtype=int)
        self.conf = np.asarray([row[2] for row in rows], dtype=float)
        ids = [row[3] for row in rows]
        self.id = np.asarray(ids, dtype=int) if rows and all(i is not None for i in ids) else None
        self._length = len(rows)

    def __len__(self) -> int:
        return self._length


class FakeModel:
    def __init__(self, results: list[object]) -> None:
        self._results = iter(results)
        self.calls: list[dict[str, object]] = []
        self.predictor = None

    def track(self, **kwargs: object) -> list[object]:
        self.calls.append(kwargs)
        return [next(self._results)]


def result(rows: list[tuple[list[float], int, float, int | None]]) -> object:
    return SimpleNamespace(boxes=FakeBoxes(rows), names={0: "person", 24: "backpack"})


def test_same_object_keeps_track_id_across_consecutive_frames() -> None:
    model = FakeModel(
        [
            result([([10, 10, 40, 60], 0, 0.91, 7)]),
            result([([12, 11, 42, 61], 0, 0.89, 7)]),
        ]
    )
    tracker = ByteTrackTracker(model)
    frame = np.zeros((80, 80, 3), dtype=np.uint8)

    first = tracker.track_frame(frame, frame_index=0)
    second = tracker.track_frame(frame, frame_index=1)

    assert first.objects[0].track_id == second.objects[0].track_id == 7
    assert second.objects[0].bounding_box == BoundingBox(12.0, 11.0, 42.0, 61.0)
    assert [call["persist"] for call in model.calls] == [True, True]
    assert [call["tracker"] for call in model.calls] == ["bytetrack.yaml"] * 2


def test_entering_and_leaving_objects_are_returned_only_when_detected() -> None:
    model = FakeModel(
        [
            result([([0, 0, 10, 20], 0, 0.9, 3)]),
            result([([1, 0, 11, 20], 0, 0.9, 3), ([50, 5, 65, 30], 24, 0.8, 8)]),
            result([]),
        ]
    )
    tracker = ByteTrackTracker(model)
    frame = np.zeros((80, 80, 3), dtype=np.uint8)

    first, second, third = [tracker.track_frame(frame, i) for i in range(3)]

    assert [obj.track_id for obj in first.objects] == [3]
    assert [obj.track_id for obj in second.objects] == [3, 8]
    assert third.objects == ()
    assert [obj.class_name for obj in second.objects] == ["person", "backpack"]


def test_missing_track_ids_are_preserved_as_none() -> None:
    tracker = ByteTrackTracker(FakeModel([result([([2, 3, 12, 20], 0, 0.7, None)])]))
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    tracked = tracker.track_frame(frame)

    assert tracked.objects[0].track_id is None


def test_class_filter_and_empty_backend_results() -> None:
    model = FakeModel([result([([0, 0, 10, 10], 0, 0.9, 1), ([2, 2, 9, 9], 24, 0.8, 2)]), []])
    tracker = ByteTrackTracker(model, allowed_class_ids={24})
    frame = np.zeros((16, 16, 3), dtype=np.uint8)

    filtered = tracker.track_frame(frame, frame_index=4)
    empty = tracker.track_frame(frame, frame_index=5)

    assert [obj.class_id for obj in filtered.objects] == [24]
    assert filtered.frame_index == 4
    assert empty == TrackingResult(frame_index=5, objects=())


def test_reset_drops_predictor_so_new_video_gets_fresh_tracker_state() -> None:
    model = FakeModel([])
    model.predictor = object()
    tracker = ByteTrackTracker(model)

    tracker.reset()

    assert model.predictor is None


def test_invalid_frame_is_rejected() -> None:
    tracker = ByteTrackTracker(FakeModel([]))

    with pytest.raises(ValueError, match="non-empty"):
        tracker.track_frame(np.empty((0, 0, 3), dtype=np.uint8))
