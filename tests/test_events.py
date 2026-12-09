from __future__ import annotations

import pytest

from ai_retail_loss_prevention.detection.events import EventAnalyzer, EventRule
from ai_retail_loss_prevention.detection.tracking import (
    BoundingBox,
    TrackedObject,
    TrackingResult,
)


def tracked(
    track_id: int | None,
    class_name: str,
    x: float,
    y: float = 0.0,
    width: float = 10.0,
    height: float = 10.0,
) -> TrackedObject:
    return TrackedObject(
        class_id=0 if class_name == "person" else 24,
        class_name=class_name,
        confidence=0.9,
        bounding_box=BoundingBox(x, y, x + width, y + height),
        track_id=track_id,
    )


def frame(index: int, *objects: TrackedObject) -> TrackingResult:
    return TrackingResult(frame_index=index, objects=tuple(objects))


def test_normal_situation_outside_proximity_emits_nothing() -> None:
    analyzer = EventAnalyzer(
        fps=10,
        rules=[EventRule(target_class="backpack", max_distance_pixels=20)],
    )

    signals = analyzer.process(
        frame(0, tracked(1, "person", 0), tracked(2, "backpack", 100))
    )

    assert signals == ()


def test_missing_track_id_is_ignored_and_breaks_continuity() -> None:
    analyzer = EventAnalyzer(
        fps=10,
        rules=[EventRule(target_class="backpack", max_distance_pixels=30, min_duration_seconds=0.2)],
    )

    assert analyzer.process(frame(0, tracked(1, "person", 0), tracked(2, "backpack", 10))) == ()
    assert analyzer.process(frame(1, tracked(1, "person", 0), tracked(None, "backpack", 10))) == ()
    assert analyzer.process(frame(2, tracked(1, "person", 0), tracked(2, "backpack", 10))) == ()
    signals = analyzer.process(frame(4, tracked(1, "person", 0), tracked(2, "backpack", 10)))

    assert len(signals) == 1
    assert signals[0].start_timestamp_seconds == pytest.approx(0.2)
    assert signals[0].timestamp_seconds == pytest.approx(0.4)


def test_short_interaction_does_not_meet_minimum_duration() -> None:
    analyzer = EventAnalyzer(
        fps=10,
        rules=[EventRule(target_class="backpack", max_distance_pixels=30, min_duration_seconds=0.5)],
    )

    assert analyzer.process(frame(0, tracked(1, "person", 0), tracked(2, "backpack", 10))) == ()
    assert analyzer.process(frame(2, tracked(1, "person", 0), tracked(2, "backpack", 10))) == ()
    # The pair separates before reaching the configured 0.5 second duration.
    assert analyzer.process(frame(3, tracked(1, "person", 0), tracked(2, "backpack", 100))) == ()
    assert analyzer.process(frame(8, tracked(1, "person", 0), tracked(2, "backpack", 10))) == ()


def test_sustained_interaction_emits_once_with_explanation_and_track_ids() -> None:
    analyzer = EventAnalyzer(
        fps=10,
        rules=[
            EventRule(
                target_class="backpack",
                max_distance_pixels=30,
                min_duration_seconds=0.2,
                event_type="sustained_object_interaction",
            )
        ],
    )

    assert analyzer.process(frame(0, tracked(11, "person", 0), tracked(29, "backpack", 10))) == ()
    assert analyzer.process(frame(1, tracked(11, "person", 1), tracked(29, "backpack", 11))) == ()
    emitted = analyzer.process(frame(2, tracked(11, "person", 2), tracked(29, "backpack", 12)))
    continued = analyzer.process(frame(5, tracked(11, "person", 3), tracked(29, "backpack", 13)))

    assert len(emitted) == 1
    signal = emitted[0]
    assert signal.event_type == "sustained_object_interaction"
    assert signal.track_ids == (11, 29)
    assert signal.timestamp_seconds == pytest.approx(0.2)
    assert signal.start_timestamp_seconds == pytest.approx(0.0)
    assert signal.distance_pixels > 0
    assert "human review" in signal.explanation
    assert "does not indicate intent or wrongdoing" in signal.explanation
    assert continued == ()


def test_track_disappearance_ends_event_and_new_interaction_can_emit_again() -> None:
    analyzer = EventAnalyzer(
        fps=1,
        rules=[EventRule(target_class="backpack", max_distance_pixels=30, min_duration_seconds=1)],
    )
    near = (tracked(1, "person", 0), tracked(2, "backpack", 10))

    analyzer.process(frame(0, *near))
    first = analyzer.process(frame(1, *near))
    analyzer.process(frame(2, tracked(1, "person", 0)))
    analyzer.process(frame(3, *near))
    second = analyzer.process(frame(4, *near))

    assert len(first) == len(second) == 1
    assert first[0].track_ids == second[0].track_ids == (1, 2)


def test_frames_must_be_processed_in_increasing_order() -> None:
    analyzer = EventAnalyzer(fps=10, rules=[EventRule()])
    analyzer.process(frame(2))

    with pytest.raises(ValueError, match="increasing order"):
        analyzer.process(frame(2))
