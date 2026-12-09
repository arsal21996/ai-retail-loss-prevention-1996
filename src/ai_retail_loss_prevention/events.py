"""Neutral, explainable event signals from tracked objects.

Rules describe observable spatial relationships only. Proximity is not evidence
of theft, suspicious intent, or any conclusion about a person. Events require
human review.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot

from .tracking import TrackedObject, TrackingResult


@dataclass(frozen=True, slots=True)
class EventRule:
    """Configurable class-pair proximity rule."""

    source_class: str = "person"
    target_class: str | None = None
    max_distance_pixels: float = 100.0
    min_duration_seconds: float = 0.0
    event_type: str = "person_object_proximity"

    def __post_init__(self) -> None:
        if not self.source_class.strip():
            raise ValueError("source_class cannot be empty")
        if self.target_class is not None and not self.target_class.strip():
            raise ValueError("target_class cannot be empty")
        if self.max_distance_pixels < 0:
            raise ValueError("max_distance_pixels cannot be negative")
        if self.min_duration_seconds < 0:
            raise ValueError("min_duration_seconds cannot be negative")
        if not self.event_type.strip():
            raise ValueError("event_type cannot be empty")


@dataclass(frozen=True, slots=True)
class EventSignal:
    """One neutral event signal on the video timeline."""

    event_type: str
    timestamp_seconds: float
    start_timestamp_seconds: float
    track_ids: tuple[int, int]
    explanation: str
    distance_pixels: float


@dataclass(slots=True)
class _Interaction:
    start_timestamp_seconds: float
    emitted: bool = False


def _center(obj: TrackedObject) -> tuple[float, float]:
    box = obj.bounding_box
    return ((box.x1 + box.x2) / 2.0, (box.y1 + box.y2) / 2.0)


def _distance(first: TrackedObject, second: TrackedObject) -> float:
    first_x, first_y = _center(first)
    second_x, second_y = _center(second)
    return hypot(first_x - second_x, first_y - second_y)


class EventAnalyzer:
    """Analyze tracked class pairs using configurable observable rules.

    Timestamps are video-relative: ``frame_index / fps``. A pair is continuous
    only while it remains within distance and both track IDs are present.
    Missing tracks or separation clear the interaction state. Each continuous
    interaction emits at most one signal per rule.
    """

    def __init__(
        self,
        fps: float,
        rules: tuple[EventRule, ...] | list[EventRule],
    ) -> None:
        if fps <= 0:
            raise ValueError("fps must be greater than zero")
        if not rules:
            raise ValueError("at least one event rule is required")
        self.fps = float(fps)
        self.rules = tuple(rules)
        self._active: dict[tuple[int, int, int], _Interaction] = {}
        self._last_frame_index = -1

    def reset(self) -> None:
        """Clear interaction state before analyzing another video."""
        self._active.clear()
        self._last_frame_index = -1

    def process(self, frame: TrackingResult) -> tuple[EventSignal, ...]:
        """Analyze one tracked frame and return newly qualified signals."""
        if frame.frame_index < 0:
            raise ValueError("frame_index cannot be negative")
        if frame.frame_index <= self._last_frame_index:
            raise ValueError("TrackingResult frames must be processed in increasing order")

        now = frame.frame_index / self.fps
        identified = [obj for obj in frame.objects if obj.track_id is not None]
        observed: dict[
            tuple[int, int, int],
            tuple[TrackedObject, TrackedObject, float],
        ] = {}

        for rule_index, rule in enumerate(self.rules):
            sources = [obj for obj in identified if obj.class_name == rule.source_class]
            targets = [
                obj
                for obj in identified
                if obj.class_name != rule.source_class
                and (rule.target_class is None or obj.class_name == rule.target_class)
            ]

            for source in sources:
                for target in targets:
                    source_id = source.track_id
                    target_id = target.track_id
                    if source_id is None or target_id is None or source_id == target_id:
                        continue

                    distance = _distance(source, target)
                    if distance <= rule.max_distance_pixels:
                        key = (rule_index, source_id, target_id)
                        observed[key] = (source, target, distance)

        # Separation or missing tracks end continuous interaction states.
        for key in tuple(self._active):
            if key not in observed:
                del self._active[key]

        signals: list[EventSignal] = []
        for key, (source, target, distance) in observed.items():
            rule_index, source_id, target_id = key
            interaction = self._active.get(key)
            if interaction is None:
                interaction = _Interaction(start_timestamp_seconds=now)
                self._active[key] = interaction

            rule = self.rules[rule_index]
            duration = now - interaction.start_timestamp_seconds

            if not interaction.emitted and duration >= rule.min_duration_seconds:
                signals.append(
                    EventSignal(
                        event_type=rule.event_type,
                        timestamp_seconds=now,
                        start_timestamp_seconds=interaction.start_timestamp_seconds,
                        track_ids=(source_id, target_id),
                        explanation=(
                            f"A {source.class_name} (track {source_id}) and a "
                            f"{target.class_name} (track {target_id}) were observed "
                            f"{distance:.1f} pixels apart for {duration:.2f} seconds. "
                            "This is a spatial observation only and requires human review; "
                            "it does not indicate intent or wrongdoing."
                        ),
                        distance_pixels=distance,
                    )
                )
                interaction.emitted = True

        self._last_frame_index = frame.frame_index
        return tuple(signals)
