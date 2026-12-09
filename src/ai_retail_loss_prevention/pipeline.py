"""Modular OpenCV video processing, annotation, and event export pipeline."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from .detection.tracking import TrackingResult
from .detection.video_detector import VideoObjectDetector
from .events import EventAnalyzer, EventSignal

SUPPORTED_VIDEO_FORMATS = frozenset({".mp4", ".avi", ".mov", ".mkv", ".m4v"})


class VideoProcessingError(RuntimeError):
    """Base error for readable video pipeline failures."""


class UnsupportedVideoFormatError(VideoProcessingError):
    """Raised when input or output extension is not supported by the pipeline."""


class _Detector(Protocol):
    def detect_frame(self, frame: NDArray[np.uint8], frame_index: int = 0) -> TrackingResult: ...


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """Processing settings; larger frame strides trade tracking detail for speed.

    ``frame_stride=1`` analyzes every frame. Larger values run inference and
    event analysis less frequently; intermediate frames are still written and
    annotated with the most recent detections. Sparse inference can reduce
    tracking continuity and should be validated against representative footage.
    """

    frame_stride: int = 1
    output_fourcc: str = "mp4v"
    draw_confidence: bool = True

    def __post_init__(self) -> None:
        if self.frame_stride < 1:
            raise ValueError("frame_stride must be at least 1")
        if len(self.output_fourcc) != 4:
            raise ValueError("output_fourcc must contain exactly four characters")


@dataclass(frozen=True, slots=True)
class PipelineSummary:
    input_path: Path
    annotated_video_path: Path
    events_csv_path: Path
    frames_written: int
    inference_frames: int
    event_count: int


class VideoProcessingPipeline:
    """Connect frame reading, detection/tracking, event analysis, and exports.

    Dependencies are injectable so tests can use fake detectors and event
    analyzers without model downloads. Event records contain observable signals
    only and are not conclusions about intent or wrongdoing.
    """

    def __init__(
        self,
        detector: _Detector | None = None,
        event_analyzer: EventAnalyzer | None = None,
        config: PipelineConfig | None = None,
    ) -> None:
        self.detector = detector or VideoObjectDetector()
        self.event_analyzer = event_analyzer
        self.config = config or PipelineConfig()

    def process_video(
        self,
        input_path: str | Path,
        annotated_video_path: str | Path,
        events_csv_path: str | Path,
    ) -> PipelineSummary:
        """Process a video and write an annotated video plus event CSV.

        Unsupported extensions, unreadable videos, invalid metadata, writer
        initialization failures, and inference/export errors raise
        ``VideoProcessingError`` subclasses with context. Resources are always
        released. The supported formats are MP4, AVI, MOV, MKV, and M4V, subject
        to the codecs available in the local OpenCV build.
        """
        source = Path(input_path).expanduser()
        video_output = Path(annotated_video_path).expanduser()
        csv_output = Path(events_csv_path).expanduser()
        self._validate_paths(source, video_output, csv_output)

        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            capture.release()
            raise VideoProcessingError(f"OpenCV could not open input video: {source}")

        writer = None
        frame_count = inference_count = 0
        event_rows: list[EventSignal] = []
        last_tracking: TrackingResult | None = None
        try:
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if not np.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
                raise VideoProcessingError("Input video has invalid FPS or frame dimensions")

            video_output.parent.mkdir(parents=True, exist_ok=True)
            csv_output.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*self.config.output_fourcc)
            writer = cv2.VideoWriter(str(video_output), fourcc, fps, (width, height))
            if not writer.isOpened():
                raise VideoProcessingError(
                    f"OpenCV could not initialize output writer: {video_output}. "
                    "Check the output extension and installed codecs."
                )

            if self.event_analyzer is not None:
                # Use source video timing rather than a stale caller-provided FPS.
                self.event_analyzer.fps = fps
                self.event_analyzer.reset()
            tracker = getattr(self.detector, "tracker", None)
            if tracker is not None and hasattr(tracker, "reset"):
                tracker.reset()

            while True:
                success, frame = capture.read()
                if not success:
                    break
                if frame is None or frame.shape[:2] != (height, width):
                    raise VideoProcessingError(
                        f"Decoded frame {frame_count} has invalid dimensions"
                    )

                new_signals: tuple[EventSignal, ...] = ()
                if frame_count % self.config.frame_stride == 0:
                    last_tracking = self.detector.detect_frame(frame, frame_index=frame_count)
                    inference_count += 1
                    if self.event_analyzer is not None:
                        new_signals = self.event_analyzer.process(last_tracking)
                        event_rows.extend(new_signals)

                annotated = self._annotate(frame, last_tracking, new_signals)
                writer.write(annotated)
                frame_count += 1

            if frame_count == 0:
                raise VideoProcessingError(f"Input video contains no decodable frames: {source}")

            self._write_csv(csv_output, event_rows)
            return PipelineSummary(
                input_path=source,
                annotated_video_path=video_output,
                events_csv_path=csv_output,
                frames_written=frame_count,
                inference_frames=inference_count,
                event_count=len(event_rows),
            )
        except VideoProcessingError:
            raise
        except Exception as exc:
            raise VideoProcessingError(f"Video processing failed for {source}: {exc}") from exc
        finally:
            capture.release()
            if writer is not None:
                writer.release()

    def _validate_paths(self, source: Path, video_output: Path, csv_output: Path) -> None:
        if not source.is_file():
            raise VideoProcessingError(f"Input video does not exist or is not a file: {source}")
        if source.suffix.lower() not in SUPPORTED_VIDEO_FORMATS:
            raise UnsupportedVideoFormatError(
                f"Unsupported input format '{source.suffix}'. Supported: "
                f"{', '.join(sorted(SUPPORTED_VIDEO_FORMATS))}"
            )
        if video_output.suffix.lower() not in SUPPORTED_VIDEO_FORMATS:
            raise UnsupportedVideoFormatError(
                f"Unsupported output format '{video_output.suffix}'. Supported: "
                f"{', '.join(sorted(SUPPORTED_VIDEO_FORMATS))}"
            )
        if csv_output.suffix.lower() != ".csv":
            raise UnsupportedVideoFormatError("Event export path must use the .csv extension")
        try:
            if source.resolve() in {video_output.resolve(), csv_output.resolve()}:
                raise VideoProcessingError("Input and output paths must be different")
        except OSError as exc:
            raise VideoProcessingError(f"Could not resolve input/output paths: {exc}") from exc

    def _annotate(
        self,
        frame: NDArray[np.uint8],
        tracking: TrackingResult | None,
        signals: tuple[EventSignal, ...],
    ) -> NDArray[np.uint8]:
        canvas = frame.copy()
        if tracking is not None:
            for obj in tracking.objects:
                box = obj.bounding_box
                top_left = (int(round(box.x1)), int(round(box.y1)))
                bottom_right = (int(round(box.x2)), int(round(box.y2)))
                cv2.rectangle(canvas, top_left, bottom_right, (40, 210, 80), 2)
                label = f"{obj.class_name}"
                if obj.track_id is not None:
                    label += f" | ID {obj.track_id}"
                if self.config.draw_confidence:
                    label += f" | {obj.confidence:.2f}"
                cv2.putText(
                    canvas,
                    label,
                    (top_left[0], max(18, top_left[1] - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (40, 210, 80),
                    2,
                    cv2.LINE_AA,
                )

        # Show newly emitted, neutral signals only; no risk/suspicion score.
        for index, signal in enumerate(signals):
            text = f"REVIEW: {signal.event_type} | tracks {signal.track_ids[0]}, {signal.track_ids[1]}"
            cv2.putText(
                canvas,
                text[:110],
                (12, 24 + index * 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 190, 255),
                2,
                cv2.LINE_AA,
            )
        return canvas

    @staticmethod
    def _write_csv(path: Path, signals: list[EventSignal]) -> None:
        with path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=[
                    "event_type",
                    "timestamp_seconds",
                    "start_timestamp_seconds",
                    "track_ids",
                    "distance_pixels",
                    "explanation",
                    "human_review_required",
                ],
            )
            writer.writeheader()
            for signal in signals:
                writer.writerow(
                    {
                        "event_type": signal.event_type,
                        "timestamp_seconds": f"{signal.timestamp_seconds:.3f}",
                        "start_timestamp_seconds": f"{signal.start_timestamp_seconds:.3f}",
                        "track_ids": ";".join(str(track_id) for track_id in signal.track_ids),
                        "distance_pixels": f"{signal.distance_pixels:.2f}",
                        "explanation": signal.explanation,
                        "human_review_required": "true",
                    }
                )
