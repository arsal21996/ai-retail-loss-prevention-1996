"""Job orchestration and in-memory result storage for the API."""

from __future__ import annotations

import csv
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ..events import EventAnalyzer, EventRule
from ..pipeline import PipelineSummary, VideoProcessingPipeline


@dataclass(slots=True)
class JobRecord:
    job_id: str
    status: str
    input_path: Path
    video_path: Path
    csv_path: Path
    frames_written: int | None = None
    inference_frames: int | None = None
    event_count: int | None = None
    error: str | None = None


class ProcessingService:
    """Manage queued work and keep internal filesystem paths out of responses.

    This prototype uses process-local memory for job metadata and event records;
    restarting the API clears those records. Use a persistent queue/database for
    multi-worker or production deployments.
    """

    def __init__(
        self,
        storage_dir: Path | str,
        pipeline_factory: Callable[[], VideoProcessingPipeline] | None = None,
    ) -> None:
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.pipeline_factory = pipeline_factory or self._default_pipeline
        self._jobs: dict[str, JobRecord] = {}
        self._events: dict[str, list[dict[str, object]]] = {}
        self._lock = threading.RLock()

    @staticmethod
    def _default_pipeline() -> VideoProcessingPipeline:
        analyzer = EventAnalyzer(
            fps=30.0,
            rules=[
                EventRule(
                    target_class=None,
                    max_distance_pixels=80.0,
                    min_duration_seconds=1.0,
                    event_type="sustained_object_interaction",
                )
            ],
        )
        return VideoProcessingPipeline(event_analyzer=analyzer)

    def enqueue(self, filename: str, upload_path: Path) -> JobRecord:
        """Register a validated upload and allocate opaque job-scoped outputs."""
        job_id = uuid.uuid4().hex
        job_dir = self.storage_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=False)
        stored_input = job_dir / f"input{Path(filename).suffix.lower()}"
        upload_path.replace(stored_input)
        record = JobRecord(
            job_id=job_id,
            status="queued",
            input_path=stored_input,
            video_path=job_dir / "annotated.mp4",
            csv_path=job_dir / "events.csv",
        )
        with self._lock:
            self._jobs[job_id] = record
            self._events[job_id] = []
        return record

    def process(self, job_id: str) -> None:
        """Run one queued job; background exceptions are recorded, not exposed."""
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None or record.status != "queued":
                return
            record.status = "processing"

        try:
            summary: PipelineSummary = self.pipeline_factory().process_video(
                record.input_path, record.video_path, record.csv_path
            )
            event_rows = self._read_events(job_id, record.csv_path)
            with self._lock:
                record.status = "completed"
                record.frames_written = summary.frames_written
                record.inference_frames = summary.inference_frames
                record.event_count = summary.event_count
                self._events[job_id] = event_rows
        except Exception:
            # Do not expose exception text: it can contain local paths or details.
            with self._lock:
                record.status = "failed"
                record.error = "Video processing failed. Check the video and try again."

    def get_job(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self) -> list[JobRecord]:
        with self._lock:
            return list(self._jobs.values())

    def list_events(self, job_id: str | None = None) -> list[dict[str, object]]:
        with self._lock:
            if job_id is not None:
                return list(self._events.get(job_id, []))
            return [event for rows in self._events.values() for event in rows]

    def _read_events(self, job_id: str, path: Path) -> list[dict[str, object]]:
        if not path.is_file():
            return []
        rows: list[dict[str, object]] = []
        with path.open(newline="", encoding="utf-8") as source:
            for row in csv.DictReader(source):
                try:
                    track_ids = [int(value) for value in row["track_ids"].split(";")]
                    if len(track_ids) != 2:
                        continue
                    rows.append(
                        {
                            "job_id": job_id,
                            "event_type": row["event_type"],
                            "timestamp_seconds": float(row["timestamp_seconds"]),
                            "start_timestamp_seconds": float(row["start_timestamp_seconds"]),
                            "track_ids": track_ids,
                            "distance_pixels": float(row["distance_pixels"]),
                            "explanation": row["explanation"],
                            "human_review_required": True,
                        }
                    )
                except (KeyError, TypeError, ValueError):
                    # Ignore malformed records instead of failing the whole API job.
                    continue
        return rows
