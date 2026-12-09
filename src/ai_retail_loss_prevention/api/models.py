"""Pydantic response models for the HTTP API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


JobStatus = Literal["queued", "processing", "completed", "failed"]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class JobAcceptedResponse(BaseModel):
    job_id: str
    status: JobStatus
    message: str


class ProcessingResultResponse(BaseModel):
    job_id: str
    status: JobStatus
    frames_written: int | None = None
    inference_frames: int | None = None
    event_count: int | None = None
    annotated_video_available: bool = False
    events_csv_available: bool = False
    error: str | None = None


class EventResponse(BaseModel):
    job_id: str
    event_type: str
    timestamp_seconds: float
    start_timestamp_seconds: float
    track_ids: list[int] = Field(min_length=2, max_length=2)
    distance_pixels: float
    explanation: str
    human_review_required: Literal[True] = True


class EventsResponse(BaseModel):
    events: list[EventResponse]


class ResultsResponse(BaseModel):
    results: list[ProcessingResultResponse]
