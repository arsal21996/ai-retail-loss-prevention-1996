from __future__ import annotations

import csv
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ai_retail_loss_prevention.api.app import create_app
from ai_retail_loss_prevention.api.service import ProcessingService
from ai_retail_loss_prevention.pipeline import PipelineSummary


class FakePipeline:
    def process_video(self, input_path: Path, video_path: Path, csv_path: Path) -> PipelineSummary:
        assert input_path.is_file()
        video_path.write_bytes(b"mock annotated output")
        with csv_path.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(
                output,
                fieldnames=[
                    "event_type", "timestamp_seconds", "start_timestamp_seconds",
                    "track_ids", "distance_pixels", "explanation", "human_review_required",
                ],
            )
            writer.writeheader()
            writer.writerow({
                "event_type": "person_object_proximity",
                "timestamp_seconds": "1.5",
                "start_timestamp_seconds": "1.0",
                "track_ids": "3;8",
                "distance_pixels": "42.0",
                "explanation": "Observable proximity; human review required.",
                "human_review_required": "true",
            })
        return PipelineSummary(input_path, video_path, csv_path, 20, 20, 1)


def client_for(tmp_path: Path) -> TestClient:
    service = ProcessingService(tmp_path / "storage", pipeline_factory=FakePipeline)  # type: ignore[arg-type]
    return TestClient(create_app(service))


def test_health_endpoint(tmp_path: Path) -> None:
    response = client_for(tmp_path).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_upload_process_results_and_events(tmp_path: Path) -> None:
    client = client_for(tmp_path)
    accepted = client.post(
        "/process-video",
        files={"file": ("sample.mp4", b"video-data", "video/mp4")},
    )
    assert accepted.status_code == 202
    job_id = accepted.json()["job_id"]
    assert accepted.json()["status"] == "queued"

    # Starlette's TestClient executes BackgroundTasks before returning.
    result_response = client.get("/results")
    result = result_response.json()["results"][0]
    assert result_response.status_code == 200
    assert result["job_id"] == job_id
    assert result["status"] == "completed"
    assert result["event_count"] == 1
    assert result["annotated_video_available"] is True
    assert "input_path" not in result and "video_path" not in result

    events = client.get("/events", params={"job_id": job_id})
    assert events.status_code == 200
    event = events.json()["events"][0]
    assert event["event_type"] == "person_object_proximity"
    assert event["track_ids"] == [3, 8]
    assert event["human_review_required"] is True


def test_upload_rejects_unsupported_format_and_invalid_mime(tmp_path: Path) -> None:
    client = client_for(tmp_path)
    bad_extension = client.post(
        "/process-video", files={"file": ("sample.wmv", b"data", "video/x-ms-wmv")}
    )
    bad_mime = client.post(
        "/process-video", files={"file": ("sample.mp4", b"data", "text/plain")}
    )
    assert bad_extension.status_code == 415
    assert bad_mime.status_code == 415


def test_empty_file_and_unknown_job_return_meaningful_errors(tmp_path: Path) -> None:
    client = client_for(tmp_path)
    empty = client.post("/process-video", files={"file": ("empty.mp4", b"", "video/mp4")})
    unknown_events = client.get("/events", params={"job_id": "unknown"})
    assert empty.status_code == 400
    assert unknown_events.status_code == 404


def test_processing_failure_is_sanitized(tmp_path: Path) -> None:
    class FailingPipeline:
        def process_video(self, *_args: object) -> None:
            raise RuntimeError("secret /private/path/video.mp4")

    service = ProcessingService(tmp_path / "storage", pipeline_factory=FailingPipeline)  # type: ignore[arg-type]
    client = TestClient(create_app(service))
    accepted = client.post(
        "/process-video", files={"file": ("sample.mp4", b"video", "video/mp4")}
    )
    result = client.get("/results").json()["results"][0]
    assert accepted.status_code == 202
    assert result["status"] == "failed"
    assert "/private/path" not in result["error"]


def test_openapi_docs_include_required_routes(tmp_path: Path) -> None:
    schema = client_for(tmp_path).get("/openapi.json").json()
    assert {"/health", "/process-video", "/events", "/results"}.issubset(schema["paths"])
