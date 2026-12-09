"""FastAPI routes for asynchronous video processing jobs."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, Query, Request, UploadFile, status

from ..pipeline import SUPPORTED_VIDEO_FORMATS
from .models import (
    EventResponse,
    EventsResponse,
    HealthResponse,
    JobAcceptedResponse,
    ProcessingResultResponse,
    ResultsResponse,
)
from .service import ProcessingService

router = APIRouter()
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 1024 * 1024


def _service(request: Request) -> ProcessingService:
    return request.app.state.processing_service


@router.get("/health", response_model=HealthResponse, tags=["service"])
def health() -> HealthResponse:
    """Report that the API process is responsive."""
    return HealthResponse()


@router.post(
    "/process-video",
    response_model=JobAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["processing"],
)
async def process_video(
    background_tasks: BackgroundTasks,
    request: Request,
    file: Annotated[UploadFile, File(description="Supported video file to process")],
) -> JobAcceptedResponse:
    """Validate and queue an uploaded video; processing runs in the background."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_VIDEO_FORMATS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Unsupported video format. Supported extensions: mp4, avi, mov, mkv, m4v.",
        )
    if file.content_type and not (
        file.content_type.startswith("video/") or file.content_type == "application/octet-stream"
    ):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Uploaded content must use a video media type.",
        )

    temp_path: Path | None = None
    total_bytes = 0
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", suffix=suffix, dir=_service(request).storage_dir, delete=False
        ) as temp_file:
            temp_path = Path(temp_file.name)
            while chunk := await file.read(UPLOAD_CHUNK_BYTES):
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail="Video upload exceeds the 100 MB size limit.",
                    )
                temp_file.write(chunk)
        if total_bytes == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded video is empty.",
            )

        service = _service(request)
        record = service.enqueue(file.filename or "video" + suffix, temp_path)
        temp_path = None  # Ownership moved into the job directory.
        background_tasks.add_task(service.process, record.job_id)
        return JobAcceptedResponse(
            job_id=record.job_id,
            status="queued",
            message="Video accepted for processing. Retrieve status from /results.",
        )
    except HTTPException:
        raise
    except OSError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The upload could not be stored.",
        ) from exc
    finally:
        await file.close()
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


@router.get("/events", response_model=EventsResponse, tags=["results"])
def events(
    request: Request,
    job_id: Annotated[str | None, Query(description="Optional processing job ID")] = None,
) -> EventsResponse:
    """Retrieve available neutral event records, optionally for one job."""
    service = _service(request)
    if job_id is not None and service.get_job(job_id) is None:
        raise HTTPException(status_code=404, detail="Processing job was not found.")
    return EventsResponse(events=[EventResponse(**row) for row in service.list_events(job_id)])


@router.get("/results", response_model=ResultsResponse, tags=["results"])
def results(request: Request) -> ResultsResponse:
    """List processing job status and whether output artifacts are available."""
    entries = []
    for job in _service(request).list_jobs():
        entries.append(
            ProcessingResultResponse(
                job_id=job.job_id,
                status=job.status,  # type: ignore[arg-type]
                frames_written=job.frames_written,
                inference_frames=job.inference_frames,
                event_count=job.event_count,
                annotated_video_available=job.status == "completed" and job.video_path.is_file(),
                events_csv_available=job.status == "completed" and job.csv_path.is_file(),
                error=job.error,
            )
        )
    return ResultsResponse(results=entries)
