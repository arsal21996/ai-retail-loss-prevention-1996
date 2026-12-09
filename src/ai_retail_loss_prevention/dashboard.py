"""Streamlit dashboard for the existing video-processing pipeline.

Run from the repository root with:
    PYTHONPATH=src streamlit run src/ai_retail_loss_prevention/dashboard.py
"""

from __future__ import annotations

import csv
import io
import tempfile
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from .events import EventAnalyzer, EventRule
from .pipeline import (
    SUPPORTED_VIDEO_FORMATS,
    PipelineConfig,
    UnsupportedVideoFormatError,
    VideoProcessingError,
    VideoProcessingPipeline,
)


def _event_analyzer() -> EventAnalyzer:
    """Create neutral, configurable prototype rules for this processing run."""
    return EventAnalyzer(
        fps=30.0,  # The pipeline replaces this with the source video's FPS.
        rules=[
            EventRule(
                source_class="person",
                target_class=None,
                max_distance_pixels=80.0,
                min_duration_seconds=1.5,
                event_type="sustained_object_interaction",
            )
        ],
    )


def _format_timestamp(seconds: float) -> str:
    """Format video-relative seconds as a readable HH:MM:SS.mmm value."""
    milliseconds = max(0, int(round(seconds * 1000)))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02}:{minutes:02}:{whole_seconds:02}.{milliseconds:03}"


def _load_event_rows(csv_path: Path) -> pd.DataFrame:
    """Load pipeline CSV events into a display-friendly table."""
    columns = ["Timestamp", "Event type", "Track IDs", "Distance (px)", "Explanation"]
    if not csv_path.is_file():
        return pd.DataFrame(columns=columns)
    rows: list[dict[str, Any]] = []
    with csv_path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            try:
                tracks = ", ".join(str(int(item)) for item in row["track_ids"].split(";"))
                rows.append(
                    {
                        "Timestamp": _format_timestamp(float(row["timestamp_seconds"])),
                        "Event type": row["event_type"],
                        "Track IDs": tracks,
                        "Distance (px)": float(row["distance_pixels"]),
                        "Explanation": row["explanation"],
                    }
                )
            except (KeyError, TypeError, ValueError):
                continue
    return pd.DataFrame(rows, columns=columns)


def _process_upload(
    video_bytes: bytes,
    filename: str,
    frame_stride: int,
    work_dir: Path,
) -> dict[str, Any]:
    """Persist an upload and delegate all analysis to VideoProcessingPipeline."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_VIDEO_FORMATS:
        raise UnsupportedVideoFormatError("Choose an MP4, AVI, MOV, MKV, or M4V video.")
    job_dir = work_dir / uuid.uuid4().hex
    job_dir.mkdir(parents=True, exist_ok=False)
    original_path = job_dir / f"original{suffix}"
    annotated_path = job_dir / "annotated.mp4"
    csv_path = job_dir / "events.csv"
    original_path.write_bytes(video_bytes)

    pipeline = VideoProcessingPipeline(
        event_analyzer=_event_analyzer(),
        config=PipelineConfig(frame_stride=frame_stride),
    )
    summary = pipeline.process_video(original_path, annotated_path, csv_path)
    return {
        "original_path": original_path,
        "annotated_path": annotated_path,
        "csv_path": csv_path,
        "summary": summary,
    }


def _render_results(job: dict[str, Any]) -> None:
    summary = job["summary"]
    events = _load_event_rows(job["csv_path"])
    st.subheader("Processing summary")
    first, second, third = st.columns(3)
    first.metric("Frames written", f"{summary.frames_written:,}")
    second.metric("Frames analyzed", f"{summary.inference_frames:,}")
    third.metric("Observable event signals", f"{summary.event_count:,}")

    st.info(
        "Human review required: these event signals describe observable spatial activity only. "
        "They are not proof of theft, suspicious intent, or wrongdoing."
    )

    preview_left, preview_right = st.columns(2)
    with preview_left:
        st.markdown("#### Original video")
        st.video(job["original_path"].read_bytes())
    with preview_right:
        st.markdown("#### Annotated video")
        st.video(job["annotated_path"].read_bytes())

    st.subheader("Event records")
    if events.empty:
        st.caption("No event signals were generated for this video.")
    else:
        st.dataframe(events, use_container_width=True, hide_index=True)
    csv_bytes = job["csv_path"].read_bytes()
    st.download_button(
        "Download event CSV",
        data=csv_bytes,
        file_name="event_records.csv",
        mime="text/csv",
        disabled=not csv_bytes,
        use_container_width=False,
    )


def main() -> None:
    st.set_page_config(
        page_title="Retail Video Review | AI Prototype",
        page_icon="📹",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .block-container { max-width: 1440px; padding-top: 2rem; }
        [data-testid="stMetric"] { background: #f5f7fa; padding: 1rem; border-radius: 0.6rem; }
        .review-banner { padding: 0.9rem 1rem; border-left: 4px solid #d99000;
                        background: #fff8e6; border-radius: 0.35rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if "dashboard_work_dir" not in st.session_state:
        st.session_state.dashboard_work_dir = Path(tempfile.mkdtemp(prefix="retail-video-review-"))

    with st.sidebar:
        st.title("Video Review")
        page = st.radio("Workspace", ["Process a video", "Current results"], label_visibility="collapsed")
        st.divider()
        st.caption("Computer vision prototype · Human review required")

    st.title("Retail Video Review")
    st.caption("Object detection, temporary tracking IDs, and explainable event signals")

    if page == "Process a video":
        st.markdown(
            '<div class="review-banner"><strong>Review-first workflow.</strong> '
            "Signals describe observable activity only and never assign intent or person-risk scores.</div>",
            unsafe_allow_html=True,
        )
        st.write("")
        with st.form("video_processing_form"):
            upload = st.file_uploader(
                "Choose a video",
                type=[extension.lstrip(".") for extension in sorted(SUPPORTED_VIDEO_FORMATS)],
                help="Supported formats depend on installed OpenCV codecs.",
            )
            frame_stride = st.slider(
                "Analyze every Nth frame",
                min_value=1,
                max_value=10,
                value=1,
                help="1 analyzes every frame. Larger values reduce inference frequency but may reduce tracking continuity and event timing precision.",
            )
            submitted = st.form_submit_button(
                "Process video", type="primary", disabled=upload is None, use_container_width=True
            )

        if submitted and upload is not None:
            status_box = st.status("Validating upload…", expanded=True)
            try:
                status_box.update(label="Processing video through the shared pipeline…", state="running")
                job = _process_upload(
                    upload.getvalue(),
                    upload.name,
                    frame_stride,
                    st.session_state.dashboard_work_dir,
                )
                st.session_state.current_job = job
                status_box.update(label="Processing complete", state="complete", expanded=False)
            except UnsupportedVideoFormatError as exc:
                status_box.update(label="Unsupported video format", state="error")
                st.error(str(exc))
            except VideoProcessingError:
                status_box.update(label="Video processing failed", state="error")
                st.error("The video could not be processed. Check that it is readable and try again.")
            except Exception:
                status_box.update(label="Processing failed", state="error")
                st.error("An unexpected error occurred. No internal file paths are shown.")

        current_job = st.session_state.get("current_job")
        if current_job:
            _render_results(current_job)

    else:
        st.subheader("Current processing result")
        current_job = st.session_state.get("current_job")
        if current_job:
            st.success("Latest video processing job completed")
            _render_results(current_job)
        else:
            st.caption("No video has been processed in this session yet.")


if __name__ == "__main__":
    main()
