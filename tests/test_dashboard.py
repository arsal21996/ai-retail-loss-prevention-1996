from __future__ import annotations

import csv
from pathlib import Path

from ai_retail_loss_prevention.dashboard import _format_timestamp, _load_event_rows


def test_timestamp_format_is_video_relative_and_readable() -> None:
    assert _format_timestamp(65.25) == "00:01:05.250"
    assert _format_timestamp(3_661.007) == "01:01:01.007"


def test_event_table_converts_csv_to_readable_columns(tmp_path: Path) -> None:
    csv_path = tmp_path / "events.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["event_type", "timestamp_seconds", "start_timestamp_seconds", "track_ids", "distance_pixels", "explanation", "human_review_required"],
        )
        writer.writeheader()
        writer.writerow({
            "event_type": "sustained_object_interaction",
            "timestamp_seconds": "12.5",
            "start_timestamp_seconds": "10.0",
            "track_ids": "4;8",
            "distance_pixels": "45.25",
            "explanation": "Observed nearby for 2.50 seconds; human review required.",
            "human_review_required": "true",
        })

    table = _load_event_rows(csv_path)

    assert table.loc[0, "Timestamp"] == "00:00:12.500"
    assert table.loc[0, "Event type"] == "sustained_object_interaction"
    assert table.loc[0, "Track IDs"] == "4, 8"
    assert table.loc[0, "Distance (px)"] == 45.25


def test_missing_event_csv_returns_empty_display_table(tmp_path: Path) -> None:
    table = _load_event_rows(tmp_path / "missing.csv")
    assert table.empty
    assert list(table.columns) == ["Timestamp", "Event type", "Track IDs", "Distance (px)", "Explanation"]
