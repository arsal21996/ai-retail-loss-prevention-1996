"""AI Retail Loss Prevention prototype package."""

from .events import EventAnalyzer, EventRule, EventSignal
from .pipeline import (
    PipelineConfig,
    PipelineSummary,
    UnsupportedVideoFormatError,
    VideoProcessingError,
    VideoProcessingPipeline,
)

__all__ = [
    "EventAnalyzer",
    "EventRule",
    "EventSignal",
    "PipelineConfig",
    "PipelineSummary",
    "UnsupportedVideoFormatError",
    "VideoProcessingError",
    "VideoProcessingPipeline",
]
