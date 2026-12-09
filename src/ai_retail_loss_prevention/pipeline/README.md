# Video processing pipeline

The modular `VideoProcessingPipeline` reads video with OpenCV, performs YOLO + ByteTrack tracking, optionally passes each sampled tracking result to `EventAnalyzer`, draws class/bounding-box/temporary track ID annotations and neutral event review indicators, and exports event signals to CSV.

```python
from ai_retail_loss_prevention import VideoProcessingPipeline, PipelineConfig
from ai_retail_loss_prevention.detection import EventAnalyzer, EventRule

pipeline = VideoProcessingPipeline(
    event_analyzer=EventAnalyzer(
        fps=30,
        rules=[EventRule(target_class="backpack", max_distance_pixels=80,
                         min_duration_seconds=1.5,
                         event_type="sustained_object_interaction")],
    ),
    config=PipelineConfig(frame_stride=1),
)
summary = pipeline.process_video(
    "authorized_input.mp4", "annotated_output.mp4", "events.csv"
)
print(summary)
```

Supported extensions are `.mp4`, `.avi`, `.mov`, `.mkv`, and `.m4v`, subject to codecs available in the local OpenCV build. Processing errors are raised as `VideoProcessingError` (unsupported extensions use `UnsupportedVideoFormatError`), and OpenCV resources are released on failure.

`frame_stride=1` analyzes every frame. Increasing the stride reduces inference frequency while writing all frames; intermediate frames display the most recent detections. Sparse sampling may weaken tracking continuity and event-duration precision. Processing speed and detection quality depend on hardware, video, and model settings; benchmark representative footage rather than assuming real-time performance.

All event indicators are neutral observable signals that require human review. Proximity or object interaction is not proof of theft or intent. This project does not identify people as criminals, infer demographics, or use face recognition.

Run the mocked pipeline tests without downloading model weights:

```bash
python -m pip install -r requirements.txt
PYTHONPATH=src pytest -q
```
