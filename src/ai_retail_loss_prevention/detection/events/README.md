# Explainable event analysis

`ai_retail_loss_prevention.detection.events` evaluates configurable spatial rules over `TrackingResult` frames. It associates objects by temporary track IDs, measures Euclidean distance between bounding-box centers, and calculates video-relative timestamps from frame index and configured FPS.

Example configuration:

```python
from ai_retail_loss_prevention.detection import EventAnalyzer, EventRule

analyzer = EventAnalyzer(
    fps=30.0,
    rules=[
        EventRule(
            source_class="person",
            target_class="backpack",
            max_distance_pixels=100,
            min_duration_seconds=2.0,
            event_type="sustained_object_interaction",
        )
    ],
)

for tracked_frame in detector.detect_video("authorized_sample.mp4"):
    for signal in analyzer.process(tracked_frame):
        print(signal.event_type, signal.timestamp_seconds, signal.track_ids, signal.explanation)
```

A signal is emitted at most once for a continuous pair/rule interaction. If either track is missing or the pair moves outside the configured distance, continuity ends; a later interaction can produce a new signal. Call `analyzer.reset()` before processing another video. Timestamps are video-relative seconds, not wall-clock times.

These are explainable spatial observations only. A person standing near or handling an object is not proof of theft or suspicious intent. Events must be reviewed by a person and must not be used to label someone as a thief or criminal.

Run the mocked unit tests without downloading model weights:

```bash
python -m pip install -r requirements.txt
PYTHONPATH=src pytest -q
```
