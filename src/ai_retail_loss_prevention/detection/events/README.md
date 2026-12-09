# Explainable event analysis

`ai_retail_loss_prevention.detection.EventAnalyzer` evaluates configurable spatial rules over `TrackingResult` frames. It uses temporary track IDs, bounding-box center distance, FPS-derived timestamps, and a minimum continuous duration.

```python
from ai_retail_loss_prevention.detection import EventAnalyzer, EventRule

analyzer = EventAnalyzer(
    fps=30.0,
    rules=[EventRule(
        source_class="person",
        target_class="backpack",
        max_distance_pixels=100,
        min_duration_seconds=2.0,
        event_type="sustained_object_interaction",
    )],
)

for tracked_frame in detector.detect_video("authorized_sample.mp4"):
    for signal in analyzer.process(tracked_frame):
        print(signal.event_type, signal.timestamp_seconds, signal.track_ids)
        print(signal.explanation)
```

Each continuous pair/rule interaction emits at most once. Missing IDs or separation clear the interaction, allowing a later interaction to emit again. Call `reset()` before another video.

These are observable spatial signals only, not accusations or intent inference. All signals require human review.

```bash
python -m pip install -r requirements.txt
PYTHONPATH=src pytest -q
```
