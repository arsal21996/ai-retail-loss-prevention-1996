## Multi-object tracking

The detection package runs the general-purpose pretrained YOLO detector and delegates frame-to-frame association to Ultralytics ByteTrack. Results are returned as `TrackingResult` values containing a frame index and `TrackedObject` records (class, confidence, bounding box, and temporary `track_id`). ByteTrack can maintain IDs as objects move, enter, or leave the view; IDs may change after long gaps or occlusion and are meaningful only within one video. The tracker does not determine intent or identify a person.

To test the tracker without downloading model weights, install the project dependencies and run the mocked unit tests from the repository root:

```bash
python -m pip install -r requirements.txt
PYTHONPATH=src pytest -q
```

The tests inject a fake model with scripted detection outputs, so they exercise output normalization, temporal IDs, filtering, empty frames, and tracker reset without initializing YOLO.
