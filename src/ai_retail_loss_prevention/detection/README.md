## Video object detection

This module uses Ultralytics' lightweight `yolov8n.pt` general-purpose pretrained model and ByteTrack to detect objects and associate them across video frames. OpenCV reads the video. The model was not trained specifically for shoplifting detection.

The module returns each frame's detected object class, confidence, pixel bounding box (`x1, y1, x2, y2`), and optional track ID. It deliberately contains no event-analysis or intent-classification logic. Results are observable signals only and require human review; this project does not identify people as criminals, infer intent, use face recognition, or infer demographics.

### Install

Use Python 3.10 or newer, create and activate a virtual environment, then install dependencies:

```bash
python -m pip install -r requirements.txt
```

Ultralytics downloads the `yolov8n.pt` weights on first use if they are not already available locally.

### Use

```python
from ai_retail_loss_prevention.detection import VideoInputError, VideoObjectDetector

# Optional COCO class allow-list, e.g. {0, 24, 26}: person, backpack, handbag.
detector = VideoObjectDetector(allowed_class_ids={0, 24, 26})

try:
    for frame_result in detector.detect_video("path/to/video.mp4"):
        for detection in frame_result.detections:
            print(
                frame_result.frame_index,
                detection.class_name,
                detection.confidence,
                detection.bounding_box,
                detection.track_id,
            )
except VideoInputError as exc:
    print(f"Cannot process video: {exc}")
```

Run from the repository root with `PYTHONPATH=src` set (on Windows PowerShell: `$env:PYTHONPATH = "src"`). The first inference can be slower while model weights and runtime components initialize. Use an authorized sample video and review the resulting detections; confidence scores and tracking IDs can be imperfect, and neither is evidence of wrongdoing.
