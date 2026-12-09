# FastAPI backend

Install dependencies and run the ASGI service from the repository root:

```bash
python -m pip install -r requirements.txt
PYTHONPATH=src uvicorn ai_retail_loss_prevention.api.app:app --reload
```

Interactive Swagger docs are available at `http://127.0.0.1:8000/docs`; OpenAPI JSON is at `/openapi.json`.

## Endpoints

- `GET /health` — process health.
- `POST /process-video` — multipart upload using form field `file`; returns HTTP 202 and an opaque `job_id`. The upload is limited to 100 MB and accepted extensions are MP4, AVI, MOV, MKV, and M4V. Background work runs in-process.
- `GET /results` — list job statuses, summary counts, and artifact availability (no filesystem paths are returned).
- `GET /events` — list generated human-review event signals. Add `?job_id=<id>` to filter a job. Unknown IDs return 404.

The prototype keeps job metadata in memory and stores uploads/results under a temporary application directory. In-memory records are cleared on restart; use persistent job storage and a durable task queue for multi-worker deployments. The endpoint returns availability metadata rather than exposing internal files or paths. Upload validation checks extension, media type, non-empty content, and size; OpenCV performs the actual media decode during processing. Failures are returned as sanitized status/error data. Events remain neutral observable signals and do not infer theft or intent.

Run API tests without downloading model weights:

```bash
PYTHONPATH=src pytest -q tests/test_api.py
```
