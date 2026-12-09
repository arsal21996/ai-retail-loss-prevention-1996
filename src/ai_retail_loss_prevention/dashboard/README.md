# Streamlit dashboard

Install dependencies and run the dashboard from the repository root:

```bash
python -m pip install -r requirements.txt
PYTHONPATH=src streamlit run src/ai_retail_loss_prevention/dashboard.py
```

The dashboard accepts MP4, AVI, MOV, MKV, and M4V uploads, delegates processing to the existing `VideoProcessingPipeline`, and provides processing status, original and annotated previews, event summary/table, and a CSV download. The frame-stride control can reduce inference frequency; sparse sampling may weaken tracking continuity and timing precision. Benchmark representative footage for local hardware rather than assuming real-time performance.

Event indicators are neutral spatial observations and require human review. They do not establish theft, intent, or wrongdoing. No person-risk score is calculated.

Run dashboard helper tests without downloading model weights:

```bash
PYTHONPATH=src pytest -q tests/test_dashboard.py
```
