# AI Retail Loss Prevention — Architecture

## Current prototype flow

```text
Video upload
    │
    ▼
OpenCV frame reader
    │
    ▼
Ultralytics YOLO (general pretrained object detector)
    │
    ▼
ByteTrack (temporary track IDs)
    │
    ├──► Bounding boxes and track annotations
    │
    ▼
Configurable spatial EventAnalyzer
    │
    ├──► Neutral event signals for human review
    ├──► Annotated video
    └──► Event CSV

FastAPI ──► processing service ──► shared pipeline
Streamlit ──────────────────────► shared pipeline
```

Detection, tracking, event analysis, the processing pipeline, and user interfaces are separate components. The API and dashboard call the shared pipeline rather than implementing a second detection path.

## Optional future VLM component (planned, not implemented)

CLIP, SigLIP, or X-CLIP could be integrated as an optional, separately configurable analysis stage. This is an architectural proposal only: these models are not currently dependencies or active features of the repository.

```text
Sampled frame or detector-selected image region
    │
    ├──► CLIP / SigLIP: compare image and user-approved neutral text descriptions
    │                  and return similarity values
    │
    └──► X-CLIP: optional video/clip-level text similarity for temporal context
             │
             ▼
      Human-readable advisory metadata
             │
             ▼
      Human review (never an automatic accusation or decision)
```

### Intended boundaries

- Use a VLM only for neutral descriptions or similarity against an explicitly configured, reviewed set of observable concepts (for example, "person near a shelf" or "object held in a person's hand"). Similarity is not a calibrated probability or proof that a described event occurred.
- Keep VLM output separate from ByteTrack IDs and deterministic spatial event rules. It must not independently classify theft, suspiciousness, criminality, intent, or a person's risk.
- Do not use face recognition, person re-identification, demographic inference, or persistent identity embeddings. Do not construct profiles of people from image/text embeddings.
- Make VLM analysis opt-in, configurable, and disabled by default. Preserve provenance: model name/version, prompt/concept-set version, sampled frame timestamp, similarity output, and a clear statement that a human must review it.
- Do not let VLM output automatically trigger enforcement actions. A person standing near or handling an object is not proof of theft or intent.
- Review model and dataset licenses, local hardware/resource requirements, and privacy implications before selecting a model. Prefer local inference for sensitive footage; if a hosted service is considered, obtain authorization and assess retention and data-handling terms first.
- Validate on representative, authorized footage and document limitations. Do not claim improved accuracy or real-time performance without measured evaluation.

### Proposed integration seam

A future implementation can add an optional `vlm/` package with a small provider interface, such as `describe_frame(image, timestamp) -> VLMObservation`. The video pipeline may invoke it at a configurable sampling interval after frame decoding. Keep provider loading lazy so the base detector/API can run without VLM libraries or model downloads. Store advisory observations separately from `EventSignal`; do not silently alter event rules based on generated text. Tests should mock the provider and cover disabled mode, errors/timeouts, output validation, and confirmation that VLM observations never create accusations or person-risk scores.

## Existing safeguards

The project currently uses a general pretrained object detector—not a shoplifting detector—and emits neutral spatial signals such as `person_object_proximity` or `sustained_object_interaction`. Track IDs are temporary video-level associations, not identities. Event records require human review and do not establish wrongdoing.
