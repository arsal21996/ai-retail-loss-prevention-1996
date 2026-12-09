# ai-retail-loss-prevention-1996

A responsible computer-vision prototype for identifying observable retail video events for human review.

## Architecture

The current pipeline uses general-purpose object detection, ByteTrack tracking, and configurable neutral spatial rules. Optional CLIP, SigLIP, or X-CLIP integration is documented as a **future architectural idea only**; no VLM is currently implemented or included as a dependency. See [the architecture guide](docs/architecture.md) for the current flow, proposed integration seam, and responsible-use boundaries.

All generated event signals are observable-only and require human review. They do not determine theft, infer intent, identify individuals, or generate person-risk scores.
