"""FastAPI application factory and default ASGI app."""

from __future__ import annotations
import tempfile
from pathlib import Path

from fastapi import FastAPI

from .routes import router
from .service import ProcessingService


def create_app(service: ProcessingService | None = None) -> FastAPI:
    """Create the API application, optionally injecting a test service."""
    application = FastAPI(
        title="AI Retail Loss Prevention Prototype API",
        description=(
            "Video processing with general object detection and neutral, observable event signals. "
            "All signals require human review and do not determine intent or wrongdoing."
        ),
        version="0.1.0",
    )
    default_storage = Path(tempfile.gettempdir()) / "ai-retail-loss-prevention-api"
    application.state.processing_service = service or ProcessingService(default_storage)
    application.include_router(router)
    return application


app = create_app()
