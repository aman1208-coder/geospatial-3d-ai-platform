"""Baseline FastAPI entrypoint for CV inference scaffold (no inference business logic)."""

from fastapi import FastAPI

from app import __version__
from app.runtimes.placeholders import (
    DEPTH_RUNTIME_PLACEHOLDER,
    SEGFORMER_RUNTIME_PLACEHOLDER,
    YOLO_RUNTIME_PLACEHOLDER,
)

app = FastAPI(
    title="Geospatial Platform - CV Inference Service",
    version=__version__,
    description="Isolated scaffold for YOLO, SegFormer, and Depth Estimation runtimes.",
)


@app.get("/health", tags=["system"])
async def healthcheck() -> dict[str, object]:
    return {
        "status": "ok",
        "service": "inference-cv",
        "version": __version__,
        "runtimes": [
            YOLO_RUNTIME_PLACEHOLDER.task,
            SEGFORMER_RUNTIME_PLACEHOLDER.task,
            DEPTH_RUNTIME_PLACEHOLDER.task,
        ],
    }
