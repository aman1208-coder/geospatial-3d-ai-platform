"""Baseline FastAPI entrypoint for ML routing scaffold (no routing business logic)."""

from fastapi import FastAPI

from routing import __version__

app = FastAPI(
    title="Geospatial Platform - ML Predictive Routing Service",
    version=__version__,
    description="Scaffold for LSTM, XGBoost, MLflow registry, and smart routing engine.",
)


@app.get("/health", tags=["system"])
async def healthcheck() -> dict[str, str]:
    return {"status": "ok", "service": "ml-routing", "version": __version__}
