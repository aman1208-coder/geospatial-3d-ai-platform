"""Aggregated API v1 router (Phase 1 Mapping/Search/Routing + Phase 2 3DGS Jobs/WS/Metrics)."""

from fastapi import APIRouter

from app.api.v1 import (
    admin,
    agent,
    auth,
    features,
    health,
    jobs,
    metrics,
    routing,
    search,
    vision,
    ws_jobs,
)

api_v1_router = APIRouter(prefix="/api/v1")
api_v1_router.include_router(health.router)
api_v1_router.include_router(auth.router)
api_v1_router.include_router(features.router)
api_v1_router.include_router(search.router)
api_v1_router.include_router(routing.router)
api_v1_router.include_router(jobs.router)
api_v1_router.include_router(vision.router)
api_v1_router.include_router(ws_jobs.router)
api_v1_router.include_router(metrics.router)
api_v1_router.include_router(admin.router)
api_v1_router.include_router(agent.router)
