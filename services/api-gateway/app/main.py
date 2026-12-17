"""Phase 1 API Gateway entrypoint: Mapping, Search, Authentication/RBAC, Caching & Routing."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api.v1 import health
from app.api.v1.router import api_v1_router
from app.clients.es_client import es_search_manager
from app.clients.mcp_agent_client import mcp_agent_client
from app.clients.queue_client import job_queue_publisher
from app.clients.redis_client import cache_manager
from app.clients.routing.osrm_adapter import osrm_routing_adapter
from app.clients.smart_routing_client import smart_routing_client
from app.clients.vision_pool import vision_worker_pool
from app.config import settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import RequestCorrelationMiddleware, configure_logging
from app.db.session import engine

configure_logging(settings.log_level)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    yield
    await mcp_agent_client.close()
    await smart_routing_client.close()
    await vision_worker_pool.close()
    await job_queue_publisher.close()
    await osrm_routing_adapter.close()
    await es_search_manager.close()
    await cache_manager.close()
    await engine.dispose()


def create_app() -> FastAPI:
    application = FastAPI(
        title="Geospatial Platform - API Gateway",
        version=__version__,
        description=(
            "Phase 1 Mapping, Search & Routing Gateway (PostGIS, Elasticsearch, "
            "Redis, JWT/RBAC, and OSRM routing)."
        ),
        lifespan=lifespan,
    )

    application.add_middleware(RequestCorrelationMiddleware)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID", "Idempotency-Key"],
        expose_headers=["X-Request-ID", "X-CV-Worker"],
    )

    register_exception_handlers(application)

    # Root /health kept for container/orchestrator probes alongside /api/v1/*
    application.include_router(health.router)
    application.include_router(api_v1_router)
    return application


app = create_app()
